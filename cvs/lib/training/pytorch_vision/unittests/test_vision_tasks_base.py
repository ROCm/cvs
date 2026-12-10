"""The shared task harness: package layout, wrapping, loader measurement and the run_task contract."""

import ast
import importlib
import importlib.util
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from cvs.lib.training.pytorch_vision.unittests.test_benchmark import (
    _load_benchmark_without_torch,
    import_vision_module_without_torch,
    torchless_modules,
)

try:
    import torch
    import torch.distributed as dist

    from cvs.lib.training.pytorch_vision import benchmark
    from cvs.lib.training.pytorch_vision.vision_tasks import base as real_base
except ModuleNotFoundError:
    torch = None
    dist = None
    benchmark = None
    real_base = None

_PACKAGE = Path(__file__).resolve().parents[1] / "vision_tasks"
_BENCHMARK = Path(__file__).resolve().parents[1] / "benchmark.py"


class TestPackageLayout(unittest.TestCase):
    def test_every_name_the_package_reads_from_benchmark_exists(self):
        base = import_vision_module_without_torch("base")
        bench = _load_benchmark_without_torch()
        base.check_bench(bench)
        self.assertGreater(len(base.BENCH_API), 10)

    def test_a_benchmark_missing_a_helper_is_named(self):
        base = import_vision_module_without_torch("base")
        bench = SimpleNamespace(**{name: None for name in base.BENCH_API if name != "_loss_decreased"})
        with self.assertRaisesRegex(RuntimeError, "lacks \\['_loss_decreased'\\]"):
            base.check_bench(bench)

    def test_modules_import_each_other_relatively_and_nothing_else_of_the_repo(self):
        for path in sorted(_PACKAGE.glob("*.py")):
            for node in ast.walk(ast.parse(path.read_text())):
                if isinstance(node, ast.ImportFrom) and node.level == 0:
                    self.assertNotIn(node.module.split(".")[0], {"cvs", "vision_tasks"}, f"{path.name}: {node.module}")
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertNotIn(alias.name.split(".")[0], {"cvs", "vision_tasks"}, path.name)

    def test_the_staged_layout_loads_every_module_through_the_benchmark_helper(self):
        with tempfile.TemporaryDirectory() as stage:
            shutil.copy(_BENCHMARK, stage)
            shutil.copytree(_PACKAGE, Path(stage) / "vision_tasks", ignore=shutil.ignore_patterns("__pycache__"))
            with torchless_modules(), mock.patch.object(sys, "path", list(sys.path)):
                spec = importlib.util.spec_from_file_location("benchmark", Path(stage) / "benchmark.py")
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                names = ["base"]
                loaded = {name: module._vision_task_module(name) for name in names}
                self.assertEqual({m.__name__ for m in loaded.values()}, {f"vision_tasks.{n}" for n in names})
                self.assertIs(module._vision_task_module("base"), loaded["base"])
                self.assertEqual(sys.path.count(stage), 1)
                self.assertEqual(sorted(loaded["base"].TASKS), [])


class TestWrapWithoutTorch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base = import_vision_module_without_torch("base")

    def _args(self, **options):
        values = {"strategy": "ddp", "find_unused_parameters": False, "activation_checkpointing": False}
        values.update(options)
        return SimpleNamespace(task_options=values, precision="BF16", fsdp_strategy="full_shard")

    def test_a_misspelled_strategy_is_not_taken_for_fsdp(self):
        with self.assertRaisesRegex(ValueError, "strategy must be 'ddp' or 'fsdp', got 'fdsp'"):
            self.base._wrap(object(), self._args(strategy="fdsp"), "cpu", 0, layer_classes=(object,))

    def test_fsdp_without_layer_classes_is_refused(self):
        with self.assertRaisesRegex(ValueError, "needs the task to name its transformer layer classes"):
            self.base._wrap(object(), self._args(strategy="fsdp"), "cpu", 0)

    def test_fsdp_mixed_precision_is_bf16_only(self):
        args = self._args(strategy="fsdp")
        args.precision = "FP16"
        with self.assertRaisesRegex(ValueError, "BF16 only, got precision 'FP16'"):
            self.base._wrap(object(), args, "cpu", 0, layer_classes=(object,))


class TestTakeFirst(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base = import_vision_module_without_torch("base")

    def test_a_request_larger_than_the_split_is_a_named_error_not_a_shorter_set(self):
        with self.assertRaisesRegex(ValueError, "COCO val2017 has 5000 samples, fewer than the 50000 requested"):
            self.base.take_first(list(range(5000)), 50000, "COCO val2017")

    def test_the_first_samples_are_kept_in_order(self):
        self.assertEqual(self.base.take_first([5, 6, 7, 8], 2, "split"), [5, 6])

    def test_a_limit_of_zero_is_a_limit_not_no_limit(self):
        self.assertEqual(self.base.take_first([5, 6], 0, "split"), [])

    def test_no_limit_keeps_the_whole_split(self):
        self.assertEqual(self.base.take_first([5, 6], None, "split"), [5, 6])


class TestMicrostepSync(unittest.TestCase):
    """Gradient accumulation skips reduction on all but the last microbatch,
    unless the run asks to reduce every microbatch to keep FSDP gradients sharded."""

    @classmethod
    def setUpClass(cls):
        cls.base = import_vision_module_without_torch("base")

    def _model(self):
        model = mock.MagicMock()
        model.no_sync.return_value = "no-sync-context"
        return model

    def test_every_microbatch_but_the_last_skips_reduction(self):
        model = self._model()
        self.assertEqual(self.base._microstep_sync(model, 0, 3), "no-sync-context")
        self.assertEqual(self.base._microstep_sync(model, 1, 3), "no-sync-context")
        self.assertNotEqual(self.base._microstep_sync(model, 2, 3), "no-sync-context")

    def test_reducing_every_microbatch_never_calls_no_sync(self):
        model = self._model()
        for index in range(3):
            self.base._microstep_sync(model, index, 3, reduce_every_microbatch=True)
        model.no_sync.assert_not_called()

    def test_a_single_microbatch_always_reduces(self):
        model = self._model()
        self.base._microstep_sync(model, 0, 1)
        model.no_sync.assert_not_called()

    def test_a_model_without_no_sync_gets_a_plain_context(self):
        with self.base._microstep_sync(object(), 0, 2):
            pass


class TestOnRank0(unittest.TestCase):
    """A rank 0 failure reaches every rank at once, instead of a store timeout 1800 s later."""

    @classmethod
    def setUpClass(cls):
        cls.base = import_vision_module_without_torch("base")

    def _call(self, rank, work, broadcast):
        bench = SimpleNamespace(_wait_for_rank0=mock.Mock())
        args = SimpleNamespace(setup_timeout_seconds=1800)
        with mock.patch.object(self.base.dist, "broadcast_object_list", side_effect=broadcast):
            result = self.base.on_rank0(bench, args, rank, "checkpoint round trip", work)
        return result, bench

    def test_rank_zero_returns_its_own_value(self):
        result, bench = self._call(0, lambda: {"match": 1.0}, lambda payload, src: None)
        self.assertEqual(result, {"match": 1.0})
        self.assertEqual(bench._wait_for_rank0.call_args.args, ("checkpoint_round_trip", 1800))

    def test_rank_zero_fails_with_its_own_error_named_after_the_step(self):
        def work():
            raise OSError("disk full")

        with self.assertRaisesRegex(RuntimeError, "checkpoint round trip failed on rank 0: OSError: disk full"):
            self._call(0, work, lambda payload, src: None)

    def test_a_peer_raises_rank_zeros_error_and_never_runs_the_work(self):
        def broadcast(payload, src):
            payload[0] = (None, "OSError: disk full")

        work = mock.Mock()
        with self.assertRaisesRegex(RuntimeError, "checkpoint round trip failed on rank 0: OSError: disk full"):
            self._call(3, work, broadcast)
        work.assert_not_called()

    def test_a_peer_receives_rank_zeros_value(self):
        def broadcast(payload, src):
            payload[0] = ({"match": 1.0}, "")

        result, _ = self._call(3, mock.Mock(), broadcast)
        self.assertEqual(result, {"match": 1.0})
