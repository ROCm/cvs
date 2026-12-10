"""The shared task harness: package layout, wrapping, loader measurement and the run_task contract."""

import ast
import contextlib
import importlib
import importlib.util
import json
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
_COMMON = Path(__file__).resolve().parents[2] / "pytorch_common"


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
            shutil.copy(_COMMON / "training_runtime.py", stage)
            shutil.copytree(_PACKAGE, Path(stage) / "vision_tasks", ignore=shutil.ignore_patterns("__pycache__"))
            with torchless_modules(), mock.patch.object(sys, "path", list(sys.path)):
                spec = importlib.util.spec_from_file_location("benchmark", Path(stage) / "benchmark.py")
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                names = ["base", "vim", "detection", "segmentation", "vlm", "hf_trainer"]
                loaded = {name: module._vision_task_module(name) for name in names}
                self.assertEqual({m.__name__ for m in loaded.values()}, {f"vision_tasks.{n}" for n in names})
                self.assertIs(module._vision_task_module("base"), loaded["base"])
                self.assertEqual(sys.path.count(stage), 1)
                self.assertEqual(sorted(loaded["base"].TASKS), ["detection", "segmentation", "vlm_sft"])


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


class _ShortLoader:
    def __init__(self, length):
        self.length = length
        self.iterated = False

    def __len__(self):
        return self.length

    def __iter__(self):
        self.iterated = True
        return iter(range(self.length))


class TestMeasureLoader(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base = import_vision_module_without_torch("base")
        cls.bench = _load_benchmark_without_torch()

    def _measure(self, loader, clock, warmup=1, timed=2, accumulation=2):
        with (
            mock.patch.object(self.base.time, "perf_counter", side_effect=clock),
            mock.patch.object(self.bench, "_reduce_min", side_effect=lambda value, device: value),
            mock.patch.object(self.bench, "_gather_step_times", side_effect=lambda times, *_: times),
        ):
            return self.base.measure_loader(self.bench, loader, warmup, timed, accumulation, 64, "cpu", 0, 8)

    def test_a_short_loader_fails_with_the_batch_arithmetic_before_any_fetch(self):
        loader = _ShortLoader(5)
        with self.assertRaisesRegex(RuntimeError, "needs 6 batches .* but the loader yields 5"):
            self._measure(loader, iter([]))
        self.assertFalse(loader.iterated)

    def test_the_rate_is_the_global_batch_over_the_mean_accumulated_step(self):
        # Warmup reads the clock once; each timed step twice: 10 ms and 30 ms.
        clock = iter([0.0, 1.0, 1.010, 2.0, 2.030])
        rate = self._measure(_ShortLoader(6), clock)
        self.assertAlmostEqual(rate, 64 * 1000.0 / 20.0)

    def test_a_loader_that_takes_no_measurable_time_is_an_error_not_a_rate(self):
        with self.assertRaisesRegex(RuntimeError, "data loader benchmark"):
            self._measure(_ShortLoader(6), itertools_repeat(1.0))


def itertools_repeat(value):
    while True:
        yield value


# --- run_task and the checkpoint round trip, against real torch on a one-rank CPU group ---------


def _tiny_state():
    torch.manual_seed(0)
    return torch.nn.Linear(4, 2)


class _Samples(torch.utils.data.Dataset if torch is not None else object):
    def __init__(self, count):
        self.count = count

    def __len__(self):
        return self.count

    def __getitem__(self, index):
        return {"x": torch.full((4,), float(index)), "y": torch.tensor(float(index % 2))}


def _args(**overrides):
    values = dict(
        task="detection",
        task_options={
            "strategy": "ddp",
            "find_unused_parameters": False,
            "activation_checkpointing": False,
            "loader_workers": 0,
            "reduce_every_microbatch": False,
            "max_grad_norm": 1.0,
        },
        harness="task",
        workload="W2",
        model="m",
        model_id="org/m",
        backend="transformers",
        precision="FP32",
        image_size=32,
        batch_size=2,
        gradient_accumulation_steps=2,
        learning_rate=1e-3,
        weight_decay=0.0,
        warmup_steps=1,
        measure_steps=3,
        max_epochs=None,
        max_duration_seconds=None,
        run_mode="smoke",
        phase="smoke",
        milestone_steps="2,3",
        loss_curve_sample_every=1,
        loss_curve_minimum_points=2,
        loader_warmup_steps=1,
        loader_benchmark_steps=2,
        eval_enabled=True,
        eval_sample_count=8,
        checkpoint_path=None,
        keep_checkpoint=False,
        codecarbon_enabled=False,
        codecarbon_required=False,
        data_mode="dataset",
        rocal_device="gpu",
        augmentation="standard",
        dataset_path="/data",
        training_flops_per_image=1e9,
        peak_tflops_per_gpu=100.0,
        setup_timeout_seconds=30,
        fsdp_strategy="full_shard",
        pretrained=False,
    )
    values.update(overrides)
    return SimpleNamespace(**values)


class _FakeTask(real_base._Task if real_base is not None else object):
    """A linear model on 4-vectors; evaluation reports whatever count it is told to."""

    scored = 8
    extra_metrics = {"map_50_95_pct": 1.0, "map_50_pct": 2.0}

    def build(self):
        self.train_set = _Samples(16)
        self.eval_set = _Samples(self.scored)
        return torch.nn.parallel.DistributedDataParallel(_tiny_state())

    @staticmethod
    def collate(items):
        return {"x": torch.stack([i["x"] for i in items]), "y": torch.stack([i["y"] for i in items])}

    def samples(self, batch):
        return batch["x"].shape[0]

    def loss(self, model, batch):
        return ((model(batch["x"])[:, 0] - batch["y"]) ** 2).mean()

    def evaluate(self, model):
        return {
            **self.extra_metrics,
            "eval_loss": 0.5,
            "eval_sample_count": float(self.scored),
            "eval_completed": 1.0,
        }


class _FakeVLM(_FakeTask):
    unit = "samples"
    measures_loader = False
    extra_metrics = {"vlm_benchmark_score_pct": 3.0}

    def tokens(self, batch):
        return 5 * batch["x"].shape[0]

    def flops(self, samples, tokens):
        return 6.0 * 100 * tokens


@unittest.skipIf(torch is None, "PyTorch is only installed in the benchmark container")
class _OneRankGroup(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        dist.init_process_group("gloo", store=dist.HashStore(), rank=0, world_size=1)

    @classmethod
    def tearDownClass(cls):
        dist.destroy_process_group()

    @contextlib.contextmanager
    def _cpu_cuda(self):
        with contextlib.ExitStack() as stack:
            for name, value in (
                ("synchronize", None),
                ("reset_peak_memory_stats", None),
                ("max_memory_allocated", 3 * 2**30),
                ("max_memory_reserved", 5 * 2**30),
                ("device_count", 0),
                ("get_device_name", "cpu"),
            ):
                stack.enter_context(mock.patch.object(torch.cuda, name, return_value=value))
            stack.enter_context(mock.patch.object(benchmark, "_wait_for_rank0"))
            stack.enter_context(mock.patch.object(benchmark, "_wait_for_all_ranks"))
            stack.enter_context(mock.patch("builtins.print"))
            yield


@unittest.skipIf(torch is None, "PyTorch is only installed in the benchmark container")
class TestRunTask(_OneRankGroup):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.checkpoint = Path(self.directory.name) / "ckpt.pt"

    def _args(self, **overrides):
        return _args(checkpoint_path=str(self.checkpoint), **overrides)

    def _run(self, args=None, task=_FakeTask, name="detection"):
        args = args or self._args(task=name)
        for module in real_base._TASK_MODULES:  # registered on first import, which would undo the patch below
            importlib.import_module(f".{module}", real_base.__package__)
        with self._cpu_cuda(), mock.patch.dict(real_base.TASKS, {name: task}):
            return real_base.run_task(benchmark, args, 0, 1, torch.device("cpu"), 0)

    def _required(self, task, args):
        from cvs.lib.training.pytorch_vision.utils.metrics import required_metrics_for_run

        required = required_metrics_for_run(args.run_mode, args.data_mode, harness="task", task=task)
        # Peak device memory is read by the job's monitor, not by the trainer.
        return required - {"peak_memory_used_gb"}

    def test_the_artifact_covers_every_metric_a_detection_run_requires(self):
        artifact = self._run()
        self.assertEqual(sorted(self._required("detection", self._args()) - set(artifact["metrics"])), [])
        self.assertIn("data_loader_images_per_sec", artifact["metrics"])

    def test_the_artifact_parses_through_the_metrics_contract(self):
        from cvs.lib.training.pytorch_vision.utils.metrics import to_training_metrics

        artifact = self._run()
        parsed = to_training_metrics(artifact)
        self.assertEqual(parsed["training.eval_sample_count"], 8.0)
        self.assertNotIn("training.checkpoint_loss_delta", parsed)
        self.assertEqual(json.loads(json.dumps(artifact))["harness"], "task")

    def test_the_artifact_records_what_the_job_cross_checks(self):
        artifact = self._run()
        for key in ("harness", "task", "task_options", "model_id", "pretrained", "fsdp_strategy"):
            self.assertIn(key, artifact)

    def test_a_multimodal_run_reports_tokens_and_no_loader_rate(self):
        artifact = self._run(task=_FakeVLM, name="vlm_sft", args=self._args(task="vlm_sft"))
        metrics = artifact["metrics"]
        self.assertNotIn("data_loader_images_per_sec", metrics)
        self.assertEqual(sorted(self._required("vlm_sft", self._args()) - set(metrics)), [])
        self.assertEqual(artifact["processed_tokens"], 5 * artifact["processed_images"])

    def test_the_checkpoint_keys_the_metrics_side_dropped_are_not_invented(self):
        metrics = self._run()["metrics"]
        self.assertNotIn("checkpoint_loss_delta", metrics)
        self.assertNotIn("checkpoint_resume_optimizer_max_abs_delta", metrics)
        self.assertEqual(metrics["checkpoint_state_match"], 1.0)
        self.assertEqual(metrics["checkpoint_resume_model_max_abs_delta"], 0.0)
        self.assertFalse(self.checkpoint.exists())

    def test_completed_steps_is_the_number_of_steps_run(self):
        artifact = self._run()
        self.assertEqual(artifact["completed_steps"], 3)
        self.assertEqual(len(artifact["step_times_ms"]), 3)
        self.assertEqual(artifact["processed_images"], 3 * 2 * 2)
        self.assertEqual(artifact["milestone_losses"].keys(), {"2", "3"})
        self.assertEqual([p["step"] for p in artifact["loss_time_series"]], [1, 2, 3])

    def test_zero_measured_steps_is_a_named_error_not_a_crash_on_an_empty_list(self):
        with self.assertRaisesRegex(RuntimeError, "no measured step completed"):
            self._run(args=self._args(measure_steps=0))

    def test_the_duration_cap_is_decided_by_the_collective_helper_every_step(self):
        with mock.patch.object(benchmark, "_duration_cap_reached", side_effect=[False, False, True]) as cap:
            artifact = self._run()
        self.assertEqual(artifact["completed_steps"], 2)
        self.assertEqual(cap.call_count, 3)

    def test_a_cap_that_expires_before_the_first_step_is_a_named_error(self):
        with mock.patch.object(benchmark, "_duration_cap_reached", return_value=True):
            with self.assertRaisesRegex(RuntimeError, "no measured step completed"):
                self._run()

    def test_an_evaluation_that_scored_a_different_count_is_an_error(self):
        class Short(_FakeTask):
            scored = 7

        with self.assertRaisesRegex(RuntimeError, "detection evaluation scored 7 samples, expected 8"):
            self._run(task=Short)

    def test_the_evaluation_is_stamped_after_it_finished(self):
        ticks = iter(range(10_000))
        with mock.patch.object(real_base.time, "perf_counter", side_effect=lambda: float(next(ticks))):
            artifact = self._run()
        self.assertGreater(artifact["evaluations"][0]["time_seconds"], artifact["measurement_window_s"])

    def test_a_loader_shorter_than_the_benchmark_fails_before_training(self):
        with self.assertRaisesRegex(RuntimeError, "data loader benchmark needs"):
            self._run(args=self._args(loader_benchmark_steps=50))


@unittest.skipIf(torch is None, "PyTorch is only installed in the benchmark container")
class TestCheckpointRoundTrip(_OneRankGroup):
    """The DDP round trip: a corrupted reload and a rank 0 failure are both reported."""

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "sub" / "ckpt.pt"
        self.model = SimpleNamespace(module=_tiny_state())

    def _roundtrip(self, **overrides):
        args = _args(checkpoint_path=str(self.path), **overrides)
        with self._cpu_cuda():
            return real_base.checkpoint_roundtrip(benchmark, self.model, args, torch.device("cpu"), 0)

    def test_an_exact_reload_matches_and_the_file_is_removed(self):
        before = {k: v.clone() for k, v in self.model.module.state_dict().items()}
        result = self._roundtrip()
        self.assertEqual(result["checkpoint_state_match"], 1.0)
        self.assertEqual(result["checkpoint_resume_model_max_abs_delta"], 0.0)
        self.assertFalse(self.path.exists())
        for key, value in self.model.module.state_dict().items():
            self.assertTrue(torch.equal(value, before[key]))

    def test_the_checkpoint_is_kept_on_request(self):
        self._roundtrip(keep_checkpoint=True)
        self.assertTrue(self.path.exists())

    def test_a_corrupted_reload_reports_a_mismatch_and_its_size(self):
        real_load = torch.load

        def corrupt(*args, **kwargs):
            loaded = real_load(*args, **kwargs)
            loaded["model"]["weight"] = loaded["model"]["weight"] + 0.25
            return loaded

        with mock.patch.object(real_base.torch, "load", side_effect=corrupt):
            result = self._roundtrip()
        self.assertEqual(result["checkpoint_state_match"], 0.0)
        self.assertAlmostEqual(result["checkpoint_resume_model_max_abs_delta"], 0.25, places=6)

    def test_a_load_that_restores_nothing_cannot_pass(self):
        # The live weights are zeroed before the load, so skipping it leaves a mismatch.
        with mock.patch.object(torch.nn.Module, "load_state_dict", return_value=None):
            result = self._roundtrip()
        self.assertEqual(result["checkpoint_state_match"], 0.0)

    def test_a_save_failure_is_raised_as_a_rank_zero_failure_and_leaves_no_file(self):
        with mock.patch.object(real_base.os, "fsync", side_effect=OSError("disk full")):
            with self.assertRaisesRegex(RuntimeError, "checkpoint round trip failed on rank 0: OSError: disk full"):
                self._roundtrip()
        self.assertFalse(self.path.exists())

    def test_a_failed_cleanup_is_not_swallowed(self):
        with mock.patch.object(Path, "unlink", side_effect=PermissionError("read-only")):
            with self.assertRaisesRegex(RuntimeError, "failed on rank 0: PermissionError: read-only"):
                self._roundtrip()

    def test_the_failure_that_ended_the_run_is_the_one_reported_when_cleanup_fails_too(self):
        with (
            mock.patch.object(torch.nn.Module, "load_state_dict", side_effect=RuntimeError("size mismatch")),
            mock.patch.object(Path, "unlink", side_effect=PermissionError("read-only")),
        ):
            with self.assertRaisesRegex(RuntimeError, "RuntimeError: size mismatch"):
                self._roundtrip()


if __name__ == "__main__":
    unittest.main()
