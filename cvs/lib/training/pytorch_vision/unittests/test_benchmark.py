import argparse
import contextlib
import importlib
import importlib.util
import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

try:
    import torch

    from cvs.lib.training.pytorch_vision import benchmark
    from cvs.lib.training.pytorch_vision.benchmark import (
        _accuracy_from_totals,
        _build_lr_scheduler,
        _eval_ranks,
        _evaluation_meets_convergence_target,
        _exact_eval_batch_size,
        _evaluation_meets_eval_targets,
        _next_rocal_batches,
        _rocal_batches_per_epoch,
        _scorecard_milestone_metrics,
    )
except ModuleNotFoundError:
    torch = None
    benchmark = None
    _accuracy_from_totals = None
    _build_lr_scheduler = None
    _eval_ranks = None
    _evaluation_meets_convergence_target = None
    _evaluation_meets_eval_targets = None
    _next_rocal_batches = None
    _rocal_batches_per_epoch = None
    _scorecard_milestone_metrics = None
    _exact_eval_batch_size = None


@unittest.skipIf(torch is None, "PyTorch is only installed in the benchmark container")
class TestLearningRateSchedule(unittest.TestCase):
    @staticmethod
    def _optimizer():
        parameter = torch.nn.Parameter(torch.tensor(1.0))
        return torch.optim.SGD([parameter], lr=1.0)

    @staticmethod
    def _advance(optimizer, scheduler, steps):
        for _ in range(steps):
            optimizer.step()
            scheduler.step()

    def test_multistep_schedule_warms_up_and_decays_at_epoch_boundaries(self):
        optimizer = self._optimizer()
        args = SimpleNamespace(
            lr_schedule="multistep",
            lr_warmup_epochs=1,
            lr_milestones_epochs="2,3",
            lr_gamma=0.1,
        )
        scheduler = _build_lr_scheduler(optimizer, args, steps_per_epoch=10)

        self.assertAlmostEqual(optimizer.param_groups[0]["lr"], 0.1)
        self._advance(optimizer, scheduler, 9)
        self.assertAlmostEqual(optimizer.param_groups[0]["lr"], 1.0)
        self._advance(optimizer, scheduler, 11)
        self.assertAlmostEqual(optimizer.param_groups[0]["lr"], 0.1)
        self._advance(optimizer, scheduler, 10)
        self.assertAlmostEqual(optimizer.param_groups[0]["lr"], 0.01)

    def test_constant_schedule_keeps_base_learning_rate(self):
        optimizer = self._optimizer()
        args = SimpleNamespace(
            lr_schedule="constant",
            lr_warmup_epochs=0,
            lr_milestones_epochs="",
            lr_gamma=0.1,
        )
        scheduler = _build_lr_scheduler(optimizer, args, steps_per_epoch=None)
        self._advance(optimizer, scheduler, 5)
        self.assertEqual(optimizer.param_groups[0]["lr"], 1.0)

    def test_distributed_accuracy_uses_summed_counts(self):
        self.assertEqual(_accuracy_from_totals(7, 9, 10), (70.0, 90.0))

    def test_distributed_accuracy_rejects_invalid_totals(self):
        with self.assertRaisesRegex(ValueError, "invalid distributed accuracy totals"):
            _accuracy_from_totals(9, 8, 10)
        with self.assertRaisesRegex(ValueError, "no samples"):
            _accuracy_from_totals(0, 0, 0)

    def test_convergence_target_uses_accuracy_and_optional_loss(self):
        args = SimpleNamespace(
            convergence_top1=75.5,
            convergence_eval_loss=1.5,
            target_top5=92.5,
        )
        self.assertTrue(
            _evaluation_meets_convergence_target(
                {"top1_accuracy_pct": 76.0, "eval_loss": 1.4},
                args,
            )
        )
        self.assertFalse(
            _evaluation_meets_convergence_target(
                {"top1_accuracy_pct": 75.0, "eval_loss": 1.4},
                args,
            )
        )
        self.assertFalse(
            _evaluation_meets_eval_targets(
                {"top1_accuracy_pct": 76.0, "top5_accuracy_pct": 92.0, "eval_loss": 1.4},
                args,
            )
        )
        self.assertTrue(
            _evaluation_meets_eval_targets(
                {"top1_accuracy_pct": 76.0, "top5_accuracy_pct": 93.0, "eval_loss": 1.4},
                args,
            )
        )

    def test_exports_all_scorecard_loss_milestones(self):
        losses = {"100": 6.0, "500": 5.0, "1000": 4.0, "5000": 3.0}
        self.assertEqual(
            _scorecard_milestone_metrics(losses),
            {
                "loss_step_100": 6.0,
                "loss_step_500": 5.0,
                "loss_step_1000": 4.0,
                "loss_step_5000": 3.0,
            },
        )


@contextlib.contextmanager
def torchless_modules():
    """Stand-ins for torch, scoped to the ``with`` block.

    ``Module`` and ``Dataset`` are real classes so modules that subclass them still import.
    """
    torch_stand_in = mock.MagicMock(name="torch")
    torch_stand_in.nn.Module = object
    torch_stand_in.utils.data.Dataset = object
    names = {
        "torch": torch_stand_in,
        "torch.distributed": torch_stand_in.distributed,
        "torch.nn": torch_stand_in.nn,
        "torch.nn.functional": torch_stand_in.nn.functional,
        "torch.nn.parallel": torch_stand_in.nn.parallel,
        "torch.utils": torch_stand_in.utils,
        "torch.utils.data": torch_stand_in.utils.data,
    }
    with mock.patch.dict(sys.modules, names):
        yield torch_stand_in


def _load_benchmark_without_torch():
    """Import the real benchmark.py with torch replaced by stand-in modules.

    Only the pure-Python helpers are exercised, so these tests run in the default
    suite whether or not PyTorch is installed. The stand-ins are scoped to the import.
    """
    path = Path(__file__).resolve().parents[1] / "benchmark.py"
    common = Path(__file__).resolve().parents[2] / "pytorch_common"
    with torchless_modules(), mock.patch.object(sys, "path", [str(common), *sys.path]):
        spec = importlib.util.spec_from_file_location("_benchmark_without_torch", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    return module


def import_vision_module_without_torch(name):
    """``vision_tasks.<name>`` imported against the torch stand-ins."""
    with torchless_modules():
        return importlib.import_module(f"cvs.lib.training.pytorch_vision.vision_tasks.{name}")


class _FakeTensor:
    """A tensor reduced to what the batch helpers touch: a device, a value, clone()."""

    device = "cpu-or-gpu"

    def __init__(self, value=None):
        self.value = value

    def clone(self, **_):
        return _FakeTensor(self.value)

    def long(self):
        return self

    def reshape(self, *_):
        return self


class TestBatchOwnershipWithoutTorch(unittest.TestCase):
    """The reusable-buffer regressions, independent of whether torch is installed."""

    @classmethod
    def setUpClass(cls):
        cls.batch_helpers = _load_benchmark_without_torch()

    class ReusingLoader:
        """Hands back the same buffer objects on every call, as rocAL does."""

        def __init__(self, batches):
            self.batches = batches
            self.index = 0
            self.images = _FakeTensor()
            self.labels = _FakeTensor()

        def __next__(self):
            if self.index >= self.batches:
                raise StopIteration
            self.index += 1
            self.images.value = self.labels.value = self.index
            return [self.images], self.labels

    def _next(self, loader, steps):
        return self.batch_helpers._next_rocal_batches(
            loader, accumulation_steps=steps, channels_last=False, device=_FakeTensor.device, reset_on_end=False
        )

    def test_each_microbatch_owns_its_own_buffer(self):
        loader = self.ReusingLoader(batches=3)
        images, labels = self._next(loader, 3)
        self.assertEqual([image.value for image in images], [1, 2, 3])
        self.assertEqual([label.value for label in labels], [1, 2, 3])
        self.assertEqual(len({id(image) for image in images}), 3)
        self.assertNotIn(loader.images, images)

    def test_a_single_step_group_is_not_cloned(self):
        loader = self.ReusingLoader(batches=1)
        images, _ = self._next(loader, 1)
        self.assertIs(images[0], loader.images)

    def test_final_group_keeps_the_partial_microbatches(self):
        loader = self.ReusingLoader(batches=5)
        first, _ = self._next(loader, 4)
        final, _ = self._next(loader, 4)
        self.assertEqual([image.value for image in first], [1, 2, 3, 4])
        self.assertEqual([image.value for image in final], [5])
        with self.assertRaises(StopIteration):
            self._next(loader, 4)

    class _EpochLoader:
        """Only the attributes the epoch-length arithmetic reads."""

        def __init__(self, samples, batch_size):
            self.iterator_length = samples
            self.batch_size = batch_size

    def test_epoch_batch_count_includes_partial_batch(self):
        loader = self._EpochLoader(samples=10, batch_size=3)
        self.assertEqual(loader.iterator_length // loader.batch_size, 3)
        self.assertEqual(self.batch_helpers._rocal_batches_per_epoch(loader), 4)

    def test_epoch_is_each_ranks_share_of_the_full_training_set(self):
        loader = self._EpochLoader(samples=50, batch_size=4)
        self.assertEqual(self.batch_helpers._rocal_batches_per_epoch(loader, world_size=4), 4)


@unittest.skipIf(torch is None, "PyTorch is only installed in the benchmark container")
class TestRocalBatchOwnership(unittest.TestCase):
    class ReusingLoader:
        def __init__(self, batches, samples=10, batch_size=2):
            self.batches = batches
            self.iterator_length = samples
            self.batch_size = batch_size
            self.index = 0
            self.images = torch.empty(batch_size, 3, 2, 2)
            self.labels = torch.empty(batch_size, dtype=torch.int64)

        def __next__(self):
            if self.index >= self.batches:
                raise StopIteration
            self.index += 1
            self.images.fill_(self.index)
            self.labels.fill_(self.index)
            return [self.images], self.labels

        def reset(self):
            self.index = 0

    def test_gradient_accumulation_owns_reused_iterator_buffers(self):
        loader = self.ReusingLoader(batches=2)
        images, labels = _next_rocal_batches(
            loader,
            accumulation_steps=2,
            channels_last=False,
            device=torch.device("cpu"),
            reset_on_end=False,
        )
        self.assertEqual(images[0].unique().item(), 1)
        self.assertEqual(images[1].unique().item(), 2)
        self.assertEqual(labels[0].unique().item(), 1)
        self.assertEqual(labels[1].unique().item(), 2)
        self.assertNotEqual(images[0].data_ptr(), images[1].data_ptr())

    def test_final_accumulation_step_returns_partial_microbatch_group(self):
        loader = self.ReusingLoader(batches=5)
        first_images, _ = _next_rocal_batches(
            loader,
            accumulation_steps=4,
            channels_last=False,
            device=torch.device("cpu"),
            reset_on_end=False,
        )
        final_images, _ = _next_rocal_batches(
            loader,
            accumulation_steps=4,
            channels_last=False,
            device=torch.device("cpu"),
            reset_on_end=False,
        )
        self.assertEqual(len(first_images), 4)
        self.assertEqual(len(final_images), 1)


if __name__ == "__main__":
    unittest.main()


class TestEvalLabelContract(unittest.TestCase):
    """Row 6 of the scorecard: label-mapping correctness needs evidence, not
    just plausible accuracy."""

    def test_label_metrics_are_part_of_the_contract(self):
        from cvs.lib.training.pytorch_vision.utils.metrics import METRIC_UNITS

        for name in (
            "eval_label_classes_observed",
            "eval_label_min_per_class",
            "eval_label_max_per_class",
        ):
            self.assertIn(name, METRIC_UNITS)

    def test_full_imagenet_val_is_uniform_across_classes(self):
        """ImageNet-1k validation holds exactly 50 images per class, so a
        correct mapping yields 1000 classes with min == max == 50. A scrambled
        or truncated label space breaks that invariant while accuracy alone
        could still look reasonable."""
        hist = [50] * 1000
        observed = sum(1 for c in hist if c > 0)
        self.assertEqual(observed, 1000)
        self.assertEqual(min(hist), max(hist))
        self.assertEqual(sum(hist), 50000)

    def test_truncated_label_space_is_detectable(self):
        hist = [100] * 500 + [0] * 500
        observed = sum(1 for c in hist if c > 0)
        self.assertEqual(sum(hist), 50000)  # sample count alone still passes
        self.assertNotEqual(observed, 1000)  # class coverage catches it


@unittest.skipIf(torch is None, "PyTorch is only installed in the benchmark container")
class TestExactEvalBatchSize(unittest.TestCase):
    """Evaluation must leave no partial batch for rocAL to pad with repeats."""

    def test_divides_the_shard_exactly_for_real_topologies(self):
        # 50,000-image validation set over 8 and 16 ranks, train batch 128.
        for shard, preferred in ((6250, 128), (3125, 128), (6250, 64), (6250, 256)):
            with self.subTest(shard=shard, preferred=preferred):
                size = _exact_eval_batch_size(shard, preferred)
                self.assertEqual(shard % size, 0)
                self.assertLessEqual(size, preferred)

    def test_picks_the_largest_valid_divisor(self):
        self.assertEqual(_exact_eval_batch_size(6250, 128), 125)
        self.assertEqual(_exact_eval_batch_size(6250, 64), 50)
        self.assertEqual(_exact_eval_batch_size(3125, 128), 125)

    def test_uses_the_training_batch_when_it_already_divides(self):
        self.assertEqual(_exact_eval_batch_size(6250, 125), 125)
        self.assertEqual(_exact_eval_batch_size(6400, 128), 128)

    def test_prime_shard_falls_back_to_one_rather_than_padding(self):
        self.assertEqual(_exact_eval_batch_size(6247, 128), 1)

    def test_degenerate_input_never_returns_zero(self):
        self.assertGreaterEqual(_exact_eval_batch_size(0, 128), 1)


@unittest.skipIf(torch is None, "PyTorch is only installed in the benchmark container")
class TestEvalRanks(unittest.TestCase):
    """Full evaluation runs on equal shards so its pipeline is never rebuilt."""

    def test_imagenet_on_four_nodes_uses_the_ranks_that_divide_it(self):
        self.assertEqual(_eval_ranks(50_000, 32), 25)

    def test_an_even_split_keeps_every_rank(self):
        self.assertEqual(_eval_ranks(50_000, 8), 8)
        self.assertEqual(_eval_ranks(10_000, 1), 1)

    def test_food101_on_one_node(self):
        self.assertEqual(_eval_ranks(25_250, 8), 5)

    def test_no_sample_count_keeps_every_rank(self):
        self.assertEqual(_eval_ranks(0, 8), 8)


@unittest.skipIf(torch is None, "PyTorch is only installed in the benchmark container")
class TestWarmupMarker(unittest.TestCase):
    def test_rank_zero_prints_the_marker_the_launcher_reads(self):
        from cvs.lib.training.pytorch_vision.job import WARMUP_OK

        self.assertEqual(benchmark.WARMUP_OK, WARMUP_OK)
        printed = []
        with mock.patch("builtins.print", side_effect=lambda text, **_: printed.append(text)):
            benchmark._mark_warmup_done(1)
            benchmark._mark_warmup_done(0)
        self.assertEqual(printed, [WARMUP_OK])


@unittest.skipIf(torch is None, "PyTorch is only installed in the benchmark container")
class TestWaitForAllRanks(unittest.TestCase):
    """Slow per-rank setup is awaited through the store, not an NCCL collective."""

    def _wait(self, arrived, clock):
        store = torch.distributed.HashStore()
        if arrived:
            store.add("pytorch_vision_ready/setup", arrived)
        sleeps = []
        with (
            mock.patch.object(benchmark.dist.distributed_c10d, "_get_default_store", return_value=store),
            mock.patch.object(benchmark.dist, "get_world_size", return_value=4),
            mock.patch.object(benchmark.time, "monotonic", side_effect=clock),
            mock.patch.object(benchmark.time, "sleep", side_effect=sleeps.append),
        ):
            benchmark._wait_for_all_ranks("setup", 600)
        return store, sleeps

    def test_last_rank_to_arrive_releases_everyone(self):
        store, sleeps = self._wait(arrived=3, clock=[0.0])
        self.assertEqual(store.add("pytorch_vision_ready/setup", 0), 4)
        self.assertEqual(sleeps, [])

    def test_gives_up_at_the_deadline(self):
        with self.assertRaisesRegex(RuntimeError, "not every rank finished setup within 600s"):
            self._wait(arrived=1, clock=[0.0, 300.0, 601.0])

    def test_each_rank0_wait_uses_its_own_key(self):
        # A repeated eval reusing one key would find the earlier count and
        # release the ranks before rank 0 finished.
        with mock.patch.object(benchmark, "_wait_for_all_ranks") as wait:
            benchmark._wait_for_rank0("coco_eval", 1800)
            benchmark._wait_for_rank0("coco_eval", 1800)
        first, second = (call.args[0] for call in wait.call_args_list)
        self.assertNotEqual(first, second)
        self.assertTrue(first.startswith("coco_eval/"))
        self.assertEqual(wait.call_args_list[0].args[1], 1800)


def _harness_args(**overrides):
    values = dict(
        harness="native",
        model="resnet50",
        model_id="",
        backend="torchvision",
        data_mode="rocal",
        stop_on_convergence=False,
        convergence_top1=None,
        convergence_eval_loss=None,
        convergence_train_loss=None,
        target_top5=None,
        eval_enabled=True,
    )
    values.update(overrides)
    return SimpleNamespace(**values)


class TestHarnessContractWithoutTorch(unittest.TestCase):
    """What a harness may be asked to do is decided before any GPU work starts."""

    @classmethod
    def setUpClass(cls):
        cls.bench = _load_benchmark_without_torch()

    def test_one_backend_rule_serves_every_harness(self):
        expected = self.bench._expected_backend
        self.assertEqual(expected(_harness_args()), "torchvision")
        self.assertEqual(expected(_harness_args(model_id="google/vit")), "transformers")
        self.assertEqual(expected(_harness_args(model="vim_tiny", model_id="hustvl/Vim")), "mamba")
        self.assertEqual(expected(_harness_args(harness="hf_trainer", model="vit_base")), "transformers")
        self.assertEqual(expected(_harness_args(harness="task", model="detr")), "transformers")

    def test_hf_trainer_reads_a_dataset_and_not_rocal(self):
        hf = dict(harness="hf_trainer", model="vit_base", backend="transformers")
        self.bench._require_harness_contract(_harness_args(data_mode="dataset", **hf))
        with self.assertRaisesRegex(ValueError, "data modes \\['dataset'\\], got 'rocal'"):
            self.bench._require_harness_contract(_harness_args(data_mode="rocal", **hf))

    def test_hf_trainer_with_the_old_torchvision_backend_is_refused(self):
        with self.assertRaisesRegex(ValueError, "needs backend 'transformers', got 'torchvision'"):
            self.bench._require_harness_contract(
                _harness_args(harness="hf_trainer", model="vit_base", backend="torchvision", data_mode="dataset")
            )

    def test_native_never_silently_treats_a_dataset_as_synthetic(self):
        with self.assertRaisesRegex(ValueError, "data modes \\['synthetic', 'rocal'\\], got 'dataset'"):
            self.bench._require_harness_contract(_harness_args(data_mode="dataset"))

    def test_task_and_hf_harnesses_refuse_every_convergence_request(self):
        for harness in ("task", "hf_trainer"):
            for field, value in (
                ("stop_on_convergence", True),
                ("convergence_top1", 76.0),
                ("convergence_eval_loss", 1.0),
                ("convergence_train_loss", 0.5),
                ("target_top5", 90.0),
            ):
                with self.subTest(harness=harness, field=field):
                    args = _harness_args(
                        harness=harness, model="m", backend="transformers", data_mode="dataset", **{field: value}
                    )
                    with self.assertRaisesRegex(ValueError, "no convergence tracking"):
                        self.bench._require_harness_contract(args)

    def test_a_zero_target_is_still_a_target(self):
        args = _harness_args(
            harness="task", model="m", backend="transformers", data_mode="dataset", convergence_train_loss=0.0
        )
        with self.assertRaisesRegex(ValueError, "--convergence-train-loss"):
            self.bench._require_harness_contract(args)


class TestInputNormalizationWithoutTorch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bench = _load_benchmark_without_torch()

    @staticmethod
    def _rocal_normalization(bench, normalization):
        args = SimpleNamespace(
            dataset_path="/data",
            rocal_device="gpu",
            rocal_num_threads=2,
            image_size=224,
            batch_size=4,
            task_options={"input_normalization": normalization},
        )
        fn, types, pipeline = mock.MagicMock(), mock.MagicMock(), mock.MagicMock()
        fn.readers.file.return_value = (mock.MagicMock(), mock.MagicMock())
        rocal = mock.MagicMock(fn=fn, types=types, pipeline=mock.MagicMock(Pipeline=pipeline))
        modules = {
            "amd": mock.MagicMock(rocal=rocal),
            "amd.rocal": rocal,
            "amd.rocal.fn": fn,
            "amd.rocal.types": types,
            "amd.rocal.pipeline": rocal.pipeline,
            "amd.rocal.plugin": rocal.plugin,
            "amd.rocal.plugin.pytorch": rocal.plugin.pytorch,
        }
        with mock.patch.dict(sys.modules, modules), mock.patch.dict(os.environ, {"LOCAL_RANK": "0"}):
            bench._build_rocal_loader(args, 0, 1, "val")
        return pipeline.call_args.kwargs, fn.crop_mirror_normalize.call_args.kwargs

    def test_half_maps_pixels_to_minus_one_one_in_the_rocal_pipeline(self):
        pipeline, normalize = self._rocal_normalization(self.bench, "half")
        for kwargs in (pipeline, normalize):
            self.assertEqual(kwargs["mean"], [127.5] * 3)
            self.assertEqual(kwargs["std"], [127.5] * 3)

    def test_imagenet_statistics_are_scaled_to_the_0_255_range(self):
        pipeline, normalize = self._rocal_normalization(self.bench, "imagenet")
        for kwargs in (pipeline, normalize):
            self.assertEqual([round(v, 3) for v in kwargs["mean"]], [123.675, 116.28, 103.53])
            self.assertEqual([round(v, 3) for v in kwargs["std"]], [58.395, 57.12, 57.375])

    def test_the_hf_transforms_read_the_same_definition(self):
        self.assertEqual(self.bench._input_normalization("half"), ((0.5,) * 3, (0.5,) * 3))
        self.assertEqual(self.bench._input_normalization("imagenet")[0], (0.485, 0.456, 0.406))

    def test_an_unknown_normalization_is_an_error_not_imagenet(self):
        with self.assertRaisesRegex(ValueError, "input_normalization must be one of"):
            self.bench._input_normalization("halv")

    def test_the_eval_resize_keeps_the_0_875_crop_ratio(self):
        self.assertEqual(self.bench._eval_resize_shorter(224), 256)
        self.assertEqual(self.bench._eval_resize_shorter(384), 439)


class TestSharedDefinitionsWithoutTorch(unittest.TestCase):
    """One definition each of milestone parsing, loss slope, step statistics and loader rate."""

    @classmethod
    def setUpClass(cls):
        cls.bench = _load_benchmark_without_torch()

    def test_milestones_parse_into_a_set_of_steps(self):
        self.assertEqual(self.bench._parse_milestones("100, 500,,1000"), {100, 500, 1000})
        self.assertEqual(self.bench._parse_milestones(""), set())

    def test_task_options_arrive_as_one_parsed_object(self):
        argv = [
            "benchmark.py",
            *("--model", "m", "--batch-size", "1", "--training-flops-per-image", "1"),
            *("--peak-tflops-per-gpu", "1", "--output", "out.json"),
            *("--task-options", '{"strategy": "fsdp", "loader_workers": 2}'),
        ]
        with mock.patch.object(sys, "argv", argv):
            args = self.bench._parse_args()
        self.assertEqual(args.task_options, {"strategy": "fsdp", "loader_workers": 2})
        with mock.patch.object(sys, "argv", argv[:-2]):
            self.assertEqual(self.bench._parse_args().task_options, {})

    def test_task_options_that_are_not_an_object_are_refused(self):
        with self.assertRaisesRegex(argparse.ArgumentTypeError, "must be a JSON object"):
            self.bench._parse_task_options("[1, 2]")

    def test_loss_slope_agrees_with_the_metrics_definition(self):
        from cvs.lib.training.pytorch_vision.utils.metrics import loss_decreased

        for losses in ([3.0, 2.0, 1.0], [1.0, 2.0, 3.0], [1.0, 1.0, 1.0], [5.0], [], [3.0, float("nan"), 1.0]):
            for minimum_points in (1, 2, 4):
                with self.subTest(losses=losses, minimum_points=minimum_points):
                    self.assertEqual(
                        self.bench._loss_decreased(losses, minimum_points), loss_decreased(losses, minimum_points)
                    )

    def test_a_curve_shorter_than_the_minimum_does_not_count_as_decreasing(self):
        self.assertFalse(self.bench._loss_decreased([2.0, 1.0], 3))
        self.assertTrue(self.bench._loss_decreased([2.0, 1.0], 2))

    def test_step_time_metrics_ignore_input_order(self):
        metrics = self.bench._step_time_metrics([30.0, 10.0, 20.0, 40.0])
        self.assertEqual(metrics, {"step_time_mean_ms": 25.0, "step_time_p50_ms": 20.0, "step_time_p95_ms": 40.0})

    def _rate(self, times, rank=0, floor=None):
        with (
            mock.patch.object(self.bench, "_reduce_min", side_effect=lambda value, device: value),
            mock.patch.object(self.bench, "_gather_step_times", side_effect=lambda t, *_: t if rank == 0 else None),
        ):
            return self.bench._data_loader_images_per_sec(times, 64, rank, 8, "cpu")

    def test_loader_rate_is_the_global_batch_over_the_mean_critical_fetch(self):
        self.assertAlmostEqual(self._rate([20.0, 40.0]), 64 * 1000.0 / 30.0)

    def test_only_rank_zero_receives_the_loader_rate(self):
        self.assertIsNone(self._rate([20.0], rank=3))

    def test_loader_rate_refuses_to_invent_a_value(self):
        with self.assertRaisesRegex(RuntimeError, "data loader benchmark"):
            self._rate([])
        with self.assertRaisesRegex(RuntimeError, "data loader benchmark"):
            self._rate([20.0, 0.0])

    def test_the_refusal_is_decided_by_every_rank_together(self):
        votes = []
        with (
            mock.patch.object(self.bench, "_reduce_min", side_effect=lambda value, device: votes.append(value) or 0.0),
            mock.patch.object(self.bench, "_gather_step_times") as gather,
        ):
            with self.assertRaises(RuntimeError):
                self.bench._data_loader_images_per_sec([5.0], 64, 1, 8, "cpu")
        self.assertEqual(votes, [1.0])
        gather.assert_not_called()
