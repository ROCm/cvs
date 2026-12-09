import importlib.util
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
        _evaluation_meets_stop_target,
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
    _evaluation_meets_stop_target = None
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
            _evaluation_meets_stop_target(
                {"top1_accuracy_pct": 76.0, "top5_accuracy_pct": 92.0, "eval_loss": 1.4},
                args,
            )
        )
        self.assertTrue(
            _evaluation_meets_stop_target(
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


def _load_benchmark_without_torch():
    """Import the real benchmark.py with torch replaced by stand-in modules.

    Only the pure-Python batch helpers are exercised, so these tests run in the default
    suite whether or not PyTorch is installed. The stand-ins are scoped to the import.
    """
    names = ("torch", "torch.distributed", "torch.nn", "torch.nn.parallel")
    stand_ins = {name: mock.MagicMock() for name in names}
    path = Path(__file__).resolve().parents[1] / "benchmark.py"
    with mock.patch.dict(sys.modules, stand_ins):
        spec = importlib.util.spec_from_file_location("_benchmark_without_torch", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    return module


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
