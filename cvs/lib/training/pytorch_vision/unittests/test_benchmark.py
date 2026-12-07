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
        _build_lr_scheduler,
        _next_rocal_batches,
        _rocal_batches_per_epoch,
    )
except ModuleNotFoundError:
    torch = None
    benchmark = None
    _build_lr_scheduler = None
    _next_rocal_batches = None
    _rocal_batches_per_epoch = None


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
