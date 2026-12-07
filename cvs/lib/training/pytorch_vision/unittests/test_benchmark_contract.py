"""Contract tests for the container-side benchmark that need neither torch nor rocAL.

benchmark.py is loaded against stand-in ``torch`` and ``amd.rocal`` modules, so these
run in every environment. The real GPU smoke stays the integration test.
"""

import contextlib
import importlib.util
import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

_BENCHMARK = Path(__file__).resolve().parents[1] / "benchmark.py"


def load_benchmark():
    fake_torch = mock.MagicMock(name="torch")
    fakes = {
        "torch": fake_torch,
        "torch.distributed": fake_torch.distributed,
        "torch.nn": fake_torch.nn,
        "torch.nn.parallel": fake_torch.nn.parallel,
    }
    spec = importlib.util.spec_from_file_location("_vision_benchmark_under_test", _BENCHMARK)
    module = importlib.util.module_from_spec(spec)
    with mock.patch.dict(sys.modules, fakes):
        spec.loader.exec_module(module)
    return module


benchmark = load_benchmark()


class _Recorder:
    def __init__(self):
        self.events = []


class _Loss:
    def __init__(self, name, events):
        self.name = name
        self.events = events

    def __truediv__(self, divisor):
        return _Scaled(self, divisor)

    def detach(self):
        return self


class _Scaled:
    def __init__(self, loss, divisor):
        self.loss = loss
        self.divisor = divisor

    def backward(self):
        self.loss.events.append(("backward", self.loss.name, self.divisor))


class _Model:
    def __init__(self, events, ddp=True):
        self.events = events
        if ddp:
            self.no_sync = self._no_sync

    @contextlib.contextmanager
    def _no_sync(self):
        self.events.append(("no_sync", "enter"))
        yield
        self.events.append(("no_sync", "exit"))

    def __call__(self, images):
        self.events.append(("forward", images))
        return images

    def parameters(self):
        return ["p"]


class _Optimizer:
    def __init__(self, events):
        self.events = events

    def zero_grad(self, set_to_none):
        self.events.append(("zero_grad", set_to_none))

    def step(self):
        self.events.append(("step",))


def _train_step(microbatches, ddp=True, grad_norms=None, precision="FP32"):
    events = []
    loss_fn = lambda output, labels: _Loss(labels, events)  # noqa: E731
    batches = [f"img{i}" for i in range(microbatches)]
    labels = [f"loss{i}" for i in range(microbatches)]
    with mock.patch.object(benchmark.torch, "stack", side_effect=lambda items: SimpleNamespace(mean=lambda: items)):
        mean_of = benchmark._train_step(
            _Model(events, ddp), _Optimizer(events), loss_fn, batches, labels, precision, grad_norms
        )
    return events, mean_of


class TestPercentile(unittest.TestCase):
    def test_input_order_does_not_change_the_result(self):
        values = [9.0, 1.0, 5.0, 3.0, 7.0, 2.0, 8.0, 4.0, 6.0, 10.0]
        self.assertEqual(benchmark._percentile(values, 50), 5.0)
        self.assertEqual(benchmark._percentile(values, 95), 10.0)
        self.assertEqual(benchmark._percentile(sorted(values), 50), benchmark._percentile(values, 50))
        self.assertEqual(values[0], 9.0)

    def test_single_value_and_low_percentile(self):
        self.assertEqual(benchmark._percentile([4.0], 95), 4.0)
        self.assertEqual(benchmark._percentile([3.0, 1.0, 2.0], 0), 1.0)


class TestIteratorFailureMessage(unittest.TestCase):
    def test_the_failing_rank_reports_its_own_cause(self):
        error = benchmark._iterator_failure("training", "ValueError: bad jpeg")
        self.assertIn("failed on this rank: ValueError: bad jpeg", str(error))

    def test_a_healthy_rank_says_a_peer_failed(self):
        message = str(benchmark._iterator_failure("eval", None))
        self.assertIn("eval iterator failed on another rank", message)
        self.assertNotIn("None", message)


class TestTrainStep(unittest.TestCase):
    def test_only_the_last_microbatch_synchronizes_gradients(self):
        events, _ = _train_step(3)
        syncs = [event for event in events if event[0] == "no_sync"]
        self.assertEqual(syncs, [("no_sync", "enter"), ("no_sync", "exit")] * 2)
        forwards = [index for index, event in enumerate(events) if event[0] == "forward"]
        enters = [index for index, event in enumerate(events) if event == ("no_sync", "enter")]
        exits = [index for index, event in enumerate(events) if event == ("no_sync", "exit")]
        self.assertTrue(all(enter < forward for enter, forward in zip(enters, forwards[:2])))
        self.assertTrue(exits[1] < forwards[2])

    def test_each_microbatch_is_scaled_so_the_update_averages_them(self):
        events, _ = _train_step(4)
        scales = [event[2] for event in events if event[0] == "backward"]
        self.assertEqual(scales, [4, 4, 4, 4])

    def test_the_optimizer_clears_before_and_steps_once_after_every_backward(self):
        events, _ = _train_step(3)
        names = [event[0] for event in events]
        self.assertEqual(names[0], "zero_grad")
        self.assertEqual(names.count("step"), 1)
        self.assertEqual(names[-1], "step")
        self.assertLess(max(index for index, name in enumerate(names) if name == "backward"), names.index("step"))

    def test_a_single_microbatch_never_enters_no_sync(self):
        events, _ = _train_step(1)
        self.assertFalse([event for event in events if event[0] == "no_sync"])
        self.assertEqual(sum(event[0] == "backward" for event in events), 1)

    def test_a_model_without_no_sync_still_accumulates(self):
        events, _ = _train_step(3, ddp=False)
        self.assertEqual(sum(event[0] == "backward" for event in events), 3)
        self.assertEqual(sum(event[0] == "step" for event in events), 1)

    def test_the_returned_loss_is_the_mean_of_every_microbatch(self):
        _, losses = _train_step(3)
        self.assertEqual([loss.name for loss in losses], ["loss0", "loss1", "loss2"])

    def test_the_gradient_norm_is_measured_before_the_update(self):
        norms = []
        with mock.patch.object(benchmark.torch.nn.utils, "clip_grad_norm_", return_value=2.5) as clip:
            events, _ = _train_step(2, grad_norms=norms)
        self.assertEqual(norms, [2.5])
        self.assertEqual(clip.call_args.args[1], float("inf"))


def _loader(split, rank=0, world_size=1, batch_size=None, rocal_device="gpu"):
    args = SimpleNamespace(
        dataset_path="/data/imagenet",
        rocal_device=rocal_device,
        rocal_num_threads=4,
        image_size=224,
        batch_size=64,
    )
    fn, types = mock.MagicMock(name="fn"), mock.MagicMock(name="types")
    fn.readers.file.return_value = (mock.MagicMock(name="jpegs"), mock.MagicMock(name="labels"))
    pipeline, iterator = mock.MagicMock(name="Pipeline"), mock.MagicMock(name="Iterator")
    plugin = mock.MagicMock(pytorch=mock.MagicMock(ROCALClassificationIterator=iterator))
    rocal = mock.MagicMock(fn=fn, types=types, pipeline=mock.MagicMock(Pipeline=pipeline), plugin=plugin)
    modules = {
        "amd": mock.MagicMock(rocal=rocal),
        "amd.rocal": rocal,
        "amd.rocal.fn": fn,
        "amd.rocal.types": types,
        "amd.rocal.pipeline": rocal.pipeline,
        "amd.rocal.plugin": plugin,
        "amd.rocal.plugin.pytorch": plugin.pytorch,
    }
    with mock.patch.dict(sys.modules, modules), mock.patch.dict(os.environ, {"LOCAL_RANK": "3"}):
        result = benchmark._build_rocal_loader(args, rank, world_size, split, batch_size)
    return SimpleNamespace(fn=fn, types=types, pipeline=pipeline, iterator=iterator, result=result)


class TestRocalLoaderShards(unittest.TestCase):
    def test_training_reads_the_whole_set_on_every_rank(self):
        loaded = _loader("train", rank=5, world_size=8)
        decode = loaded.fn.decoders.image.call_args.kwargs
        self.assertEqual((decode["shard_id"], decode["num_shards"]), (0, 1))
        self.assertTrue(decode["random_shuffle"])
        self.assertEqual(decode["file_root"], "/data/imagenet/train")

    def test_training_seeds_each_rank_differently(self):
        seeds = {_loader("train", rank=rank, world_size=8).pipeline.call_args.kwargs["seed"] for rank in range(8)}
        self.assertEqual(len(seeds), 8)

    def test_validation_gives_each_rank_its_own_contiguous_shard(self):
        loaded = _loader("val", rank=5, world_size=8)
        decode = loaded.fn.decoders.image.call_args.kwargs
        self.assertEqual((decode["shard_id"], decode["num_shards"]), (5, 8))
        self.assertFalse(decode["random_shuffle"])
        self.assertTrue(decode["stick_to_shard"])
        self.assertEqual(decode["file_root"], "/data/imagenet/val")

    def test_validation_fills_the_last_batch_so_no_class_is_lost(self):
        loaded = _loader("val", rank=1, world_size=8)
        decode = loaded.fn.decoders.image.call_args.kwargs
        self.assertIs(decode["last_batch_policy"], loaded.types.LAST_BATCH_FILL)
        self.assertTrue(decode["pad_last_batch"])

    def test_only_training_pads_the_reader_and_flips_images(self):
        train, val = _loader("train"), _loader("val")
        self.assertTrue(train.fn.readers.file.call_args.kwargs["pad_last_batch"])
        self.assertFalse(val.fn.readers.file.call_args.kwargs["pad_last_batch"])
        self.assertEqual(train.fn.random.coin_flip.call_args.kwargs["probability"], 0.5)
        self.assertEqual(val.fn.random.coin_flip.call_args.kwargs["probability"], 0.0)

    def test_the_batch_size_override_and_device_follow_the_arguments(self):
        loaded = _loader("val", batch_size=10, rocal_device="cpu")
        self.assertEqual(loaded.pipeline.call_args.kwargs["batch_size"], 10)
        self.assertTrue(loaded.pipeline.call_args.kwargs["rocal_cpu"])
        self.assertEqual(loaded.pipeline.call_args.kwargs["device_id"], 3)
        self.assertEqual(loaded.iterator.call_args.kwargs["device"], "cpu")
        self.assertEqual(_loader("train").pipeline.call_args.kwargs["batch_size"], 64)
        self.assertEqual(_loader("train").iterator.call_args.kwargs["device"], "cuda")


def _stop_args(**overrides):
    values = dict(
        convergence_top1=None,
        convergence_eval_loss=None,
        convergence_train_loss=None,
        target_top5=None,
    )
    values.update(overrides)
    return SimpleNamespace(**values)


def _evaluation(top1=80.0, top5=95.0, eval_loss=1.0):
    return {"top1_accuracy_pct": top1, "top5_accuracy_pct": top5, "eval_loss": eval_loss}


def _decision(args, losses, evaluation):
    series = [{"loss": loss} for loss in losses]
    reached = benchmark._train_loss_target_reached(series, args)
    return benchmark._evaluation_meets_stop_target(evaluation, args, reached)


class TestStopDecision(unittest.TestCase):
    ARGS = dict(convergence_top1=75.0, convergence_train_loss=2.0)

    def test_evaluation_met_first_waits_for_the_training_loss(self):
        args = _stop_args(**self.ARGS)
        self.assertFalse(_decision(args, [3.0, 2.5], _evaluation(top1=80.0)))
        self.assertTrue(_decision(args, [3.0, 2.5, 1.9], _evaluation(top1=80.0)))

    def test_training_loss_met_first_waits_for_the_evaluation(self):
        args = _stop_args(**self.ARGS)
        self.assertFalse(_decision(args, [3.0, 1.9], _evaluation(top1=70.0)))
        self.assertTrue(_decision(args, [3.0, 1.9], _evaluation(top1=76.0)))

    def test_a_training_loss_that_rose_again_still_counts_as_reached(self):
        self.assertTrue(_decision(_stop_args(**self.ARGS), [1.9, 2.4], _evaluation(top1=80.0)))

    def test_a_training_loss_only_target_stops_once_the_loss_is_reached(self):
        args = _stop_args(convergence_train_loss=2.0)
        self.assertFalse(_decision(args, [3.0, 2.5], _evaluation()))
        self.assertTrue(_decision(args, [3.0, 1.5], _evaluation()))

    def test_top5_and_eval_loss_still_have_to_hold(self):
        args = _stop_args(convergence_train_loss=2.0, target_top5=94.0, convergence_eval_loss=1.2)
        self.assertFalse(_decision(args, [1.0], _evaluation(top5=93.0)))
        self.assertFalse(_decision(args, [1.0], _evaluation(eval_loss=1.5)))
        self.assertTrue(_decision(args, [1.0], _evaluation(top5=95.0, eval_loss=1.0)))

    def test_without_a_training_loss_target_the_evaluation_alone_decides(self):
        args = _stop_args(convergence_top1=75.0)
        self.assertTrue(_decision(args, [], _evaluation(top1=80.0)))
        self.assertFalse(_decision(args, [], _evaluation(top1=70.0)))

    def test_the_artifact_convergence_point_does_not_wait_for_the_training_loss(self):
        args = _stop_args(**self.ARGS)
        self.assertTrue(benchmark._evaluation_meets_stop_target(_evaluation(top1=80.0), args))


if __name__ == "__main__":
    unittest.main()
