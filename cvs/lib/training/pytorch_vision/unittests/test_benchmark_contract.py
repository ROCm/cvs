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
_COMMON = Path(__file__).resolve().parents[2] / "pytorch_common"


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
    with mock.patch.dict(sys.modules, fakes), mock.patch.object(sys, "path", [str(_COMMON), *sys.path]):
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
        task_options={"input_normalization": "imagenet"},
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
        stop_on_convergence=False,
        eval_enabled=True,
        data_mode="rocal",
    )
    values.update(overrides)
    return SimpleNamespace(**values)


def _evaluation(top1=80.0, top5=95.0, eval_loss=1.0):
    return {"top1_accuracy_pct": top1, "top5_accuracy_pct": top5, "eval_loss": eval_loss}


def _tracker(args, peers=(), votes=None):
    """A tracker whose vote is this rank's flag reduced with fixed flags from its peers."""

    def reduce_min(value, device):
        if votes is not None:
            votes.append(value)
        return min([value, *peers])

    return benchmark.ConvergenceTracker(args, "cuda:0", reduce_min=reduce_min)


class TestConvergenceTracker(unittest.TestCase):
    """Each target is judged on agreed votes, so every rank stops and reports the same point."""

    ARGS = dict(convergence_top1=75.0, convergence_train_loss=2.0)

    def test_evaluation_met_first_waits_for_the_training_loss(self):
        tracker = _tracker(_stop_args(stop_on_convergence=True, **self.ARGS))
        self.assertFalse(tracker.observe_evaluation(10, 1.0, _evaluation(top1=80.0)))
        self.assertFalse(tracker.observe_sample(20, 2.0, [{"loss": 3.0}, {"loss": 2.5}]))
        self.assertFalse(tracker.observe_sample(30, 3.0, [{"loss": 3.0}, {"loss": 2.5}, {"loss": 1.9}]))
        self.assertTrue(tracker.observe_evaluation(40, 4.0, _evaluation(top1=80.0)))
        self.assertEqual(tracker.point(), {"step": 30, "time_seconds": 3.0})

    def test_training_loss_met_first_waits_for_the_evaluation(self):
        tracker = _tracker(_stop_args(stop_on_convergence=True, **self.ARGS))
        self.assertFalse(tracker.observe_sample(20, 2.0, [{"loss": 3.0}, {"loss": 1.9}]))
        self.assertFalse(tracker.observe_evaluation(30, 3.0, _evaluation(top1=70.0)))
        self.assertTrue(tracker.observe_evaluation(40, 4.0, _evaluation(top1=76.0)))
        self.assertEqual(tracker.point()["step"], 40)

    def test_a_training_loss_that_rose_again_still_counts_as_reached(self):
        tracker = _tracker(_stop_args(stop_on_convergence=True, **self.ARGS))
        tracker.observe_sample(20, 2.0, [{"loss": 1.9}, {"loss": 2.4}])
        self.assertTrue(tracker.observe_evaluation(30, 3.0, _evaluation(top1=80.0)))

    def test_a_training_loss_only_target_stops_once_the_loss_is_reached(self):
        tracker = _tracker(_stop_args(stop_on_convergence=True, convergence_train_loss=2.0))
        self.assertFalse(tracker.observe_sample(10, 1.0, [{"loss": 3.0}, {"loss": 2.5}]))
        self.assertTrue(tracker.observe_sample(20, 2.0, [{"loss": 3.0}, {"loss": 1.5}]))
        self.assertEqual(tracker.point(), {"step": 20, "time_seconds": 2.0})

    def test_top5_and_eval_loss_still_have_to_hold(self):
        args = _stop_args(
            stop_on_convergence=True, convergence_train_loss=2.0, target_top5=94.0, convergence_eval_loss=1.2
        )
        tracker = _tracker(args)
        tracker.observe_sample(10, 1.0, [{"loss": 1.0}])
        self.assertFalse(tracker.observe_evaluation(20, 2.0, _evaluation(top5=93.0)))
        self.assertFalse(tracker.observe_evaluation(30, 3.0, _evaluation(eval_loss=1.5)))
        self.assertTrue(tracker.observe_evaluation(40, 4.0, _evaluation(top5=95.0, eval_loss=1.0)))

    def test_without_a_training_loss_target_the_evaluation_alone_decides(self):
        tracker = _tracker(_stop_args(stop_on_convergence=True, convergence_top1=75.0))
        self.assertFalse(tracker.observe_evaluation(10, 1.0, _evaluation(top1=70.0)))
        self.assertTrue(tracker.observe_evaluation(20, 2.0, _evaluation(top1=80.0)))
        self.assertEqual(tracker.point()["step"], 20)

    def test_a_peer_that_never_reaches_the_loss_leaves_no_artifact_point(self):
        """Rank zero alone sees the target met, the peer never does: nothing is agreed or reported."""
        tracker = _tracker(_stop_args(stop_on_convergence=True, convergence_train_loss=2.0), peers=(0.0,))
        for step, series in ((1, [1.5]), (2, [1.5, 2.5]), (3, [1.5, 2.5, 2.5])):
            self.assertFalse(tracker.observe_sample(step, float(step), [{"loss": v} for v in series]))
        self.assertIsNone(tracker.point())

    def test_ranks_with_different_local_losses_reach_one_decision(self):
        args = _stop_args(stop_on_convergence=True, convergence_train_loss=2.0)
        local = {0: 1.9, 1: 2.4}
        decisions = {
            rank: _tracker(args, peers=(float(local[other] <= 2.0) for other in local if other != rank)).observe_sample(
                10, 1.0, [{"loss": local[rank]}]
            )
            for rank in local
        }
        self.assertEqual(set(decisions.values()), {False})

    def test_no_stop_request_records_the_point_without_stopping(self):
        tracker = _tracker(_stop_args(stop_on_convergence=False, convergence_train_loss=2.0))
        self.assertFalse(tracker.observe_sample(10, 1.0, [{"loss": 1.5}]))
        self.assertEqual(tracker.point()["step"], 10)

    def test_an_agreed_evaluation_point_is_not_voted_again_without_a_stop_request(self):
        votes = []
        tracker = _tracker(_stop_args(stop_on_convergence=False, convergence_top1=75.0), votes=votes)
        tracker.observe_evaluation(10, 1.0, _evaluation(top1=80.0))
        tracker.observe_evaluation(20, 2.0, _evaluation(top1=80.0))
        self.assertEqual(votes, [1.0])
        self.assertEqual(tracker.point()["step"], 10)

    def test_a_run_with_no_convergence_target_never_communicates(self):
        votes = []
        tracker = _tracker(_stop_args(stop_on_convergence=True), votes=votes)
        self.assertFalse(tracker.observe_sample(10, 1.0, [{"loss": 0.1}]))
        self.assertFalse(tracker.observe_evaluation(20, 2.0, _evaluation()))
        self.assertEqual(votes, [])
        self.assertIsNone(tracker.point())


class TestStopRequestIsCheckedBeforeTheRun(unittest.TestCase):
    def test_an_unreachable_stop_target_is_refused_before_the_run(self):
        cases = (
            dict(convergence_top1=1.0, eval_enabled=False),
            dict(convergence_eval_loss=1.0, eval_enabled=False),
            dict(target_top5=1.0, eval_enabled=False),
            # Synthetic data builds no validation split, so no evaluation target can be met.
            dict(convergence_top1=75.0, data_mode="synthetic"),
        )
        for case in cases:
            with self.subTest(case=case):
                args = _stop_args(stop_on_convergence=True, **case)
                with self.assertRaisesRegex(ValueError, "needs --eval-enabled"):
                    benchmark._require_reachable_stop_target(args)

    def test_reachable_stop_targets_are_accepted(self):
        benchmark._require_reachable_stop_target(
            _stop_args(stop_on_convergence=True, eval_enabled=False, convergence_train_loss=2.0)
        )
        benchmark._require_reachable_stop_target(
            _stop_args(stop_on_convergence=True, data_mode="synthetic", convergence_train_loss=2.0)
        )
        benchmark._require_reachable_stop_target(
            _stop_args(stop_on_convergence=True, eval_enabled=True, convergence_top1=75.0)
        )


class _ManualTimer:
    """A deadline that fires only when the test says so; nothing waits on a clock."""

    def __init__(self, interval, function, args=()):
        self.interval, self.function, self.args = interval, function, args
        self.daemon = False
        self.started = self.cancelled = False

    def start(self):
        self.started = True

    def cancel(self):
        self.cancelled = True

    def fire(self):
        if not self.cancelled:
            self.function(*self.args)


class TestStartDistributed(unittest.TestCase):
    """A failed NCCL start must leave at once and say so; a good one says so too."""

    def _start(self, init_error=None, fire_deadline=False):
        timers, printed, exits = [], [], []

        def make_timer(interval, function, args=()):
            timers.append(_ManualTimer(interval, function, args))
            return timers[-1]

        def fake_exit(code):
            exits.append(code)
            raise SystemExit(code)

        def fake_init(**_kwargs):
            if init_error:
                raise init_error
            if fire_deadline:
                timers[0].fire()

        with (
            mock.patch.object(benchmark.dist, "init_process_group", side_effect=fake_init),
            mock.patch.object(benchmark.dist, "all_reduce"),
            mock.patch.object(benchmark.os, "_exit", side_effect=fake_exit),
            mock.patch("builtins.print", side_effect=lambda text, **_: printed.append(text)),
        ):
            try:
                benchmark._start_distributed("cpu", 0, 120, 1, timer=make_timer)
            except SystemExit:
                pass
        return printed, exits, timers

    def test_successful_start_prints_the_marker_and_disarms_the_deadline(self):
        printed, exits, timers = self._start()
        self.assertEqual(printed, [benchmark.STARTUP_OK])
        self.assertEqual(exits, [])
        self.assertTrue(timers[0].started)
        self.assertTrue(timers[0].cancelled)
        self.assertEqual(timers[0].interval, 1)

    def test_init_error_exits_with_the_failure_marker(self):
        printed, exits, _ = self._start(init_error=RuntimeError("ncclRemoteError\nmore"))
        self.assertEqual(exits, [1])
        self.assertEqual(len(printed), 1)
        self.assertTrue(printed[0].startswith(benchmark.STARTUP_FAILED))
        self.assertIn("RuntimeError: ncclRemoteError", printed[0])
        self.assertNotIn("more", printed[0])

    def test_no_progress_exits_when_the_deadline_fires(self):
        printed, exits, timers = self._start(fire_deadline=True)
        self.assertEqual(exits, [1])
        self.assertTrue(any("no progress in 1s" in text for text in printed))
        self.assertFalse(timers[0].cancelled)


class TestDurationCap(unittest.TestCase):
    ARGS = SimpleNamespace(max_duration_seconds=60)

    @staticmethod
    def _decide(local_now, peers_expired, args=ARGS):
        """One rank's decision when ``peers_expired`` is what the other ranks report."""
        seen = []

        def reduce_max(value, device):
            seen.append(value)
            return max([value, *peers_expired])

        with mock.patch.object(benchmark, "_reduce_max", side_effect=reduce_max):
            stopped = benchmark._duration_cap_reached(args, 0.0, "cuda:0", clock=lambda: local_now)
        return stopped, seen

    def test_no_cap_never_stops_and_never_communicates(self):
        stopped, seen = self._decide(10_000.0, [], args=SimpleNamespace(max_duration_seconds=None))
        self.assertEqual((stopped, seen), (False, []))

    def test_every_rank_waits_for_the_cap_on_every_clock(self):
        self.assertEqual(self._decide(59.9, [0.0, 0.0]), (False, [0.0]))

    def test_a_rank_whose_clock_is_behind_stops_with_the_first_rank_to_expire(self):
        stopped, seen = self._decide(59.9, [1.0])
        self.assertTrue(stopped)
        self.assertEqual(seen, [0.0])

    def test_the_rank_that_expired_first_reports_it_to_its_peers(self):
        stopped, seen = self._decide(60.0, [0.0, 0.0])
        self.assertTrue(stopped)
        self.assertEqual(seen, [1.0])

    def test_a_window_with_no_completed_step_is_reported_not_indexed(self):
        with self.assertRaisesRegex(RuntimeError, "no measured step completed"):
            benchmark._require_measured_steps([], 50, self.ARGS)
        benchmark._require_measured_steps([2.3], 50, self.ARGS)


class _Store:
    def __init__(self):
        self.values = {}

    def set(self, key, value):
        self.values[key] = value

    def add(self, key, amount):
        self.values[key] = self.values.get(key, 0) + amount
        return self.values[key]

    def get(self, key):
        return self.values[key].encode()


class TestCoordinatedExit(unittest.TestCase):
    """No rank may leave while a peer is still working on the GPU."""

    def _finish(self, store, rank, world_size, artifact_error="", on_wait=None, clock=None):
        exited = []
        patches = [
            mock.patch.object(benchmark.dist.distributed_c10d, "_get_default_store", return_value=store),
            mock.patch.object(benchmark.torch.cuda, "synchronize"),
            mock.patch.object(benchmark, "_exit_cleanly", side_effect=lambda: exited.append(rank)),
            mock.patch.object(benchmark.time, "sleep", side_effect=lambda _seconds: on_wait()),
            mock.patch.object(benchmark.time, "monotonic", side_effect=clock or (lambda: 0.0)),
        ]
        with contextlib.ExitStack() as stack:
            for patch in patches:
                stack.enter_context(patch)
            benchmark._finish(rank, world_size, artifact_error, timeout_s=5)
        return exited

    def test_a_rank_stays_until_the_last_peer_has_checked_in(self):
        store, arrivals = _Store(), []

        def next_peer_arrives():
            arrivals.append(store.add("cvs_ranks_done", 1))

        exited = self._finish(store, 0, 4, on_wait=next_peer_arrives)
        self.assertEqual(arrivals, [2, 3, 4])
        self.assertEqual(exited, [0])
        self.assertEqual(store.values["cvs_ranks_done"], 4)

    def test_a_rank_that_arrives_last_leaves_without_waiting(self):
        store = _Store()
        store.set("cvs_artifact_error", "")
        store.add("cvs_ranks_done", 3)

        def never_waits():
            raise AssertionError("the last rank must not wait")

        self.assertEqual(self._finish(store, 3, 4, on_wait=never_waits), [3])

    def test_a_peer_that_never_checks_in_fails_the_rank_at_the_deadline(self):
        store = _Store()
        with self.assertRaisesRegex(RuntimeError, "did not all finish within 5s"):
            self._finish(store, 0, 2, on_wait=lambda: None, clock=iter([0.0, 6.0]).__next__)

    def test_a_rank_zero_artifact_error_fails_every_rank(self):
        store = _Store()
        for rank in (1, 2):
            store.add("cvs_ranks_done", 1)
        with self.assertRaisesRegex(RuntimeError, "disk full"):
            self._finish(store, 0, 3, artifact_error="OSError: disk full", on_wait=lambda: None)
        for rank in (1, 2):
            with self.assertRaisesRegex(RuntimeError, "disk full"):
                self._finish(store, rank, 3, on_wait=lambda: None)


if __name__ == "__main__":
    unittest.main()
