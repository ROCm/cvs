"""Tests for the runtime helpers shared by the PyTorch vision and LLM benchmarks.

training_runtime.py is loaded against stand-in torch modules, as the vision contract
tests do, so these run in the default suite whether or not PyTorch is installed.
"""

import importlib.util
import io
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

_MODULE = Path(__file__).resolve().parents[1] / "training_runtime.py"


def _load():
    fake_torch = mock.MagicMock(name="torch")
    fakes = {"torch": fake_torch, "torch.distributed": fake_torch.distributed}
    spec = importlib.util.spec_from_file_location("_training_runtime_under_test", _MODULE)
    module = importlib.util.module_from_spec(spec)
    with mock.patch.dict(sys.modules, fakes):
        spec.loader.exec_module(module)
    return module


runtime = _load()
TRAINING = runtime.Suite("PYTORCH_TRAINING")


class FakeStore:
    """The counter and key-value parts of a torch rendezvous store."""

    def __init__(self, values=None):
        self.values = dict(values or {})
        self.counts = {}

    def add(self, key, amount):
        self.counts[key] = self.counts.get(key, 0) + amount
        return self.counts[key]

    def set(self, key, value):
        self.values[key] = value.encode() if isinstance(value, str) else value

    def get(self, key):
        return self.values[key]


class FakeTimer:
    instances = []

    def __init__(self, interval, fn, args=()):
        self.interval, self.fn, self.args = interval, fn, args
        self.daemon = False
        self.started = self.cancelled = False
        FakeTimer.instances.append(self)

    def start(self):
        self.started = True

    def cancel(self):
        self.cancelled = True


class TestSuite(unittest.TestCase):
    def test_each_suite_names_its_own_markers_and_rendezvous_keys(self):
        vision = runtime.Suite("PYTORCH_VISION")
        self.assertEqual(vision.startup_ok, "PYTORCH_VISION_STARTUP_OK")
        self.assertEqual(vision.startup_failed, "PYTORCH_VISION_STARTUP_FAILED")
        self.assertEqual(vision.ready_key, "pytorch_vision_ready")
        self.assertEqual(TRAINING.ready_key, "pytorch_training_ready")
        self.assertEqual(TRAINING.label, "pytorch_training")


class TestWaitForAllRanks(unittest.TestCase):
    def test_a_rank_returns_once_every_rank_has_checked_in_under_the_suite_key(self):
        store = FakeStore()
        store.add("pytorch_training_ready/phase/0", 1)
        with (
            mock.patch.object(runtime.dist.distributed_c10d, "_get_default_store", return_value=store),
            mock.patch.object(runtime.dist, "get_world_size", return_value=2),
            mock.patch.object(runtime.time, "sleep"),
        ):
            runtime.wait_for_all_ranks(TRAINING, "phase/0", 5)
        self.assertEqual(store.counts["pytorch_training_ready/phase/0"], 2)

    def test_a_missing_rank_times_out_and_names_the_phase(self):
        store = FakeStore()
        with (
            mock.patch.object(runtime.dist.distributed_c10d, "_get_default_store", return_value=store),
            mock.patch.object(runtime.dist, "get_world_size", return_value=2),
            mock.patch.object(runtime.time, "sleep"),
            mock.patch.object(runtime.time, "monotonic", side_effect=[0.0, 100.0]),
        ):
            with self.assertRaisesRegex(RuntimeError, "not every rank finished phase/1 within 5s"):
                runtime.wait_for_all_ranks(TRAINING, "phase/1", 5)


class TestFinish(unittest.TestCase):
    def _finish(self, store, rank, world_size, artifact_error="", timeout_s=5, exit_cleanly=None):
        exit_cleanly = exit_cleanly or mock.Mock()
        with (
            mock.patch.object(runtime.dist.distributed_c10d, "_get_default_store", return_value=store),
            mock.patch.object(runtime.dist, "get_world_size", return_value=world_size),
            mock.patch.object(runtime.time, "sleep"),
        ):
            runtime.finish(rank, world_size, artifact_error, timeout_s, exit_cleanly=exit_cleanly)
        return exit_cleanly

    def test_rank_zero_publishes_the_artifact_result_and_then_leaves(self):
        exit_cleanly = self._finish(FakeStore(), 0, 1)
        exit_cleanly.assert_called_once_with()

    def test_a_rank_that_is_not_zero_reads_the_artifact_result_before_leaving(self):
        store = FakeStore({"cvs_artifact_error": b""})
        store.add("cvs_ranks_done", 1)
        exit_cleanly = self._finish(store, 1, 2)
        exit_cleanly.assert_called_once_with()

    def test_an_artifact_error_on_rank_zero_stops_every_rank_without_leaving_cleanly(self):
        exit_cleanly = mock.Mock()
        with self.assertRaisesRegex(RuntimeError, "result artifact failed on rank 0: disk full"):
            self._finish(FakeStore(), 0, 1, artifact_error="disk full", exit_cleanly=exit_cleanly)
        exit_cleanly.assert_not_called()

    def test_a_rank_that_never_checks_in_times_out(self):
        store = FakeStore()
        with (
            mock.patch.object(runtime.time, "monotonic", side_effect=[0.0, 100.0]),
        ):
            with self.assertRaisesRegex(RuntimeError, "ranks did not all finish within 5s of rank 0"):
                self._finish(store, 0, 2, timeout_s=5)


class TestStartDistributed(unittest.TestCase):
    def setUp(self):
        FakeTimer.instances.clear()

    def test_local_rank_zero_announces_the_suite_startup_marker(self):
        out = io.StringIO()
        with redirect_stdout(out), mock.patch.object(runtime.dist, "init_process_group"):
            runtime.start_distributed(TRAINING, "cuda:0", 0, 120, 30, timer=FakeTimer)
        self.assertEqual(out.getvalue(), "PYTORCH_TRAINING_STARTUP_OK\n")
        timer = FakeTimer.instances[-1]
        self.assertTrue(timer.started and timer.cancelled and timer.daemon)

    def test_other_local_ranks_start_quietly(self):
        out = io.StringIO()
        with redirect_stdout(out), mock.patch.object(runtime.dist, "init_process_group"):
            runtime.start_distributed(TRAINING, "cuda:1", 1, 120, 30, timer=FakeTimer)
        self.assertEqual(out.getvalue(), "")

    def test_a_failed_start_prints_the_failure_marker_and_exits_without_destructors(self):
        out = io.StringIO()
        boom = RuntimeError("NCCL init failed\nsecond line")
        with (
            redirect_stdout(out),
            mock.patch.object(runtime.dist, "init_process_group", side_effect=boom),
            mock.patch.object(runtime.os, "_exit", side_effect=SystemExit) as exit_now,
        ):
            with self.assertRaises(SystemExit):
                runtime.start_distributed(TRAINING, "cuda:0", 0, 120, 30, timer=FakeTimer)
        exit_now.assert_called_once_with(1)
        self.assertEqual(
            out.getvalue(), "PYTORCH_TRAINING_STARTUP_FAILED local_rank=0 RuntimeError: NCCL init failed\n"
        )

    def test_the_deadline_takes_the_same_failure_path(self):
        out = io.StringIO()
        with (
            redirect_stdout(out),
            mock.patch.object(runtime.dist, "init_process_group"),
            mock.patch.object(runtime.os, "_exit", side_effect=SystemExit) as exit_now,
        ):
            runtime.start_distributed(TRAINING, "cuda:0", 0, 120, 30, timer=FakeTimer)
            deadline = FakeTimer.instances[-1]
            with self.assertRaises(SystemExit):
                deadline.fn(*deadline.args)
        exit_now.assert_called_once_with(1)
        self.assertIn("PYTORCH_TRAINING_STARTUP_FAILED local_rank=0 no progress in 30s", out.getvalue())


class TestExitCleanly(unittest.TestCase):
    def test_it_names_the_suite_on_stderr_and_leaves_with_status_zero(self):
        err = io.StringIO()
        with redirect_stderr(err), mock.patch.object(runtime.os, "_exit") as exit_now:
            runtime.exit_cleanly(TRAINING)
        exit_now.assert_called_once_with(0)
        self.assertEqual(
            err.getvalue(),
            "pytorch_training: exiting without interpreter cleanup (result already written)\n",
        )


class TestCodeCarbon(unittest.TestCase):
    def test_the_worker_result_is_read_as_one_json_line(self):
        proc = SimpleNamespace(stdout=io.StringIO('{"gpu_count": 8}\n'), kill=mock.Mock(), wait=mock.Mock())
        with mock.patch.object(runtime.select, "select", return_value=([proc.stdout], [], [])):
            self.assertEqual(runtime.read_worker_line(proc, 5), {"gpu_count": 8})

    def test_a_worker_that_gives_no_line_is_killed_and_named(self):
        proc = SimpleNamespace(stdout=io.StringIO(""), kill=mock.Mock(), wait=mock.Mock(return_value=3))
        with mock.patch.object(runtime.select, "select", return_value=([proc.stdout], [], [])):
            with self.assertRaisesRegex(RuntimeError, "CodeCarbon worker gave no result \\(exit code 3\\)"):
                runtime.read_worker_line(proc, 5)
        proc.kill.assert_called_once_with()

    def _args(self, required):
        return SimpleNamespace(
            codecarbon_enabled=True,
            codecarbon_required=required,
            codecarbon_measure_power_secs=15,
            codecarbon_country_iso_code=None,
        )

    def test_a_wrong_codecarbon_version_leaves_tracking_inactive_with_the_reason(self):
        with (
            mock.patch.object(runtime.importlib.metadata, "version", return_value="3.1.0"),
            mock.patch.object(runtime.dist, "broadcast_object_list"),
        ):
            tracker, payload = runtime.start_codecarbon(self._args(required=False), 0, 8)
        self.assertIsNone(tracker)
        self.assertFalse(payload["active"])
        self.assertIn("CodeCarbon 3.2.4 required, found 3.1.0", payload["reason"])

    def test_required_tracking_that_is_inactive_fails_the_run(self):
        with (
            mock.patch.object(runtime.importlib.metadata, "version", return_value="3.1.0"),
            mock.patch.object(runtime.dist, "broadcast_object_list"),
        ):
            with self.assertRaisesRegex(RuntimeError, "required CodeCarbon tracking unavailable"):
                runtime.start_codecarbon(self._args(required=True), 0, 8)


if __name__ == "__main__":
    unittest.main()
