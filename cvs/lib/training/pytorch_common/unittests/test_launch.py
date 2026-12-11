import unittest
from types import SimpleNamespace
from unittest.mock import patch

from cvs.lib.training.pytorch_common.host import require_success
from cvs.lib.training.pytorch_common.launch import StartupRetryLaunch


class StubJob(StartupRetryLaunch):
    PRODUCT = "Stub Product"
    WARMUP_MARKER = "STUB_WARMUP"
    RUN_MARKER = "STUB_OK "

    def __init__(self, outputs, verify_dmesg=True, retries=1):
        self.orch = SimpleNamespace(hosts=["node0"], commands=[], all=None)
        self.variant = SimpleNamespace(
            training=SimpleNamespace(
                enabled=True,
                startup_retries=retries,
                timeout_s=60,
                distributed=False,
                verify_dmesg=verify_dmesg,
            )
        )
        self.sweep = SimpleNamespace(label="w1")
        self.sweep_name = "w1"
        self.run_id = "run1"
        self.output_dir = "/out"
        self.num_nodes = 1
        self.startup_retries_used = 0
        self.dmesg_findings = {}
        self._dmesg_window = None
        self.outputs = list(outputs)
        self.stopped = 0

    def build_command(self, node_rank=0):
        return "launch"

    def log_path(self, node_rank=0):
        return f"/out/training.node{node_rank}.log"

    def stop_training_processes(self):
        self.stopped += 1

    def _require_success(self, result, action):
        require_success(result, self.orch.hosts, action)

    def _launch(self):
        return {"node0": {"exit_code": 0, "output": self.outputs.pop(0)}}


def _archived(command, **kwargs):
    return {"node0": {"exit_code": 0, "output": ""}}


class TestStartupRetryLaunch(unittest.TestCase):
    def _run(self, job):
        job.orch.exec = _archived
        with (
            patch("cvs.lib.training.pytorch_common.launch.start_gpu_poller") as start,
            patch("cvs.lib.training.pytorch_common.launch.stop_and_collect_gpu_poller"),
            patch.object(job, "_set_monitor_metrics"),
        ):
            job.run_benchmark()
        return start

    def test_a_job_that_skips_the_kernel_log_scan_opens_no_window_and_still_retries(self):
        job = StubJob(["segfault", "STUB_WARMUP"], verify_dmesg=False)
        with patch.object(job, "_open_dmesg_window") as open_window:
            start = self._run(job)
        open_window.assert_not_called()
        self.assertEqual(job.stopped, 1)
        self.assertEqual(job.startup_retries_used, 1)
        self.assertEqual(start.call_count, 2)
        self.assertEqual(job.dmesg_findings, {})
        job.scan_dmesg_for_errors()

    def test_each_attempt_has_its_own_poller_id(self):
        job = StubJob(["segfault", "STUB_OK {}"])
        with patch.object(job, "_open_dmesg_window"):
            start = self._run(job)
        ids = [call.args[1] for call in start.call_args_list]
        self.assertEqual(ids, ["w1_run1_a1_", "w1_run1_a2_"])

    def test_a_failed_start_is_scanned_before_the_relaunch(self):
        job = StubJob(["segfault", "STUB_OK {}"])
        window = SimpleNamespace(close_and_scan=lambda: {"node0": ["amdgpu error"]})

        def open_window(attempt):
            job._dmesg_window = window

        with patch.object(job, "_open_dmesg_window", side_effect=open_window):
            self._run(job)
        self.assertEqual(job.dmesg_findings, {1: {"node0": ["amdgpu error"]}})

    def test_a_log_that_could_not_be_archived_fails_the_relaunch(self):
        job = StubJob(["segfault", "STUB_OK {}"], verify_dmesg=False)
        job.orch.exec = lambda command, **kwargs: {"node0": {"exit_code": 1, "output": "mv failed"}}
        with (
            patch("cvs.lib.training.pytorch_common.launch.start_gpu_poller"),
            patch("cvs.lib.training.pytorch_common.launch.stop_and_collect_gpu_poller"),
            patch.object(job, "_set_monitor_metrics"),
            self.assertRaisesRegex(RuntimeError, "archive the log of failed start 1"),
        ):
            job.run_benchmark()

    def test_messages_name_the_product(self):
        job = StubJob([])
        job.variant.training.enabled = False
        with self.assertRaisesRegex(RuntimeError, "this Stub Product profile is disabled"):
            job.run_benchmark()
        error = StubJob([])._launch_failure({"node0": {"exit_code": 1, "output": "boom"}})
        self.assertIn("run Stub Product sweep w1 failed", str(error))
        self.assertIsNone(StubJob([])._launch_failure({"node0": {"exit_code": 0, "output": ""}}))

    def test_a_start_is_relaunchable_only_before_the_warmup_marker(self):
        failed = {"n0": "segfault", "n1": ""}
        self.assertTrue(StubJob._failed_before_measuring(failed))
        self.assertFalse(StubJob._failed_before_measuring({"n0": "ok STUB_WARMUP", "n1": ""}))
        self.assertFalse(StubJob._failed_before_measuring({"n0": "STUB_OK {}"}))
        self.assertFalse(StubJob._failed_before_measuring({}))


if __name__ == "__main__":
    unittest.main()
