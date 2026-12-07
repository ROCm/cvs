"""Run identity and cleanup of the PyTorch Vision suite lifecycle."""

import unittest
from types import SimpleNamespace
from unittest import mock

from cvs.lib.training.pytorch_vision.unittests.test_sweep_repeats import _common


class TestRunScopedContainer(unittest.TestCase):
    CONTAINER = {"lifetime": "per_run", "name": "cvs_pytorch_vision_w1_smoke", "image": "img"}

    def test_two_runs_get_distinct_names_and_one_run_keeps_its_name(self):
        first = _common.run_scoped_container(self.CONTAINER, "aaaa1111")
        second = _common.run_scoped_container(self.CONTAINER, "bbbb2222")
        self.assertNotEqual(first["name"], second["name"])
        self.assertEqual(first["name"], "cvs_pytorch_vision_w1_smoke-aaaa1111")
        self.assertEqual(first["name"], _common.run_scoped_container(self.CONTAINER, "aaaa1111")["name"])

    def test_the_configured_spec_is_not_modified(self):
        _common.run_scoped_container(self.CONTAINER, "aaaa1111")
        self.assertEqual(self.CONTAINER["name"], "cvs_pytorch_vision_w1_smoke")

    def test_a_missing_name_still_gets_a_run_scoped_one(self):
        scoped = _common.run_scoped_container({"image": "img"}, "aaaa1111")
        self.assertEqual(scoped["name"], "cvs_pytorch_vision-aaaa1111")

    def test_a_persistent_container_keeps_the_name_later_runs_look_for(self):
        container = {"lifetime": "persistent", "name": "shared", "image": "img"}
        self.assertIs(_common.run_scoped_container(container, "aaaa1111"), container)


class TestSweepCleanup(unittest.TestCase):
    @staticmethod
    def _job():
        return mock.Mock(training_start_time=None)

    def test_the_staged_script_is_removed_even_when_the_run_fails(self):
        job = self._job()
        job.run_benchmark.side_effect = RuntimeError("rank died")
        with (
            mock.patch.object(_common, "PyTorchVisionJob", return_value=job),
            self.assertRaisesRegex(RuntimeError, "rank died"),
        ):
            _common._run_sweep_once(None, SimpleNamespace(), "w1")
        job.stop_training_processes.assert_called_once()
        job.remove_staged_files.assert_called_once()

    def test_a_failed_removal_does_not_hide_the_run_error(self):
        job = self._job()
        job.run_benchmark.side_effect = RuntimeError("rank died")
        job.remove_staged_files.side_effect = RuntimeError("container is gone")
        with (
            mock.patch.object(_common, "PyTorchVisionJob", return_value=job),
            self.assertRaisesRegex(RuntimeError, "rank died"),
        ):
            _common._run_sweep_once(None, SimpleNamespace(), "w1")


if __name__ == "__main__":
    unittest.main()
