"""Run identity and cleanup of the PyTorch Vision suite lifecycle."""

import unittest
from pathlib import Path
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


class _Orch:
    def __init__(self):
        self.all = object()
        self.hosts = ["node0", "node1"]
        self.container_config = {"image": "img", "lifetime": "per_run"}
        self.teardowns = 0
        self.runtime = SimpleNamespace(
            is_running=lambda _name: {host: {"running": False, "exit_code": 0} for host in self.hosts}
        )

    @staticmethod
    def get_container_name(_config, _image):
        return "vision-aaaa1111"

    def teardown_containers(self):
        self.teardowns += 1
        return True


def _lifecycle():
    return SimpleNamespace(container_removed=False, dataset_removed=False, image_ids={}, record=lambda *a, **k: None)


def _variant(remove_after_run=True):
    staging = SimpleNamespace(enabled=True, remove_after_run=remove_after_run)
    return SimpleNamespace(training=SimpleNamespace(dataset_staging=staging))


class TestCleanupIsRetryable(unittest.TestCase):
    REQUEST = SimpleNamespace(node=SimpleNamespace(nodeid="teardown"))

    def _removal(self, outcomes):
        return mock.patch.object(_common.staging_lib, "remove_staged_dataset", side_effect=outcomes)

    def test_a_failed_dataset_removal_leaves_the_copy_to_the_finalizer(self):
        orch, lifecycle, variant = _Orch(), _lifecycle(), _variant()
        with self._removal([RuntimeError("node1: busy"), {"node0": "removed", "node1": "removed"}]) as removal:
            with self.assertRaisesRegex(RuntimeError, "node1: busy"):
                _common.teardown(orch, variant, lifecycle, self.REQUEST)
            self.assertTrue(lifecycle.container_removed)
            self.assertFalse(lifecycle.dataset_removed)
            _common.release_leaked_resources(orch, variant, lifecycle)
        self.assertEqual(removal.call_count, 2)
        self.assertTrue(lifecycle.dataset_removed)
        self.assertEqual(orch.teardowns, 1)

    def test_a_finalizer_that_also_fails_keeps_the_copy_retryable(self):
        orch, lifecycle, variant = _Orch(), _lifecycle(), _variant()
        with self._removal([RuntimeError("busy"), RuntimeError("still busy"), {"node0": "removed"}]) as removal:
            with self.assertRaises(RuntimeError):
                _common.teardown(orch, variant, lifecycle, self.REQUEST)
            _common.release_leaked_resources(orch, variant, lifecycle)
            self.assertFalse(lifecycle.dataset_removed)
            _common.release_leaked_resources(orch, variant, lifecycle)
        self.assertEqual(removal.call_count, 3)
        self.assertTrue(lifecycle.dataset_removed)

    def test_a_completed_teardown_is_not_repeated_by_the_finalizer(self):
        orch, lifecycle, variant = _Orch(), _lifecycle(), _variant()
        with self._removal([{"node0": "removed"}]) as removal:
            _common.teardown(orch, variant, lifecycle, self.REQUEST)
            _common.release_leaked_resources(orch, variant, lifecycle)
        self.assertEqual(removal.call_count, 1)
        self.assertEqual(orch.teardowns, 1)

    def test_a_kept_copy_is_never_removed(self):
        orch, lifecycle, variant = _Orch(), _lifecycle(), _variant(remove_after_run=False)
        with self._removal([]) as removal:
            _common.teardown(orch, variant, lifecycle, self.REQUEST)
        removal.assert_not_called()
        self.assertTrue(lifecycle.dataset_removed)

    def test_a_run_that_never_tore_down_releases_the_container_and_the_copy(self):
        orch, lifecycle, variant = _Orch(), _lifecycle(), _variant()
        with self._removal([{"node0": "removed"}]):
            _common.release_leaked_resources(orch, variant, lifecycle)
        self.assertEqual(orch.teardowns, 1)
        self.assertTrue(lifecycle.container_removed and lifecycle.dataset_removed)


class TestLeakGuardKeepsTheDatasetWhileAContainerMayUseIt(unittest.TestCase):
    def _guard(self, orch, calls=1):
        lifecycle, variant = _lifecycle(), _variant()
        with mock.patch.object(
            _common.staging_lib, "remove_staged_dataset", return_value={"node0": "removed"}
        ) as removal:
            for _ in range(calls):
                _common.release_leaked_resources(orch, variant, lifecycle)
        return lifecycle, removal

    def test_a_false_teardown_leaves_the_container_and_the_dataset_alone(self):
        orch = _Orch()
        orch.teardown_containers = lambda: False
        lifecycle, removal = self._guard(orch)
        self.assertFalse(lifecycle.container_removed)
        self.assertFalse(lifecycle.dataset_removed)
        removal.assert_not_called()

    def test_a_raising_teardown_leaves_the_dataset_alone(self):
        orch = _Orch()

        def fail():
            raise RuntimeError("docker unreachable")

        orch.teardown_containers = fail
        lifecycle, removal = self._guard(orch)
        self.assertFalse(lifecycle.container_removed)
        removal.assert_not_called()

    def test_a_container_still_running_on_one_host_keeps_the_dataset(self):
        orch = _Orch()
        orch.runtime = SimpleNamespace(
            is_running=lambda _name: {
                "node0": {"running": False, "exit_code": 0},
                "node1": {"running": True, "exit_code": 0},
            }
        )
        lifecycle, removal = self._guard(orch)
        self.assertFalse(lifecycle.container_removed)
        removal.assert_not_called()

    def test_an_unreachable_host_is_not_treated_as_a_removed_container(self):
        orch = _Orch()
        orch.runtime = SimpleNamespace(is_running=lambda _name: {"node1": {"running": False, "exit_code": 255}})
        lifecycle, removal = self._guard(orch)
        self.assertFalse(lifecycle.container_removed)
        removal.assert_not_called()

    def test_a_host_that_never_answered_the_absence_probe_keeps_the_dataset(self):
        # node1 is silent: the container may still be running there, so nothing is verified gone.
        orch = _Orch()
        orch.runtime = SimpleNamespace(is_running=lambda _name: {"node0": {"running": False, "exit_code": 0}})
        lifecycle, removal = self._guard(orch)
        self.assertFalse(lifecycle.container_removed)
        self.assertFalse(lifecycle.dataset_removed)
        removal.assert_not_called()

    def test_a_forgotten_container_id_cannot_turn_a_later_call_into_success(self):
        # The real orchestrator clears its container id on a failed removal, so a second
        # teardown call reports success without touching the leftover container. The
        # guard re-verifies by name, and keeps the dataset until the container is gone.
        orch = _Orch()
        state = {"running": True}
        orch.runtime = SimpleNamespace(
            is_running=lambda _name: {host: {"running": state["running"], "exit_code": 0} for host in orch.hosts}
        )
        lifecycle, variant = _lifecycle(), _variant()
        with mock.patch.object(
            _common.staging_lib, "remove_staged_dataset", return_value={"node0": "removed"}
        ) as removal:
            _common.release_leaked_resources(orch, variant, lifecycle)
            _common.release_leaked_resources(orch, variant, lifecycle)
            removal.assert_not_called()
            state["running"] = False
            _common.release_leaked_resources(orch, variant, lifecycle)
        self.assertEqual(removal.call_count, 1)
        self.assertTrue(lifecycle.container_removed and lifecycle.dataset_removed)


def _item(directory, name):
    return SimpleNamespace(path=Path(directory) / "suite.py", name=name, originalname=name.split("[")[0])


class TestSuiteOrdering(unittest.TestCase):
    def test_other_modules_keep_their_positions_and_order(self):
        vision, other = "/repo/cvs/tests/training/pytorch_vision", "/repo/cvs/tests/network/peer"
        items = [
            _item(vision, "test_teardown"),
            _item(other, "test_setup"),
            _item(vision, "test_training[a]"),
            _item(other, "test_launch_container"),
            _item(vision, "test_launch_container"),
            _item(other, "test_teardown"),
        ]
        untouched = [(index, item) for index, item in enumerate(items) if item.path.parent != Path(vision)]
        _common.order_suite_items(items, vision)
        self.assertEqual(
            [item.name for item in items if item.path.parent == Path(vision)],
            ["test_launch_container", "test_training[a]", "test_teardown"],
        )
        for index, item in untouched:
            self.assertIs(items[index], item)
        self.assertEqual(
            [item.name for item in items if item.path.parent != Path(vision)],
            [
                "test_setup",
                "test_launch_container",
                "test_teardown",
            ],
        )

    def test_unknown_tests_sort_after_the_lifecycle(self):
        vision = "/repo/cvs/tests/training/pytorch_vision"
        items = [_item(vision, "test_extra"), _item(vision, "test_teardown"), _item(vision, "test_stage_dataset")]
        _common.order_suite_items(items, vision)
        self.assertEqual([item.name for item in items], ["test_stage_dataset", "test_teardown", "test_extra"])


if __name__ == "__main__":
    unittest.main()
