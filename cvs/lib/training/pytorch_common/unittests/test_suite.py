"""Shared lifecycle and report stages of the PyTorch training suites."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

from cvs.lib.training.pytorch_common import suite

ORDER = {"test_stage_dataset": -1, "test_launch_container": 0, "test_training": 4, "test_teardown": 10}
METRICS = (("rate", "items/s"), ("step_time_p95_ms", "ms"), ("eval_loss", "-"))


def _item(directory, name):
    return SimpleNamespace(path=Path(directory) / "suite.py", name=name, originalname=name.split("[")[0])


def _request():
    return SimpleNamespace(node=SimpleNamespace(nodeid="suite::test_metric[a]", stash=pytest.Stash()))


class _Orch:
    def __init__(self, status=None, hosts=("node0", "node1")):
        self.hosts = list(hosts)
        self.container_config = {"image": "img:1"}
        self.runtime = SimpleNamespace(
            is_running=lambda _name: status or {host: {"running": False, "exit_code": 0} for host in self.hosts}
        )


class TestRunScopedContainer(unittest.TestCase):
    CONTAINER = {"lifetime": "per_run", "name": "cvs_demo_w1", "image": "img"}

    def test_two_runs_get_distinct_names_and_one_run_keeps_its_name(self):
        first = suite.run_scoped_container(self.CONTAINER, "aaaa1111", "cvs_demo")
        second = suite.run_scoped_container(self.CONTAINER, "bbbb2222", "cvs_demo")
        self.assertEqual(first["name"], "cvs_demo_w1-aaaa1111")
        self.assertNotEqual(first["name"], second["name"])
        self.assertEqual(self.CONTAINER["name"], "cvs_demo_w1")

    def test_a_missing_name_uses_the_suite_default(self):
        self.assertEqual(
            suite.run_scoped_container({"image": "img"}, "aaaa1111", "cvs_demo")["name"], "cvs_demo-aaaa1111"
        )

    def test_a_persistent_container_keeps_the_name_later_runs_look_for(self):
        container = {"lifetime": "persistent", "name": "shared", "image": "img"}
        self.assertIs(suite.run_scoped_container(container, "aaaa1111", "cvs_demo"), container)


class TestSuiteOrdering(unittest.TestCase):
    def test_other_modules_keep_their_positions_and_order(self):
        mine, other = "/repo/cvs/tests/training/demo", "/repo/cvs/tests/network/peer"
        items = [
            _item(mine, "test_teardown"),
            _item(other, "test_setup"),
            _item(mine, "test_training[a]"),
            _item(other, "test_launch_container"),
            _item(mine, "test_launch_container"),
            _item(other, "test_teardown"),
        ]
        untouched = [(index, item) for index, item in enumerate(items) if item.path.parent != Path(mine)]
        suite.order_suite_items(items, mine, ORDER)
        self.assertEqual(
            [item.name for item in items if item.path.parent == Path(mine)],
            ["test_launch_container", "test_training[a]", "test_teardown"],
        )
        for index, item in untouched:
            self.assertIs(items[index], item)

    def test_unknown_tests_sort_after_the_lifecycle(self):
        mine = "/repo/cvs/tests/training/demo"
        items = [_item(mine, "test_extra"), _item(mine, "test_teardown"), _item(mine, "test_stage_dataset")]
        suite.order_suite_items(items, mine, ORDER)
        self.assertEqual([item.name for item in items], ["test_stage_dataset", "test_teardown", "test_extra"])


class TestContainerAbsence(unittest.TestCase):
    def test_gone_on_every_host(self):
        self.assertEqual(suite.container_absence_problem(_Orch(), "c"), "")

    def test_running_failed_probe_and_silent_hosts_are_problems(self):
        for status, expected in (
            ({"node0": {"running": True, "exit_code": 0}, "node1": {"exit_code": 0}}, "running=['node0']"),
            ({"node0": {"exit_code": 0}, "node1": {"exit_code": 255}}, "unverified=['node1']"),
            ({"node0": {"exit_code": 0}}, "unverified=['node1']"),
        ):
            with self.subTest(status=status):
                self.assertIn(expected, suite.container_absence_problem(_Orch(status), "c"))


class TestImageUnchanged(unittest.TestCase):
    def test_a_changed_image_fails_and_a_missing_baseline_is_skipped(self):
        orch, lifecycle = _Orch(), SimpleNamespace(image_ids={"node0": "sha256:a", "node1": ""})
        with mock.patch.object(suite, "image_ids", return_value={"node0": "sha256:a"}):
            suite.verify_image_unchanged(orch, lifecycle)
        with mock.patch.object(suite, "image_ids", return_value={"node0": "sha256:b"}):
            with self.assertRaisesRegex(pytest.fail.Exception, "image changed"):
                suite.verify_image_unchanged(orch, lifecycle)
        with mock.patch.object(suite, "image_ids") as probe:
            suite.verify_image_unchanged(orch, SimpleNamespace(image_ids={}))
        probe.assert_not_called()


class TestEvaluateMetrics(unittest.TestCase):
    def evaluate(self, actuals, thresholds, enforce=True, required=(), gated=()):
        rows = []
        request = _request()
        try:
            suite.evaluate_metrics(
                actuals,
                "cell",
                "W1",
                metrics=METRICS,
                thresholds=thresholds,
                enforce=enforce,
                required=set(required),
                gated=set(gated),
                metric_rows=rows,
                request=request,
            )
            error = None
        except pytest.fail.Exception as exc:
            error = str(exc)
        return {row["metric"]: row["status"] for row in rows}, error

    def test_pass_record_and_skip(self):
        rows, error = self.evaluate(
            {"training.rate": 10.0, "training.step_time_p95_ms": 5.0},
            {"training.rate": {"kind": "min", "value": 5}, "training.step_time_p95_ms": {"kind": "info"}},
        )
        self.assertIsNone(error)
        self.assertEqual(rows, {"training.rate": "PASS", "training.step_time_p95_ms": "RECORD"})

    def test_failures_reach_both_the_panel_and_the_exported_rows(self):
        rows, error = self.evaluate(
            {"training.rate": 1.0, "training.step_time_p95_ms": 5.0},
            {"training.rate": {"kind": "min", "value": 5}},
            required={"eval_loss"},
            gated={"step_time_p95_ms"},
        )
        self.assertEqual(
            rows, {"training.rate": "FAIL", "training.step_time_p95_ms": "FAIL", "training.eval_loss": "FAIL"}
        )
        self.assertIn("threshold is missing for cell: training.step_time_p95_ms", error)
        self.assertIn("required metric was not produced: training.eval_loss", error)

    def test_a_declared_metric_that_was_not_produced_fails(self):
        rows, error = self.evaluate({}, {"training.eval_loss": {"kind": "max", "value": 3}})
        self.assertEqual(rows, {"training.eval_loss": "FAIL"})
        self.assertIn("declared metric was not produced", error)

    def test_unenforced_thresholds_only_record(self):
        rows, error = self.evaluate(
            {"training.rate": 1.0}, {"training.rate": {"kind": "min", "value": 5}}, enforce=False
        )
        self.assertIsNone(error)
        self.assertEqual(rows, {"training.rate": "RECORD"})


class TestReportHelpers(unittest.TestCase):
    def test_format_expected(self):
        self.assertEqual(suite.format_expected(None), "record-only")
        self.assertEqual(suite.format_expected({"kind": "info"}), "record-only")
        self.assertEqual(suite.format_expected({"kind": "min", "value": 3}), ">= 3")
        self.assertEqual(suite.format_expected({"kind": "max_ms", "value": 9}), "<= (ms) 9")

    def test_metric_results_page_escapes_every_cell(self):
        with tempfile.TemporaryDirectory() as tmp:
            mgr = SimpleNamespace(is_enabled=True, log_dir=Path(tmp))
            request = SimpleNamespace(config=SimpleNamespace(_html_report_manager=mgr))
            row = {"sweep": "<W1>", "metric": "m", "expected": "-", "actual": "1", "unit": "-", "status": "PASS"}
            suite.write_metric_results_html([row], "Demo & Co", request)
            page = (Path(tmp) / "metric_results.html").read_text()
        self.assertIn("&lt;W1&gt;", page)
        self.assertIn("Demo &amp; Co", page)

    def test_sweep_mode(self):
        variant = SimpleNamespace(training=SimpleNamespace(distributed=True))
        self.assertEqual(suite.sweep_mode(variant), "distributed")


if __name__ == "__main__":
    unittest.main()
