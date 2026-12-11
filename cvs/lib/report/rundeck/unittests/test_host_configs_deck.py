'''
Payload/render test for the host config status_matrix deck.

A registered host_configs_cvs profile must render the run card, health overview,
and the node x check matrix, hide measurements when a run has none, and must not
use inference gate vocabulary.
'''

import unittest

from cvs.lib.report.profile import load_json_profile
from cvs.lib.report.rundeck.config_adapter import resolve_report_config
from cvs.lib.report.rundeck.payload import SummaryMetaApplier, build_rundeck_payload
from cvs.lib.report.rundeck.render import render_rundeck_html

_HOST_RESULTS = {
    "_meta": {
        "cluster": "helios",
        "version": "7.0.2",
        "version_label": "ROCm version",
        "suite": "host_configs_cvs",
        "generated_at": "t0",
    },
    "groups": {
        "os_release": {
            "nodes": {
                "node-a": {
                    "status": "fail",
                    "items_summary": "22.04.1",
                    "items": [
                        {
                            "name": "os_version",
                            "status": "fail",
                            "message": "Installed OS Version 22.04.1 not matching expected version 24.04 on node node-a",
                        }
                    ],
                    "errors_json_href": "",
                    "log_tarball_href": "",
                }
            }
        },
    },
}


class TestHostConfigsDeck(unittest.TestCase):
    def setUp(self):
        self.profile = load_json_profile("host_configs_cvs")
        store = {"cvs_results_dict": _HOST_RESULTS, "inf_res_dict": _HOST_RESULTS}
        self.payload = SummaryMetaApplier(resolve_report_config(self.profile)).apply(
            build_rundeck_payload(profile=self.profile, store=store, provenance={}, cvs_version="dev")
        )
        self.html = render_rundeck_html(self.payload)

    def test_profile_cards_overview_and_viewer(self):
        types = [card["type"] for card in self.profile["cards"]]
        self.assertEqual(
            types,
            ["run_card", "lifecycle_timeline", "status_overview", "metric_charts", "table"],
        )
        metrics = next(card for card in self.profile["cards"] if card["type"] == "metric_charts")
        self.assertEqual(metrics["bind"], "datasets.status_matrix.metric_charts")
        self.assertEqual(metrics["when_empty"], "hide")
        self.assertTrue(self.profile["interactive_viewer"])
        self.assertEqual(self.profile["sources"]["results"], "host_res_dict")
        self.assertEqual(self.profile["sources"]["lifecycle"], "lifecycle")
        self.assertEqual(self.profile["dataset_builder"], "status_matrix")
        self.assertEqual(self.profile["report_basename"], "host_configs_run_deck")
        self.assertIn("Pass rate", self.html)
        self.assertIn("results-table", self.html)
        self.assertIn("host_configs_run_deck_viewer.html", self.html)
        self.assertNotIn("Measurements", self.html)
        self.assertNotIn("item breakdown", self.html)

    def test_lifecycle_draws_recorded_checks(self):
        store = {
            "cvs_results_dict": _HOST_RESULTS,
            "inf_res_dict": _HOST_RESULTS,
            "lifecycle_report": {
                "health": [("os_release", 1.5, "s"), ("rocm_version", 2.0, "s"), ("nic_pcie", 0.0, "s")]
            },
        }
        payload = build_rundeck_payload(profile=self.profile, store=store, provenance={}, cvs_version="dev")
        html = render_rundeck_html(payload)
        self.assertIn("Lifecycle timeline", html)
        self.assertIn("1.5s", html)
        self.assertIn("rocm version", html)
        self.assertNotIn("nic pcie", html)

    def test_overall_status_is_fail(self):
        self.assertEqual(self.payload["overall_status"], "fail")

    def test_run_card_names_rocm_version(self):
        self.assertIn("ROCm version", self.html)
        self.assertIn("7.0.2", self.html)
        self.assertIn("helios", self.html)
        self.assertNotIn("ANC version", self.html)

    def test_status_matrix_shows_failed_check(self):
        self.assertIn("results-table", self.html)
        self.assertIn("os_release", self.html)
        self.assertIn("node-a", self.html)
        self.assertIn("os_version", self.html)

    def test_no_inference_gate_vocabulary(self):
        self.assertNotIn("Gate matrix", self.html)
        self.assertNotIn("hover for tier status", self.html)


_READINESS_CHECKS = (
    "gpu_idle_state",
    "host_kernel_params",
    "host_os_tuning",
    "host_persistent_env",
    "host_inventory",
    "host_platform_extras",
)


_WARNING = "warning: Kernel parameter iommu is given more than once (off, pt); the last one applies"


def _readiness_results():
    def cell(status, summary="", items=()):
        return {
            "status": status,
            "items_summary": summary,
            "items": list(items),
            "errors_json_href": "",
            "log_tarball_href": "",
        }

    failure = "Kernel parameter iommu=pt is not set (found: absent)"
    nodes = {
        "gpu-a-02": {check: cell("pass") for check in _READINESS_CHECKS},
        "gpu-a-03": {check: cell("pass") for check in _READINESS_CHECKS},
        "gpu-a-04": {check: cell("pass") for check in _READINESS_CHECKS},
    }
    nodes["gpu-a-03"]["host_kernel_params"] = cell(
        "fail", failure, [{"name": "host_kernel_params", "status": "fail", "message": failure}]
    )
    nodes["gpu-a-02"]["host_kernel_params"] = cell("pass", _WARNING)
    nodes["gpu-a-04"]["host_kernel_params"] = cell("na", "kernel_params is disabled")
    return {
        "_meta": {
            "cluster": "helios",
            "version": "7.0.2",
            "version_label": "ROCm version",
            "suite": "host_configs_cvs",
            "generated_at": "t0",
        },
        "groups": {
            check: {"nodes": {node: cells[check] for node, cells in nodes.items()}} for check in _READINESS_CHECKS
        },
    }


class TestHostReadinessColumns(unittest.TestCase):
    def setUp(self):
        profile = load_json_profile("host_configs_cvs")
        results = _readiness_results()
        store = {"cvs_results_dict": results, "inf_res_dict": results}
        payload = SummaryMetaApplier(resolve_report_config(profile)).apply(
            build_rundeck_payload(profile=profile, store=store, provenance={}, cvs_version="dev")
        )
        self.payload = payload
        self.html = render_rundeck_html(payload)

    def test_each_check_is_a_column_in_the_documented_order(self):
        self.assertEqual(self.payload["datasets"]["status_matrix"]["groups"], list(_READINESS_CHECKS))

    def test_failed_cell_shows_the_finding(self):
        self.assertIn("Kernel parameter iommu=pt is not set (found: absent)", self.html)
        self.assertEqual(self.payload["overall_status"], "fail")

    def test_warning_keeps_the_pass_chip_and_shows_the_warning(self):
        self.assertIn(_WARNING, self.html)

    def test_disabled_check_is_a_not_applicable_chip_with_the_skip_reason(self):
        self.assertIn("kernel_params is disabled", self.html)
        self.assertEqual(self.payload["datasets"]["status_matrix"]["counts"], {"pass": 16, "fail": 1, "na": 1})


if __name__ == "__main__":
    unittest.main()
