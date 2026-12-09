"""Unit tests for preflight report rendering."""

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..', '..'))

from cvs.lib.preflight.report import PreflightReportGenerator, _check_warnings_html


class TestNodeSmokeCheckWarningsReport(unittest.TestCase):
    def setUp(self):
        self.generator = PreflightReportGenerator(None, {}, config_dict={})

    def _tier2_results(self, passing=False):
        reason = [] if passing else ["rccl: timeout"]
        status = "PASS" if passing else "FAIL"
        return {
            "tier2_perf": True,
            "gpus_per_node": 2,
            "warnings": ["node_smoke_tier1.nccl_socket_ifname is empty <x>"],
            "tier2_thresholds": {"gemm_tflops_min": 600, "hbm_gbs_min": 2000, "rccl_gbs_min": 100},
            "node_results": {
                host: {
                    "status": status,
                    "fail_reasons": reason,
                    "node_payload": {
                        "tier1": {"per_gpu": [{"gpu": 0, "status": "PASS"}, {"gpu": 1, "status": "PASS"}]},
                        "tier2": {"rccl": {"status": "PASS", "gbs": 120}} if passing else {},
                    },
                }
                for host in ("node0", "node1")
            },
        }

    def test_tier2_section_shows_warning_once_and_on_failed_rccl_row(self):
        html_out = self.generator._generate_node_smoke_tier2_html(self._tier2_results())
        self.assertIn("cvs-check-warnings", html_out)
        self.assertIn("&#9888;", html_out)
        self.assertIn("&lt;x&gt;", html_out)
        self.assertNotIn("<x>", html_out)
        self.assertEqual(html_out.count("node_smoke_tier1.nccl_socket_ifname is empty &lt;x&gt;"), 3)

    def test_tier2_section_without_warnings_has_no_notice(self):
        results = self._tier2_results()
        results["warnings"] = []
        html_out = self.generator._generate_node_smoke_tier2_html(results)
        self.assertNotIn("cvs-check-warnings", html_out)
        self.assertIn("Thresholds:", html_out)

    def test_tier2_passing_rccl_rows_show_section_notice_only(self):
        html_out = self.generator._generate_node_smoke_tier2_html(self._tier2_results(passing=True))
        self.assertEqual(html_out.count("node_smoke_tier1.nccl_socket_ifname is empty &lt;x&gt;"), 1)

    def test_tier2_measured_failed_rccl_rows_show_notice_and_row_warnings(self):
        results = self._tier2_results()
        for node in results["node_results"].values():
            node["fail_reasons"] = []
            node["node_payload"]["tier2"] = {"rccl": {"status": "FAIL", "gbs": 80}}
        html_out = self.generator._generate_node_smoke_tier2_html(results)
        self.assertEqual(html_out.count("node_smoke_tier1.nccl_socket_ifname is empty &lt;x&gt;"), 3)

    def test_tier3_section_shows_warning(self):
        results = {
            "warnings": ["W3"],
            "failed_nodes": ["node0"],
            "node_results": {"node0": {"status": "FAIL", "fail_reasons": ["host: CPU mismatch"]}},
        }
        html_out = self.generator._generate_node_smoke_tier3_html(results)
        self.assertIn("cvs-check-warnings", html_out)
        self.assertIn("W3", html_out)
        self.assertEqual(html_out.count("Warning: W3"), 2)

    def test_tier1_section_does_not_show_warning(self):
        html_out = self.generator._generate_node_smoke_tier1_html(self._tier2_results())
        self.assertNotIn("cvs-check-warnings", html_out)
        self.assertNotIn("node_smoke_tier1.nccl_socket_ifname is empty", html_out)

    def test_full_report_places_warning_in_tier2_section(self):
        self.generator.results = {
            "summary": {"overall_status": "FAIL", "checks": {}, "recommendations": []},
            "node_smoke_tier1": self._tier2_results(),
            "node_smoke_tier3": {"node_results": {"node0": {"status": "PASS", "checks": ["host,gpu,network"]}}},
        }
        html_out = self.generator._generate_html_content()
        tier2_start = html_out.index("<h2>Node Smoke Tier 2</h2>")
        tier3_start = html_out.index("<h2>Node Smoke Tier 3</h2>")
        warning_position = html_out.index("cvs-check-warnings")
        self.assertLess(tier2_start, warning_position)
        self.assertLess(warning_position, tier3_start)

    def test_check_warnings_html_empty(self):
        self.assertEqual(_check_warnings_html([]), "")
