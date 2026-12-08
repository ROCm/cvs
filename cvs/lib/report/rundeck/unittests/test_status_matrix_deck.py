'''
Payload/render integration test for the ANC status_matrix deck.

Guards the regression that would otherwise ship a blank deck: a status_matrix
profile must build a populated payload and render the run card + status matrix
(with the real failure detail and artifact link), and must NOT carry the
inference "gate" vocabulary.
'''

import unittest

from cvs.lib.report.profile import load_json_profile
from cvs.lib.report.rundeck.payload import build_rundeck_payload
from cvs.lib.report.rundeck.render import render_rundeck_html

_ANC_RESULTS = {
    "_meta": {"cluster": "helios", "version": "1.7.0", "suite": "anc_test_gpu", "generated_at": "t0"},
    "groups": {
        "hbm_lvl1": {
            "nodes": {
                "10.0.0.1_n1": {
                    "status": "fail",
                    "items_summary": "Items: 6 Total | 5 PASSED, 1 FAILED",
                    "items": [{"name": "oblex_remix2", "status": "fail", "message": "ANC_PDC_DMESG_ERROR: PDC Failed"}],
                    "errors_json_href": "n1_test_hbm_lvl1_errors.json",
                    "log_tarball_href": "n1_test_hbm_lvl1_anc_logs.tar.gz",
                }
            }
        },
    },
}


class TestStatusMatrixDeck(unittest.TestCase):
    def setUp(self):
        profile = load_json_profile("anc_test_gpu")
        store = {"cvs_results_dict": _ANC_RESULTS, "inf_res_dict": _ANC_RESULTS}
        self.payload = build_rundeck_payload(profile=profile, store=store, provenance={}, cvs_version="dev")
        self.html = render_rundeck_html(self.payload)

    def test_profile_uses_run_card_and_flat_results_table(self):
        cards = load_json_profile("anc_test_gpu")["cards"]
        self.assertEqual([c["type"] for c in cards], ["run_card", "table"])
        self.assertEqual(
            cards[1]["columns"],
            ["Node", "Check", "Result", "Passed", "Failed", "Status", "Message", "Logs"],
        )

    def test_run_card_has_no_platform_rows_when_none_was_read(self):
        labels = [row[0] for row in self.payload["run_card_display"]]
        self.assertNotIn("GPU model", labels)
        self.assertNotIn("ROCm version", labels)

    def test_run_card_shows_the_platform_read_in_the_session(self):
        profile = load_json_profile("anc_test_gpu")
        store = {"cvs_results_dict": _ANC_RESULTS, "inf_res_dict": _ANC_RESULTS}
        provenance = {"gpu_model": "MI355X", "rocm_version": "7.0.0 (2 nodes), 6.4.1 (1 node)"}
        payload = build_rundeck_payload(profile=profile, store=store, provenance=provenance, cvs_version="dev")
        rows = {row[0]: row[1] for row in payload["run_card_display"]}
        self.assertEqual(rows["GPU model"], "MI355X")
        self.assertEqual(rows["ROCm version"], "7.0.0 (2 nodes), 6.4.1 (1 node)")
        self.assertEqual(rows["Cluster"], "helios")
        html = render_rundeck_html(payload)
        self.assertIn("GPU model", html)
        self.assertIn("6.4.1 (1 node)", html)

    def test_overall_status_is_fail(self):
        self.assertEqual(self.payload["overall_status"], "fail")

    def test_run_card_bound_from_dataset(self):
        # Run card values come off datasets.status_matrix.run_card_display.
        self.assertIn("helios", self.html)
        self.assertIn("1.7.0", self.html)
        self.assertIn("Run card", self.html)

    def test_full_results_lists_the_failed_test_without_expanding(self):
        table = self.payload["datasets"]["status_matrix"]["results_table"]
        self.assertEqual(
            table["headers"],
            [
                "Node",
                "Check",
                "Result",
                "Value",
                "Unit",
                "Threshold",
                "Status",
                "Message",
                "Passed",
                "Failed",
                "Logs",
            ],
        )
        self.assertEqual(table["rows"][0][2], "oblex_remix2")
        self.assertEqual(table["rows"][0][-3:-1], ["5", "1"])
        self.assertEqual(
            table["rows"][0][-1],
            [
                {"label": "errors.json", "href": "n1_test_hbm_lvl1_errors.json"},
                {"label": "logs.tar.gz", "href": "n1_test_hbm_lvl1_anc_logs.tar.gz"},
            ],
        )
        self.assertEqual(self.payload["results_table"], table)
        self.assertEqual(self.payload["run_card_display"][0][0], "Cluster")
        self.assertNotIn("headline_metric", self.payload["report"])
        self.assertNotIn("cells", self.payload)
        self.assertIn("Full results", self.html)
        self.assertIn("<th>Passed</th>", self.html)
        self.assertIn("<th>Failed</th>", self.html)
        self.assertNotIn("<th>Value</th>", self.html)
        self.assertIn("oblex_remix2", self.html)
        self.assertIn("ANC_PDC_DMESG_ERROR", self.html)
        self.assertIn("<a href='n1_test_hbm_lvl1_errors.json'>errors.json</a>", self.html)
        self.assertIn("<a href='n1_test_hbm_lvl1_anc_logs.tar.gz'>logs.tar.gz</a>", self.html)
        self.assertNotIn("<details", self.html)
        self.assertNotIn("No per-item detail captured", self.html)

    def test_no_inference_gate_vocabulary(self):
        self.assertNotIn("Gate matrix", self.html)
        self.assertNotIn("hover for tier status", self.html)
        self.assertNotIn(">Cell<", self.html)

    def test_deck_is_not_blank(self):
        # The regression: a missing profile/binding would produce an empty deck.
        self.assertIn("10.0.0.1_n1", self.html)
        self.assertGreater(len(self.html), 2000)
        self.assertIn('id="top"', self.html)
        self.assertIn('<a class="to-top" href="#top">Go to top</a>', self.html)


if __name__ == "__main__":
    unittest.main()
