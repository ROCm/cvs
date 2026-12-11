'''Tests for the status-matrix health viewer.'''

import tempfile
import unittest
from pathlib import Path

from cvs.lib.report.viewer.status_matrix import write_status_matrix_viewer


class TestStatusMatrixViewer(unittest.TestCase):
    def test_embeds_payload_and_health_controls(self):
        rate, passed = 1.0, 1
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "health_run_deck_viewer.html"
            write_status_matrix_viewer(
                out,
                json_basename="health_run_deck.json",
                title="Health viewer",
                subtitle="Node results",
                embed_payload={
                    "datasets": {
                        "status_matrix": {
                            "nodes": ["n1"],
                            "groups": ["a2a"],
                            "overview": {"pass_rate": rate, "counts": {"pass": passed, "fail": 0, "na": 0}},
                            "metric_charts": {
                                "metrics": [{"name": "rtotal", "group": "a2a", "points": [{"node": "n1", "value": 1}]}],
                                "series": [],
                                "heatmaps": [],
                            },
                            "grid": {"n1": {"a2a": {"status": "pass", "items": []}}},
                        }
                    }
                },
            )
            text = out.read_text(encoding="utf-8")
            self.assertIn("health_run_deck.json", text)
            self.assertIn("Health viewer", text)
            self.assertIn('<a class="to-top" href="#top">Go to top</a>', text)
            self.assertIn("function pageLongTables", text)
            self.assertIn(".replace(/'/g, \"&#39;\")", text)
            self.assertNotIn("__PAGE_TABLES_JS__", text)
            self.assertIn("embedded-report-json", text)
            self.assertIn('"rtotal"', text)
            self.assertIn("chart.js", text)
            self.assertIn('<div class="cvs-header"', text)
            self.assertIn('class="cvs-theme-toggle"', text)
            self.assertIn("cvs-theme-change", text)
            self.assertNotIn('"#9aa3b5"', text)
            self.assertNotIn("__THEME_", text)
            self.assertIn('data-viewer="status-matrix"', text)
            self.assertIn("loadReportData", text)
            self.assertIn("renderMetricCharts", text)
            self.assertIn("renderHeatmaps", text)
            # There is no JS runtime here, so this only pins that the hover
            # branch survives a template edit; the behaviour itself is proven
            # against the Python renderer in test_status_matrix_card.
            self.assertIn("heat.hover", text)
            self.assertIn("renderDetails", text)
            self.assertIn('id="f-node"', text)
            self.assertIn('id="f-group"', text)
            self.assertIn('<option value="warn">Warn</option>', text)
            # No JS runtime here. A cell is only pass, fail or na and warn lives on its items,
            # so the Warn option only works if both cell filters go through cellMatchesStatus.
            self.assertIn("function cellMatchesStatus(cell, status)", text)
            self.assertIn("if (!cellMatchesStatus(cell, statusFilter)) return;", text)
            self.assertIn("cellMatchesStatus((grid[node] || {})[group], statusFilter)", text)
            self.assertNotIn("cellStatus(cell) !== statusFilter", text)
            self.assertNotIn("=== statusFilter));", text)
            self.assertIn('class="sub unit-label"', text)
            self.assertIn('return status === "pass" || status === "fail" ? status : "na";', text)
            self.assertIn("function itemStatus(status)", text)
            self.assertIn('itemStatus(item && item.status) === "warn"', text)
            self.assertIn("itemStatus(item.status || entry.cell.status)", text)
            self.assertIn('<th>" + esc(groupTitle(matrix)) + "</th>', text)
            self.assertNotIn("<th>Group</th>", text)
            self.assertIn(".chip-warn", text)
            self.assertIn('id="group-label"', text)
            self.assertIn("matrix.group_label", text)
            self.assertIn('id="f-metric"', text)
            self.assertIn('id="f-search"', text)
            self.assertIn("No metric data recorded.", text)
            self.assertIn("No heatmap data recorded.", text)
            self.assertNotIn("buildInteractivityChart", text)
            self.assertNotIn("loss-panel", text)
            self.assertNotIn("tradeoff-block", text)

    def test_corner_cell_rule_matches_the_static_renderer(self):
        # The viewer draws the heatmap corner in JS while the static deck draws
        # it in Python. A heatmap carrying only one axis label must look the
        # same in both, so the rule is asserted here rather than left to drift.
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "viewer.html"
            write_status_matrix_viewer(
                out,
                json_basename="deck.json",
                title="t",
                subtitle="s",
                embed_payload={"datasets": {"status_matrix": {}}},
            )
            page = out.read_text(encoding="utf-8")
        self.assertIn('[heat.row_label, heat.col_label].filter(Boolean)', page)
        self.assertNotIn('heat.row_label && heat.col_label', page)
        self.assertIn("th.hm-corner", page)

    def test_missing_embed_still_fetches_sibling_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "health_run_deck_viewer.html"
            write_status_matrix_viewer(out, json_basename="health_run_deck.json", title="Health viewer")
            text = out.read_text(encoding="utf-8")
            self.assertNotIn('<script type="application/json" id="embedded-report-json">', text)
            self.assertIn("fetch(JSON_PATH)", text)
            self.assertIn("statusMatrix", text)


if __name__ == "__main__":
    unittest.main()
