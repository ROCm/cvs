'''Unit tests for the ``status_matrix`` card renderer.'''

import unittest

from cvs.lib.report.rundeck.runtime.cards import graded_heat_class, _heat_style, DeckCardRenderer
from cvs.lib.report.rundeck.runtime.theme import report_css


# Hover cell values, kept beside the shape cases below because the two
# classes of defect are different. Both gates now call one
# ``normalize_cell_grid``, so these mainly guard the renderer's use of it: before
# that, the renderer coerced cells itself and printed the literal text "None"
# where the dataset builder printed nothing.
HOVER_CELL_CASES = ([[None, 'x']], [['', 'x']], [[0, 'x']], [[False, 'x']])

# Hover grids of the wrong shape. Both gates reject these, and
# test_status_matrix_builder imports this list to drive the same cases
# through the builder. Every entry is wrong for a 1-row, 2-column grid,
# which is what both files build.
RAGGED_HOVERS = (
    [],
    [["a"]],
    [["a", "b", "c"]],
    [["a", "b"], ["c", "d"]],
    [["a", "b"], "nope"],
    ["a", "b"],
    "not-a-grid",
    {"a": 1},
)


def _dataset():
    return {
        "nodes": ["n1", "n2"],
        "groups": ["cpu_content_check", "hbm_lvl3"],
        "grid": {
            "n1": {
                "cpu_content_check": {
                    "status": "pass",
                    "items_summary": "Items: 1",
                    "items": [{"name": "a", "status": "pass"}],
                },
                "hbm_lvl3": {"status": "na", "items": []},
            },
            "n2": {
                "cpu_content_check": {"status": "pass", "items": []},
                "hbm_lvl3": {
                    "status": "fail",
                    "items_summary": "Items: 2 Total | 0 PASSED, 2 FAILED",
                    "items": [{"name": "ecc", "status": "fail", "message": "812 < 900"}],
                    "errors_json_href": "n2_errors.json",
                    "log_tarball_href": "n2_logs.tar.gz",
                },
            },
        },
    }


class TestStatusMatrixCard(unittest.TestCase):
    def setUp(self):
        self.renderer = DeckCardRenderer()

    def test_renders_table_with_group_headers(self):
        html = self.renderer.render_status_matrix({}, {}, _dataset())
        self.assertIn("status-matrix", html)
        self.assertIn("cpu_content_check", html)
        self.assertIn("hbm_lvl3", html)

    def test_fail_cell_has_details_and_items(self):
        html = self.renderer.render_status_matrix({}, {}, _dataset())
        self.assertIn("sm-fail", html)
        self.assertIn("<details", html)
        self.assertIn("ecc", html)
        self.assertIn("812 &lt; 900", html)  # message HTML-escaped

    def test_fail_cell_shows_artifact_links(self):
        html = self.renderer.render_status_matrix({}, {}, _dataset())
        self.assertIn("n2_errors.json", html)
        self.assertIn("n2_logs.tar.gz", html)

    def test_fail_cell_count_uses_summary_not_failure_len(self):
        # items holds only failures; the cell count must come from items_summary,
        # not len(items) -- otherwise a 10-passed/2-failed cell reads as "0/2".
        cell = {
            "status": "fail",
            "items_summary": "Items: 12 Total | 10 PASSED, 2 FAILED",
            "items": [
                {"name": "a", "status": "fail", "message": "x"},
                {"name": "b", "status": "fail", "message": "y"},
            ],
        }
        html = DeckCardRenderer._status_cell_html(cell)
        self.assertIn("10 PASSED, 2 FAILED", html)
        self.assertNotIn("0/2 items", html)

    def test_na_cell_is_not_expandable(self):
        html = self.renderer.render_status_matrix({}, {}, _dataset())
        self.assertIn("chip-na", html)
        self.assertIn("group not on node", html)

    def test_na_cell_shows_its_skip_reason(self):
        html = DeckCardRenderer._status_cell_html({"status": "na", "items_summary": "env is disabled"})
        self.assertIn("env is disabled", html)
        self.assertNotIn("group not on node", html)

    def test_empty_dataset_message(self):
        html = self.renderer.render_status_matrix({}, {}, {"nodes": [], "groups": [], "grid": {}})
        self.assertIn("No node results", html)

    def test_item_message_is_hidden_only_on_a_passing_row(self):
        # A passing row needs no explanation; every other status is there
        # because something happened, and the message is what says what.
        item_pass = DeckCardRenderer._status_item_html({"name": "x", "status": "pass", "message": "should hide"})
        self.assertNotIn("should hide", item_pass)
        for status in ("fail", "na", "skip", "warn"):
            rendered = DeckCardRenderer._status_item_html({"name": "y", "status": status, "message": "shown"})
            self.assertIn("shown", rendered, f"a {status} item must keep its reason")

    def test_card_registered_in_renderer_map(self):
        self.assertIn("status_matrix", self.renderer.card_renderers())

    def test_render_card_wraps_in_titled_section(self):
        payload = {
            "deck_profile": {
                "cards": [
                    {
                        "type": "status_matrix",
                        "id": "results",
                        "title": "Full results",
                        "bind": "datasets.status_matrix",
                    }
                ]
            },
            "datasets": {"status_matrix": _dataset()},
        }
        card = payload["deck_profile"]["cards"][0]
        section_id, html, in_nav = self.renderer.render_card(payload, card)
        self.assertEqual(section_id, "results")
        self.assertIn("Full results", html)
        self.assertTrue(in_nav)

    def test_default_hint_is_generic(self):
        html = self.renderer.render_status_matrix({}, {}, _dataset())
        self.assertIn("item breakdown", html)
        self.assertNotIn("ANC", html)

    def test_profile_hint_is_escaped(self):
        html = self.renderer.render_status_matrix({}, {"hint": "<b>Preset items</b>"}, _dataset())
        self.assertIn("&lt;b&gt;Preset items&lt;/b&gt;", html)
        self.assertNotIn("item breakdown", html)

    def test_status_overview_shows_pass_rate_and_failures(self):
        rate, passed, row_passed = 0.75, 3, 1
        overview = {
            "pass_rate": rate,
            "counts": {"pass": passed, "fail": 1, "na": 2},
            "failures_by_node": [{"node": "n2", "fail": 1, "pass": row_passed, "na": 0}],
            "failures_by_group": [{"group": "hbm_lvl3", "fail": 1, "pass": row_passed, "na": 0}],
        }
        html = self.renderer.render_status_overview({}, {}, overview)
        self.assertIn("75%", html)
        self.assertIn("n2", html)
        self.assertIn("hbm_lvl3", html)
        self.assertIn("overview-table", html)

    def test_overview_uses_the_profile_label_for_a_column(self):
        overview = {
            "group_label": "check",
            "pass_rate": 0.67,
            "counts": {"pass": 4, "fail": 2, "na": 0},
            "failures_by_node": [{"node": "n1", "fail": 1, "pass": 2, "na": 0}],
            "failures_by_group": [{"group": "version_drift", "fail": 2, "pass": 0, "na": 0}],
        }
        html = self.renderer.render_status_overview({}, {}, overview)
        self.assertIn("node × check", html)
        self.assertNotIn("node × group", html)
        self.assertIn("<th>Check</th>", html)
        self.assertNotIn("<th>Group</th>", html)
        self.assertIn("version_drift", html)

    def test_overview_keeps_the_label_capitalisation_in_the_table_title(self):
        overview = {
            "group_label": "GPU test",
            "pass_rate": 0.5,
            "counts": {"pass": 1, "fail": 1, "na": 0},
            "failures_by_node": [],
            "failures_by_group": [{"group": "g1", "fail": 1, "pass": 1, "na": 0}],
        }
        html = self.renderer.render_status_overview({}, {}, overview)
        self.assertIn("<th>GPU test</th>", html)
        self.assertNotIn("Gpu test", html)

    def test_overview_escapes_the_label_in_every_place_it_is_printed(self):
        overview = {
            "group_label": "<b>x</b>",
            "pass_rate": 0.5,
            "counts": {"pass": 1, "fail": 1, "na": 0},
            "failures_by_node": [],
            "failures_by_group": [{"group": "g1", "fail": 1, "pass": 1, "na": 0}],
        }
        html = self.renderer.render_status_overview({}, {}, overview)
        self.assertNotIn("<b>x</b>", html)
        self.assertIn("node × &lt;b&gt;x&lt;/b&gt;", html)
        self.assertIn("<th>&lt;b&gt;x&lt;/b&gt;</th>", html)

    def test_overview_defaults_to_group_without_a_label(self):
        overview = {
            "pass_rate": 0.5,
            "counts": {"pass": 1, "fail": 1, "na": 0},
            "failures_by_node": [],
            "failures_by_group": [{"group": "hbm_lvl3", "fail": 1, "pass": 1, "na": 0}],
        }
        html = self.renderer.render_status_overview({}, {}, overview)
        self.assertIn("node × group", html)
        self.assertIn("<th>Group</th>", html)

    def test_matrix_hint_uses_the_profile_label(self):
        data = {**_dataset(), "group_label": "check"}
        html = self.renderer.render_status_matrix({}, {}, data)
        self.assertIn("node × check", html)

    def test_status_overview_empty(self):
        passed = 0
        html = self.renderer.render_status_overview({}, {}, {"counts": {"pass": passed, "fail": 0, "na": 0}})
        self.assertIn("No node results", html)

    def test_metric_charts_threshold_series_and_heatmap(self):
        data = {
            "metrics": [
                {
                    "name": "rtotal",
                    "group": "a2a",
                    "unit": "GB/s",
                    "threshold": 400,
                    "direction": "higher",
                    "points": [
                        {"node": "n1", "value": 420, "status": "pass"},
                        {"node": "n2", "value": 10, "status": "fail"},
                    ],
                }
            ],
            "series": [
                {
                    "name": "power",
                    "node": "n1",
                    "unit": "W",
                    "points": [{"x": "GPU0", "y": 300}, {"x": "GPU1", "y": 280}],
                }
            ],
            "heatmaps": [
                {
                    "name": "xgmi",
                    "node": "n1",
                    "unit": "GB/s",
                    "rows": ["GPU0"],
                    "cols": ["GPU1"],
                    "values": [[48.2]],
                    "threshold": 40,
                    "direction": "higher",
                }
            ],
        }
        html = self.renderer.render_metric_charts({}, {}, data)
        self.assertIn("chart-bar-pass", html)
        self.assertIn("chart-bar-fail", html)
        self.assertIn("chart-threshold", html)
        self.assertIn("higher is better", html)
        self.assertIn("power", html)
        self.assertIn("hm-pass", html)
        self.assertIn("xgmi", html)

    def _graded_heatmap_html(self, value, scale):
        data = {
            "metrics": [],
            "series": [],
            "heatmaps": [
                {
                    "name": "nic_bandwidth",
                    "node": "n1",
                    "unit": "% of median",
                    "rows": ["nic0"],
                    "cols": ["nic1"],
                    "values": [[value]],
                    "threshold": 90,
                    "direction": "higher",
                    "scale": scale,
                }
            ],
        }
        return self.renderer.render_metric_charts({}, {}, data)

    def test_graded_scale_bands_values_between_threshold_and_reference(self):
        bands = {85: "hm-g1", 92: "hm-g2", 95: "hm-g3", 99: "hm-g4"}
        for value, expected in bands.items():
            html = self._graded_heatmap_html(value, "graded")
            self.assertIn(expected, html, f'{value} should render as {expected}')

    def test_heatmap_without_a_scale_keeps_binary_pass_fail(self):
        self.assertIn("hm-pass", self._graded_heatmap_html(95, None))
        self.assertNotIn("hm-g", self._graded_heatmap_html(95, None))
        self.assertIn("hm-fail", self._graded_heatmap_html(85, None))

    def test_unknown_scale_falls_back_to_binary(self):
        html = self._graded_heatmap_html(95, "rainbow")
        self.assertIn("hm-pass", html)
        self.assertNotIn("hm-g", html)

    def _hover_heatmap_html(self, hover):
        heat = {
            "name": "proximity",
            "node": "n1",
            "unit": "switches",
            "rows": ["n1"],
            "cols": ["n2", "n3"],
            "values": [[3.0, 5.0]],
        }
        if hover is not None:
            heat["hover"] = hover
        return self.renderer.render_metric_charts({}, {}, {"metrics": [], "series": [], "heatmaps": [heat]})

    def test_hover_text_reaches_the_rendered_cell(self):
        html = self._hover_heatmap_html([["4.4 us (+2.3 vs baseline)", "6.7 us (+4.6 vs baseline)"]])
        self.assertIn("title='n1 → n2: 4.4 us (+2.3 vs baseline)'", html)
        self.assertIn("title='n1 → n3: 6.7 us (+4.6 vs baseline)'", html)

    def test_heatmap_without_hover_renders_no_title_attribute(self):
        # The regression guard for every deck that does not use hover: an
        # absent key must leave the cell exactly as it was.
        self.assertNotIn("title=", self._hover_heatmap_html(None))

    def test_blank_hover_cell_renders_no_title_attribute(self):
        html = self._hover_heatmap_html([["", "6.7 us"]])
        self.assertNotIn("title='n1 → n2", html)
        self.assertIn("title='n1 → n3: 6.7 us'", html)

    def test_ragged_hover_is_ignored_and_the_heatmap_still_renders(self):
        # The numbers are good data; a malformed optional annotation must not
        # cost the measurement they came from. Checked here and not only in
        # the dataset builder because a cluster grid published through _meta
        # reaches this renderer unvalidated.
        for ragged in RAGGED_HOVERS:
            html = self._hover_heatmap_html(ragged)
            self.assertIn("proximity", html, f'{ragged!r} should still render the heatmap')
            self.assertNotIn("title=", html, f'{ragged!r} should not reach the cell')

    def test_a_none_cell_renders_no_tooltip(self):
        # Found in review: the renderer used to str() the cell, so a None
        # became the literal tooltip "None" while the builder emitted ''.
        html = self._hover_heatmap_html([[None, 'later']])
        self.assertNotIn('None', html)
        self.assertIn("title='n1 → n3: later'", html)

    def test_cell_coercion_matches_the_dataset_builder(self):
        # Both gates now call the same normalize_cell_grid, so a cell value can
        # no longer mean one thing on the _meta path and another on the
        # per-node path. Asserted against the shared rule directly.
        from cvs.lib.report.render.heatmap_hover import normalize_cell_grid

        for case in HOVER_CELL_CASES:
            with self.subTest(case=case):
                shared, problem = normalize_cell_grid(case, 1, 2)
                self.assertEqual(problem, '')
                html = self._hover_heatmap_html(case)
                for col, cell in enumerate(shared[0]):
                    marker = f"title='n1 → n{col + 2}: {cell}'"
                    self.assertEqual(marker in html, bool(cell), f'{case} cell {col} disagrees')

    def test_hover_text_is_escaped_into_the_attribute(self):
        html = self._hover_heatmap_html([["3 µs <b>'quoted'</b>", ""]])
        self.assertNotIn("<b>", html)
        self.assertNotIn("'quoted'", html)
        self.assertIn("&#x27;quoted&#x27;", html)

    def test_theme_defines_every_graded_band(self):
        css = report_css()
        for band in ("hm-g1", "hm-g2", "hm-g3", "hm-g4"):
            self.assertIn(f".{band}", css)

    def test_metric_charts_empty_message(self):
        html = self.renderer.render_metric_charts({}, {}, {"metrics": [], "series": [], "heatmaps": []})
        self.assertIn("No metric data", html)

    def test_metric_charts_hide_when_empty(self):
        card = {
            "type": "metric_charts",
            "id": "metrics",
            "title": "Metrics",
            "bind": "datasets.status_matrix.metric_charts",
            "when_empty": "hide",
        }
        payload = {"datasets": {"status_matrix": {"metric_charts": {"metrics": [], "series": [], "heatmaps": []}}}}
        section_id, html, in_nav = self.renderer.render_card(payload, card)
        self.assertEqual(section_id, "")
        self.assertEqual(html, "")
        self.assertFalse(in_nav)

    def test_health_cards_registered(self):
        renderers = self.renderer.card_renderers()
        self.assertIn("status_overview", renderers)
        self.assertIn("metric_charts", renderers)

    def test_theme_includes_overview_and_heatmap_rules(self):
        css = report_css()
        self.assertIn(".overview-split", css)
        self.assertIn(".chart-bar-pass", css)
        self.assertIn(".chart-threshold", css)
        self.assertIn(".hm-pass", css)
        self.assertIn(".rd-pager", css)
        self.assertIn("grid-template-columns: 1fr", css)

    def test_short_results_table_has_no_pager(self):
        html = self.renderer.render_table({}, {"id": "results"}, {"headers": ["Node"], "rows": [["n1"], ["n2"]]})
        self.assertNotIn("rd-pager", html)
        self.assertIn("n1", html)
        self.assertIn("n2", html)

    def test_long_results_table_pages_every_suite(self):
        rows = [[f"n{index}"] for index in range(26)]
        html = self.renderer.render_table({}, {"id": "results"}, {"headers": ["Node"], "rows": rows})
        self.assertIn("rd-pager", html)
        self.assertIn("1–25 of 26", html)
        self.assertIn("Previous", html)
        self.assertIn("Next", html)
        self.assertIn("<tr hidden>", html)
        self.assertIn("n25", html)
        self.assertNotIn("<tr hidden><td>n0</td>", html)

    def test_table_card_can_drop_columns(self):
        table = {
            "headers": ["Node", "Check", "Result", "Value", "Unit", "Threshold", "Status", "Message"],
            "rows": [["n1", "hbm", "hbm_bw", "—", "—", "—", "fail", "hbm_bw failed"]],
        }
        card = {"id": "results", "columns": ["Node", "Check", "Result", "Status", "Message"]}
        html = self.renderer.render_table({}, card, table)
        self.assertIn("<th>Message</th>", html)
        self.assertNotIn("<th>Value</th>", html)
        self.assertIn("<td>hbm_bw failed</td>", html)
        self.assertNotIn("<td>—</td>", html)

    def test_long_status_matrix_pages_nodes(self):
        nodes = [f"n{index}" for index in range(26)]
        grid = {node: {"check": {"status": "pass", "items": []}} for node in nodes}
        html = self.renderer.render_status_matrix(
            {}, {"id": "results"}, {"nodes": nodes, "groups": ["check"], "grid": grid}
        )
        self.assertIn("rd-pager", html)
        self.assertIn("1–25 of 26", html)
        self.assertIn("n25", html)

    def test_long_gate_matrix_pages(self):
        rows = [
            {"label": f"c{index}", "cell_id": str(index), "concurrency": index, "tiers": {"throughput": "pass"}}
            for index in range(26)
        ]
        html = self.renderer.render_gate_matrix(
            {"report": {"metric_tier_order": ["throughput"]}},
            {"id": "gates"},
            rows,
        )
        self.assertIn("rd-pager", html)
        self.assertIn("1–25 of 26", html)
        self.assertIn("<tr hidden>", html)

    def test_short_gate_matrix_has_no_pager(self):
        rows = [{"label": "c0", "cell_id": "0", "concurrency": 1, "tiers": {"throughput": "pass"}}]
        html = self.renderer.render_gate_matrix(
            {"report": {"metric_tier_order": ["throughput"]}},
            {"id": "gates"},
            rows,
        )
        self.assertNotIn("rd-pager", html)
        self.assertIn("c0", html)

    def test_long_overview_table_pages(self):
        nodes = [{"node": f"n{index}", "pass": 1, "fail": 0, "na": 0} for index in range(26)]
        html = self.renderer.render_status_overview(
            {},
            {"id": "overview"},
            {"failures_by_node": nodes, "failures_by_group": []},
        )
        self.assertIn("rd-pager", html)
        self.assertIn("1–25 of 26", html)
        self.assertIn("n25", html)


class TestGradedRejectsNonFinite(unittest.TestCase):
    """NaN loses every `<` comparison, so an ungated NaN lands on the healthy
    colour -- the most misleading answer the ramp can give."""

    def test_a_nan_value_is_not_graded_green(self):
        self.assertIsNone(graded_heat_class(float('nan'), 90))

    def test_a_nan_threshold_is_not_graded_green(self):
        self.assertIsNone(graded_heat_class(95, float('nan')))

    def test_infinities_are_refused(self):
        self.assertIsNone(graded_heat_class(float('inf'), 90))
        self.assertIsNone(graded_heat_class(95, float('-inf')))

    def test_graded_renders_a_nan_exactly_as_the_ungraded_path_does(self):
        # The ramp is opt-in; it must never change how a value renders.
        nan = float('nan')
        self.assertEqual(
            _heat_style(nan, 90, 'higher', 0, 100, 'graded'),
            _heat_style(nan, 90, 'higher', 0, 100, None),
        )

    def test_ordinary_values_still_grade(self):
        self.assertEqual(graded_heat_class(95, 90), 'hm-g3')


class TestHeatmapAxisLabels(unittest.TestCase):
    """A square grid of NIC names cannot be read without knowing which axis
    sends and which receives, and the topology profile has no interactive
    viewer to fall back on."""

    HEAT = {
        'name': 'NIC bandwidth',
        'rows': ['nic0'],
        'cols': ['nodeB:nic0'],
        'values': [[100.0]],
        'row_label': 'source NIC',
        'col_label': 'destination NIC',
    }

    def _panel(self, heat):
        return DeckCardRenderer()._heatmap_panel(heat)

    def test_both_axis_labels_are_rendered(self):
        panel = self._panel(self.HEAT)
        self.assertIn('source NIC', panel)
        self.assertIn('destination NIC', panel)

    def test_a_heatmap_without_labels_is_unchanged(self):
        bare = {key: value for key, value in self.HEAT.items() if not key.endswith('_label')}
        self.assertIn('<th></th>', self._panel(bare))

    def test_a_label_is_escaped_not_injected(self):
        panel = self._panel({**self.HEAT, 'row_label': '<script>x</script>'})
        self.assertNotIn('<script>', panel)
        self.assertIn('&lt;script&gt;', panel)

    def test_the_corner_class_is_styled(self):
        self.assertIn('hm-corner', self._panel(self.HEAT))
        self.assertIn('hm-corner', report_css())


class TestAnNaCellKeepsWhatTheCallerSaid(unittest.TestCase):
    """A reason recorded and then discarded by the renderer is the same as no
    reason at all. 'group not on node' is the fallback for a suite that did
    not run here, not an answer for one that explained itself."""

    def test_a_reason_on_an_na_cell_is_rendered(self):
        cell = {
            "status": "na",
            "items_summary": "not in scope: no NIC matches CVS_TOPO_NICS",
            "items": [
                {"name": "mlx0 excluded", "status": "na", "message": "not selected by CVS_TOPO_NICS"},
            ],
        }
        rendered = DeckCardRenderer._status_cell_html(cell)
        self.assertIn("no NIC matches CVS_TOPO_NICS", rendered)
        self.assertIn("not selected by CVS_TOPO_NICS", rendered)
        self.assertNotIn("group not on node", rendered, 'the group did apply to this node')

    def test_an_na_cell_with_nothing_to_say_is_unchanged(self):
        rendered = DeckCardRenderer._status_cell_html({"status": "na"})
        self.assertIn("group not on node", rendered)

    def test_an_na_cell_with_a_summary_but_no_items_stays_one_line(self):
        # host-configs and AGFHC build exactly this shape. An expandable
        # whose body reads "No per-item detail captured" is worse than the
        # chip it replaced.
        rendered = DeckCardRenderer._status_cell_html({"status": "na", "items_summary": "not applicable"})
        self.assertIn("not applicable", rendered)
        self.assertNotIn("<details", rendered)
        self.assertNotIn("No per-item detail captured", rendered)

    def test_an_excluded_nic_reason_shows_on_a_failed_node_too(self):
        cell = {
            "status": "fail",
            "items_summary": "kernel errors during the measurement",
            "items": [{"name": "mgmt0 excluded", "status": "na", "message": "no GPU in the same PCI domain"}],
        }
        self.assertIn("no GPU in the same PCI domain", DeckCardRenderer._status_cell_html(cell))


class TestCardGroupFilter(unittest.TestCase):
    """A card that names groups draws only those, so two cards can share a dataset."""

    def setUp(self):
        self.renderer = DeckCardRenderer()
        self.data = {
            "metrics": [],
            "series": [],
            "heatmaps": [
                {"name": "rail map", "group": "rail_validation", "rows": ["n1"], "cols": ["g0"], "values": [[1]]},
                {"name": "nic bw", "group": "nic_bandwidth", "rows": ["n1"], "cols": ["g0"], "values": [[2]]},
            ],
        }

    def test_an_unfiltered_card_still_draws_everything(self):
        html = self.renderer.render_metric_charts({}, {}, self.data)
        self.assertIn("rail map", html)
        self.assertIn("nic bw", html)

    def test_a_card_naming_one_group_leaves_the_other_out(self):
        # The duplicate-section defect: two cards bound to one metric_charts
        # dataset each drew all of it, so every chart appeared twice and a
        # rail heatmap was filed under a NIC-bandwidth heading.
        html = self.renderer.render_metric_charts({}, {"groups": ["rail_validation"]}, self.data)
        self.assertIn("rail map", html)
        self.assertNotIn("nic bw", html)

    def test_a_card_whose_groups_match_nothing_says_so_rather_than_drawing_all(self):
        html = self.renderer.render_metric_charts({}, {"groups": ["absent"]}, self.data)
        self.assertIn("No metric data recorded.", html)


class TestCellStatus(unittest.TestCase):
    """A stated per-cell verdict colours the cell instead of its value."""

    def setUp(self):
        self.renderer = DeckCardRenderer()

    def _html(self, values, cell_status, **extra):
        heat = {
            "name": "grid",
            "rows": ["n1"],
            "cols": ["a", "b"],
            "values": values,
            "cell_status": cell_status,
            **extra,
        }
        return self.renderer.render_metric_charts({}, {}, {"metrics": [], "series": [], "heatmaps": [heat]})

    def test_a_verdict_beats_the_colour_the_number_would_earn(self):
        # A rail key index is nominal: 8 is not "hotter" than 1, which is
        # exactly what the continuous ramp used to say.
        html = self._html([[1, 8]], [["pass", "fail"]])
        self.assertIn("hm-pass", html)
        self.assertIn("hm-fail", html)
        self.assertNotIn("hm-scale", html)

    def test_a_blocked_cell_reads_differently_from_a_missing_one(self):
        html = self._html([[None, None]], [["blocked", ""]], blocked_note="same node")
        self.assertIn("hm-blocked", html)
        self.assertIn("·", html)
        self.assertIn("—", html)
        self.assertIn("same node", html)

    def test_no_legend_when_nothing_is_blocked(self):
        self.assertNotIn("hm-key", self._html([[1, 2]], [["pass", "pass"]]))

    def test_an_empty_verdict_leaves_the_cell_to_its_value(self):
        html = self._html([[95, 95]], [["", ""]], threshold=90, direction="higher")
        self.assertIn("hm-pass", html)

    def test_a_ragged_verdict_grid_is_dropped_and_the_heatmap_still_draws(self):
        html = self._html([[1, 2]], [["pass"]])
        self.assertIn("grid", html)
        self.assertNotIn("hm-pass", html)

    def test_a_verdict_this_deck_cannot_draw_falls_back_to_the_value(self):
        # The builder drops a word it does not know and lets the value colour
        # the cell. A cluster grid published through _meta reaches only this
        # gate, so it has to reach the same answer.
        html = self._html([[95, 95]], [["bogus", "bogus"]], threshold=90, direction="higher")
        self.assertIn("hm-pass", html)
        self.assertNotIn("hm-na", html)

    def test_blocked_has_its_own_style(self):
        self.assertIn(".hm-blocked", report_css())


class TestNodeDisplayNames(unittest.TestCase):
    """The grid shows the name a suite resolved, and keeps the address reachable."""

    def _matrix(self, display):
        dataset = {
            "nodes": ["192.168.1.218"],
            "groups": ["rail_validation"],
            "grid": {"192.168.1.218": {"rail_validation": {"status": "pass", "items_summary": "ok"}}},
            "node_display": display,
        }
        return DeckCardRenderer.render_status_matrix({}, {}, dataset)

    def test_a_resolved_name_replaces_the_address_on_the_row(self):
        html = self._matrix({"192.168.1.218": "Cairo"})
        self.assertIn("Cairo", html)

    def test_the_address_stays_as_the_row_tooltip(self):
        # The cluster file and the hostfile are keyed on it, so a reader
        # matching the deck against either still needs to see it.
        self.assertIn("title='192.168.1.218'", self._matrix({"192.168.1.218": "Cairo"}))

    def test_no_name_leaves_the_address_showing_and_adds_no_tooltip(self):
        html = self._matrix({})
        self.assertIn("192.168.1.218", html)
        self.assertNotIn("title=", html)


if __name__ == "__main__":
    unittest.main()
