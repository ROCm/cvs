import unittest

from cvs.lib.training.pytorch_common.config import (
    cluster_node_count,
    normalize_gpu_name,
    resolve_node_thresholds,
    spec_problem,
    threshold_spec_problems,
    validate_sweep_selector,
)

UNITS = {"samples_per_sec": "samples/s", "step_time_p95_ms": "ms"}


class TestGpuName(unittest.TestCase):
    def test_normalizes_case_and_whitespace(self):
        self.assertEqual(normalize_gpu_name(" mi325x "), "MI325X")

    def test_rejects_an_unknown_gpu(self):
        with self.assertRaisesRegex(ValueError, "gpu_name must be one of"):
            normalize_gpu_name("H100")


class TestSweepSelector(unittest.TestCase):
    def test_rejects_duplicates(self):
        with self.assertRaisesRegex(ValueError, "duplicate"):
            validate_sweep_selector(["w1", "w1"], ["w1"])

    def test_accepts_selected_subset(self):
        validate_sweep_selector(["w1", "w2"], ["w1"])

    def test_rejects_an_unknown_selector(self):
        with self.assertRaisesRegex(ValueError, "unknown sweeps"):
            validate_sweep_selector(["w1"], ["w2"])

    def test_rejects_duplicate_labels_and_name_label_collisions(self):
        with self.assertRaisesRegex(ValueError, "duplicate training.sweeps labels"):
            validate_sweep_selector(["w1", "w2"], ["w1"], ["a", "a"])
        with self.assertRaisesRegex(ValueError, "must be distinct"):
            validate_sweep_selector(["w1", "w2"], ["w1"], ["w2", "b"])


class TestSpecProblems(unittest.TestCase):
    def test_a_complete_spec_has_no_problem(self):
        self.assertIsNone(spec_problem({"kind": "min", "value": 1}, UNITS))
        self.assertIsNone(spec_problem({"kind": "info"}, UNITS))

    def test_names_each_kind_of_problem(self):
        cases = (
            ({"value": 1}, "has no kind"),
            ({"kind": "min"}, "needs"),
            ({"kind": "minimum", "value": 1}, "unknown kind"),
            ({"kind": "min", "vaule": 1}, "unknown field"),
            ({"kind": "min", "value": "fast"}, "must be a number"),
            ({"kind": "min_ratio", "value": 1, "reference": "training.nope"}, "not a registered"),
            ({"kind": "min_ratio", "value": 1, "reference": ""}, "must be a metric name"),
            ("min", "must be an object"),
        )
        for spec, message in cases:
            with self.subTest(spec=spec):
                self.assertIn(message, spec_problem(spec, UNITS))

    def test_threshold_problems_cover_cells_and_metric_names(self):
        problems = threshold_spec_problems(
            {
                "bad-cell": [],
                "cell": {
                    "training.samples_per_sec": {"kind": "min"},
                    "training.unknown": {"kind": "info"},
                    "unprefixed": {"kind": "info"},
                    "training.step_time_p95_ms": {"kind": "max", "value": 10},
                },
            },
            UNITS,
        )
        self.assertEqual(len(problems), 4, problems)
        self.assertIn("bad-cell: must map metric names", problems[0])


class TestNodeThresholds(unittest.TestCase):
    SPEC = {"kind": "min", "by_nodes": {"2": {"value": 4000}, "4": {"value": 3500}}}

    def _resolve(self, spec, num_nodes):
        cell = resolve_node_thresholds({"cell": {"training.samples_per_sec": spec}}, num_nodes, UNITS)["cell"]
        return cell["training.samples_per_sec"]

    def test_picks_the_entry_for_the_node_count(self):
        self.assertEqual(self._resolve(self.SPEC, 2), {"kind": "min", "value": 4000})
        self.assertEqual(self._resolve(self.SPEC, 4), {"kind": "min", "value": 3500})

    def test_uncalibrated_node_count_is_record_only(self):
        self.assertEqual(self._resolve(self.SPEC, 5), {"kind": "info"})

    def test_uncalibrated_node_count_keeps_a_top_level_value(self):
        self.assertEqual(self._resolve({**self.SPEC, "value": 3000}, 5), {"kind": "min", "value": 3000})

    def test_plain_specs_and_non_dict_cells_pass_through(self):
        self.assertEqual(self._resolve({"kind": "max", "value": 1}, 4), {"kind": "max", "value": 1})
        self.assertEqual(resolve_node_thresholds({"cell": []}, 1, UNITS), {"cell": []})

    def test_rejects_malformed_by_nodes(self):
        with self.assertRaisesRegex(ValueError, "by_nodes"):
            self._resolve({"kind": "min", "by_nodes": {"two": {"value": 1}}}, 2)
        with self.assertRaisesRegex(ValueError, "by_nodes"):
            self._resolve({"kind": "min", "by_nodes": {"2": 4000}}, 2)

    def test_rejects_a_negative_tolerance_in_a_node_override(self):
        with self.assertRaisesRegex(ValueError, "tolerance_pct must not be negative"):
            self._resolve({"kind": "within", "by_nodes": {"2": {"value": 100, "tolerance_pct": -1}}}, 2)

    def test_rejects_node_counts_that_lookup_would_never_match(self):
        for key in ("02", "0", "-2", "2.0", " 2", "\u0662"):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "canonical node counts"):
                self._resolve({"kind": "min", "by_nodes": {key: {"value": 300}}}, 2)

    def test_a_configured_node_count_always_keeps_its_gate(self):
        resolved = self._resolve({"kind": "min", "by_nodes": {"2": {"value": 300}}}, 2)
        self.assertEqual(resolved, {"kind": "min", "value": 300})

    def test_listed_topology_with_a_typo_is_an_error_not_record_only(self):
        with self.assertRaisesRegex(ValueError, r"by_nodes\[2\].*unknown field"):
            self._resolve({"kind": "min", "by_nodes": {"2": {"vaule": 4000}}}, 2)

    def test_typo_in_an_unselected_topology_is_still_rejected(self):
        spec = {"kind": "min", "by_nodes": {"2": {"value": 1}, "4": {"vaule": 1}}}
        with self.assertRaisesRegex(ValueError, r"by_nodes\[4\]"):
            self._resolve(spec, 2)

    def test_a_misspelled_top_level_field_is_rejected_on_every_topology(self):
        spec = {"kind": "min", "vaule": 300, "by_nodes": {"2": {"value": 400}}}
        for nodes in (1, 2, 5):
            with self.subTest(nodes=nodes), self.assertRaisesRegex(ValueError, "unknown field"):
                self._resolve(spec, nodes)

    def test_a_bad_top_level_type_is_rejected_before_the_record_only_fallback(self):
        for spec in (
            {"kind": "minimum", "by_nodes": {"2": {"value": 400}}},
            {"kind": "min", "value": "fast", "by_nodes": {"2": {"value": 400}}},
        ):
            with self.subTest(spec=spec), self.assertRaises(ValueError):
                self._resolve(spec, 1)

    def test_a_valid_uncalibrated_topology_stays_record_only(self):
        self.assertEqual(self._resolve({"kind": "min", "by_nodes": {"2": {"value": 400}}}, 1), {"kind": "info"})


class TestClusterNodeCount(unittest.TestCase):
    def test_counts_nodes_and_defaults_to_one(self):
        self.assertEqual(cluster_node_count({"node_dict": {"a": {}, "b": {}}}), 2)
        self.assertEqual(cluster_node_count({}), 1)
        self.assertEqual(cluster_node_count(None), 1)


if __name__ == "__main__":
    unittest.main()
