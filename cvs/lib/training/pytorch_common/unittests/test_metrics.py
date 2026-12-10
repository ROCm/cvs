import unittest

from cvs.lib.training.pytorch_common.metrics import (
    codecarbon_tracking_active,
    compute_scaling_efficiency,
    namespaced_metrics,
    parse_codecarbon_metrics,
    record_metrics,
    throughput_overhead_pct,
    tier_specs,
)

REQUIRED = (("rate", "items/s"), ("state_match", "bool"))
OPTIONAL = (("eval_loss", "-"), ("energy_kwh", "kWh"))
TRACKER = frozenset({"energy_kwh"})
PAYLOAD = {
    "version": "3.2.4",
    "tracker": "amdsmi",
    "gpu_count": 8,
    "active": True,
    "emissions_kg_co2eq": 0.25,
    "energy_kwh": 1.5,
}


class TestNamespacedMetrics(unittest.TestCase):
    def parse(self, **metrics):
        return namespaced_metrics({"metrics": metrics}, REQUIRED, OPTIONAL, TRACKER, "demo")

    def test_namespaces_required_and_present_optional_metrics(self):
        self.assertEqual(
            self.parse(rate="2", state_match=1, eval_loss=0.5),
            {"training.rate": 2.0, "training.state_match": 1.0, "training.eval_loss": 0.5},
        )

    def test_absent_or_null_optional_metrics_are_skipped(self):
        self.assertNotIn("training.eval_loss", self.parse(rate=2, state_match=1, eval_loss=None))

    def test_tracker_owned_readings_are_discarded(self):
        self.assertNotIn("training.energy_kwh", self.parse(rate=2, state_match=1, energy_kwh=9.0))

    def test_rejects_missing_metrics_object_and_missing_metrics(self):
        with self.assertRaisesRegex(ValueError, "demo result artifact is missing a metrics object"):
            namespaced_metrics({}, REQUIRED, OPTIONAL, TRACKER, "demo")
        with self.assertRaisesRegex(ValueError, r"missing metrics: \['state_match'\]"):
            self.parse(rate=2)

    def test_rejects_non_numeric_non_finite_and_non_boolean_values(self):
        for bad in ({"rate": "fast"}, {"rate": float("nan")}, {"state_match": 0.5}, {"eval_loss": "x"}):
            metrics = {"rate": 2, "state_match": 1, **bad}
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "demo metric"):
                self.parse(**metrics)


class TestThroughputOverhead(unittest.TestCase):
    def test_uses_time_per_item(self):
        self.assertAlmostEqual(throughput_overhead_pct(1000.0, 800.0), 25.0)
        self.assertAlmostEqual(throughput_overhead_pct(1000.0, 1250.0), -20.0)

    def test_rejects_bad_inputs(self):
        with self.assertRaisesRegex(ValueError, "candidate"):
            throughput_overhead_pct(1000.0, 0.0)
        with self.assertRaisesRegex(ValueError, "baseline"):
            throughput_overhead_pct(float("inf"), 1.0)


class TestCodecarbon(unittest.TestCase):
    def test_detection_and_parsing(self):
        self.assertTrue(codecarbon_tracking_active(PAYLOAD, 8))
        self.assertFalse(codecarbon_tracking_active(PAYLOAD, 16))
        self.assertEqual(
            parse_codecarbon_metrics(PAYLOAD, 8),
            {"training.codecarbon_tracking_active": 1.0, "training.energy_kwh": 1.5},
        )

    def test_never_maps_unavailable_to_zero(self):
        with self.assertRaisesRegex(ValueError, "no AMDSMI"):
            parse_codecarbon_metrics({"active": False, "reason": "no AMDSMI"}, 8)

    def test_rejects_invalid_emissions_and_energy(self):
        for field, value in (("emissions_kg_co2eq", -1.0), ("emissions_kg_co2eq", float("nan")), ("energy_kwh", 0.0)):
            with self.subTest(field=field, value=value), self.assertRaisesRegex(ValueError, "invalid CodeCarbon"):
                parse_codecarbon_metrics({**PAYLOAD, field: value}, 8)


class TestScalingEfficiency(unittest.TestCase):
    """efficiency % = throughput_N / ((N/ref_N) * throughput_ref)."""

    def test_linear_sublinear_and_superlinear(self):
        self.assertAlmostEqual(compute_scaling_efficiency(20000.0, 2, 10000.0, 1), 100.0)
        self.assertAlmostEqual(compute_scaling_efficiency(18000.0, 2, 10000.0, 1), 90.0)
        self.assertAlmostEqual(compute_scaling_efficiency(21000.0, 2, 10000.0, 1), 105.0)

    def test_honours_a_multi_node_reference(self):
        """A 2-node reference scaled to 4 nodes must not be treated as 1-node."""
        self.assertAlmostEqual(compute_scaling_efficiency(40000.0, 4, 20000.0, 2), 100.0)

    def test_missing_or_uncalibrated_inputs_are_record_only(self):
        for args in ((20000.0, 2, 0.0, 1), (None, 2, 10000.0, 1), (20000.0, 0, 10000.0, 1), (20000.0, 2, 10000.0, 0)):
            with self.subTest(args=args):
                self.assertIsNone(compute_scaling_efficiency(*args))


class TestTierSpecs(unittest.TestCase):
    METRICS = (("rate", "items/s"), ("loss", "-"), ("note", "-"))
    TIERS = {"throughput": ("rate",), "convergence": ("loss",)}

    def test_record_holds_untiered_metrics(self):
        self.assertEqual(record_metrics(self.METRICS, self.TIERS), ("note",))

    def test_info_specs_and_missing_cells_gate_nothing(self):
        cell = {"training.rate": {"kind": "min", "value": 1}, "training.loss": {"kind": "info"}}
        record = record_metrics(self.METRICS, self.TIERS)
        self.assertEqual(tier_specs(cell, "throughput", self.TIERS, record), {"training.rate": cell["training.rate"]})
        self.assertEqual(tier_specs(cell, "convergence", self.TIERS, record), {})
        self.assertEqual(tier_specs(None, "record", self.TIERS, record), {})


if __name__ == "__main__":
    unittest.main()
