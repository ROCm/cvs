"""Unit tests for the per-sweep, per-metric verdict panel wiring in _common.metric.

Each sweep's test_metric evaluates every registered metric and records a pass/
fail/skip verdict row (consumed by the collapsible benchmark-metrics panel),
failing the test as a whole only once, after every metric has been checked.
"""

import unittest
from types import SimpleNamespace

import pytest

from cvs.lib.report.benchmark_metric_registry import benchmark_metric_rows_for_nodeid
from cvs.lib.training.pytorch_vision.utils.metrics import GATED_METRICS, METRICS
from cvs.tests.training.pytorch_vision import _common

_SWEEP = "resnet50-bf16"
# What the code under test raises through pytest.fail and pytest.skip.
Failed = pytest.fail.Exception
Skipped = pytest.skip.Exception


def _request(nodeid):
    return SimpleNamespace(node=SimpleNamespace(nodeid=nodeid, stash=pytest.Stash()))


def _sweep(name=_SWEEP, ga=1):
    return SimpleNamespace(
        name=name,
        label="R50-BF16",
        data_mode="synthetic",
        model="resnet50",
        backend="torchvision",
        model_id="",
        pretrained=False,
        precision="BF16",
        image_size=224,
        batch_size=64,
        gradient_accumulation_steps=ga,
        rocal_device="gpu",
        augmentation="standard",
    )


def _variant(thresholds, enforce=True, sweeps=None, codecarbon_required=False):
    sweeps = sweeps or [_sweep()]
    return SimpleNamespace(
        thresholds={_SWEEP: thresholds},
        enforce_thresholds=enforce,
        sweep=lambda name: next(sweep for sweep in sweeps if sweep.name == name),
        cell_key=lambda name: name,
        training=SimpleNamespace(
            run_mode="perf",
            harness="native",
            task="classification",
            codecarbon=SimpleNamespace(enabled=True, required=codecarbon_required),
            gpus_per_node=8,
            enabled_sweeps=lambda: sweeps,
        ),
    )


def _gated_thresholds():
    return {f"training.{name}": {"kind": "min", "value": 1.0} for name in GATED_METRICS}


def _results(**overrides):
    actuals = {f"training.{name}": 10.0 for name in GATED_METRICS}
    actuals.update({f"training.{name}": value for name, value in overrides.items()})
    return {_SWEEP: {"host-a": actuals}}


def _lifecycle():
    return SimpleNamespace(failed=False, record=lambda *_args: None)


def _run(nodeid, variant, results, metric_rows=None):
    _common.metric(_SWEEP, variant, results, [] if metric_rows is None else metric_rows, _lifecycle(), _request(nodeid))


def _rows_by_metric(nodeid):
    return {row["metric"]: row for row in benchmark_metric_rows_for_nodeid(nodeid)}


class MetricVerdictTests(unittest.TestCase):
    def test_all_pass_records_one_verdict_per_metric(self):
        nodeid = "pytorch_vision_single.py::test_metric[pass-case]"
        _run(nodeid, _variant(_gated_thresholds()), _results())
        rows = _rows_by_metric(nodeid)
        self.assertEqual(len(rows), len(METRICS))
        for name in GATED_METRICS:
            self.assertEqual(rows[name]["status"], "pass")
            self.assertTrue(rows[name]["enforced"])
        self.assertEqual(rows["eval_loss"]["status"], "skip")

    def test_failure_is_aggregated_and_every_metric_recorded(self):
        nodeid = "pytorch_vision_single.py::test_metric[fail-case]"
        gated = sorted(GATED_METRICS)
        metric_rows = []
        with self.assertRaises(Failed):
            _run(nodeid, _variant(_gated_thresholds()), _results(**{gated[0]: 0.5}), metric_rows)
        rows = _rows_by_metric(nodeid)
        self.assertEqual(len(rows), len(METRICS))
        self.assertEqual(rows[gated[0]]["status"], "fail")
        self.assertEqual(rows[gated[1]]["status"], "pass")
        statuses = {row["metric"]: row["status"] for row in metric_rows}
        self.assertEqual(statuses[f"training.{gated[0]}"], "FAIL")
        self.assertEqual(statuses[f"training.{gated[1]}"], "PASS")

    def test_a_declared_metric_that_was_not_produced_fails_both_outputs_the_same_way(self):
        nodeid = "pytorch_vision_single.py::test_metric[declared-missing]"
        gated = sorted(GATED_METRICS)
        results = _results()
        del results[_SWEEP]["host-a"][f"training.{gated[0]}"]
        metric_rows = []
        with self.assertRaises(Failed):
            _run(nodeid, _variant(_gated_thresholds()), results, metric_rows)
        statuses = {row["metric"]: row["status"] for row in metric_rows}
        self.assertEqual(statuses[f"training.{gated[0]}"], "FAIL")
        self.assertEqual(_rows_by_metric(nodeid)[gated[0]]["status"], "fail")

    def test_a_gated_metric_without_a_spec_fails_instead_of_recording(self):
        nodeid = "pytorch_vision_single.py::test_metric[no-spec]"
        thresholds = _gated_thresholds()
        gated = sorted(GATED_METRICS)
        del thresholds[f"training.{gated[0]}"]
        metric_rows = []
        with self.assertRaises(Failed):
            _run(nodeid, _variant(thresholds), _results(), metric_rows)
        statuses = {row["metric"]: row["status"] for row in metric_rows}
        self.assertEqual(statuses[f"training.{gated[0]}"], "FAIL")
        self.assertEqual(_rows_by_metric(nodeid)[gated[0]]["status"], "fail")

    def test_missing_required_metric_fails(self):
        nodeid = "pytorch_vision_single.py::test_metric[missing-required]"
        gated = sorted(GATED_METRICS)
        results = _results()
        del results[_SWEEP]["host-a"][f"training.{gated[0]}"]
        with self.assertRaises(Failed):
            _run(nodeid, _variant(_gated_thresholds()), results)
        self.assertEqual(_rows_by_metric(nodeid)[gated[0]]["status"], "fail")

    def test_a_sweep_without_a_baseline_is_not_failed_for_the_comparison_it_cannot_make(self):
        nodeid = "pytorch_vision_single.py::test_metric[no-baseline]"
        ga = "training.gradient_accumulation_overhead_pct"
        thresholds = {**_gated_thresholds(), ga: {"kind": "info"}}
        results = _results()
        del results[_SWEEP]["host-a"][ga]
        _run(nodeid, _variant(thresholds, sweeps=[_sweep(ga=2)]), results)
        self.assertEqual(_rows_by_metric(nodeid)["gradient_accumulation_overhead_pct"]["status"], "skip")

    def test_a_sweep_with_a_baseline_must_produce_the_comparison(self):
        nodeid = "pytorch_vision_single.py::test_metric[baseline-no-value]"
        ga = "training.gradient_accumulation_overhead_pct"
        thresholds = {**_gated_thresholds(), ga: {"kind": "info"}}
        results = _results()
        del results[_SWEEP]["host-a"][ga]
        baseline = _sweep(name="baseline", ga=1)
        baseline.batch_size = 128
        with self.assertRaises(Failed):
            _run(nodeid, _variant(thresholds, sweeps=[_sweep(ga=2), baseline]), results)
        self.assertEqual(_rows_by_metric(nodeid)["gradient_accumulation_overhead_pct"]["status"], "fail")

    def test_an_optional_tracker_with_no_energy_reading_does_not_fail_the_sweep(self):
        nodeid = "pytorch_vision_single.py::test_metric[optional-energy]"
        _run(nodeid, _variant(_gated_thresholds()), _results())
        self.assertEqual(_rows_by_metric(nodeid)["energy_kwh"]["status"], "skip")

    def test_an_explicit_energy_gate_still_fails_without_a_reading(self):
        nodeid = "pytorch_vision_single.py::test_metric[energy-gate]"
        thresholds = {**_gated_thresholds(), "training.energy_kwh": {"kind": "max", "value": 5.0}}
        with self.assertRaises(Failed):
            _run(nodeid, _variant(thresholds), _results())
        self.assertEqual(_rows_by_metric(nodeid)["energy_kwh"]["status"], "fail")

    def test_a_required_tracker_fails_without_its_evidence(self):
        nodeid = "pytorch_vision_single.py::test_metric[required-energy]"
        with self.assertRaises(Failed):
            _run(nodeid, _variant(_gated_thresholds(), codecarbon_required=True), _results())
        self.assertEqual(_rows_by_metric(nodeid)["codecarbon_tracking_active"]["status"], "fail")

    def test_missing_declared_metric_fails(self):
        nodeid = "pytorch_vision_single.py::test_metric[missing-declared]"
        thresholds = {**_gated_thresholds(), "training.eval_loss": {"kind": "max", "value": 3.0}}
        with self.assertRaises(Failed):
            _run(nodeid, _variant(thresholds), _results())
        self.assertEqual(_rows_by_metric(nodeid)["eval_loss"]["status"], "fail")

    def test_gated_metric_without_threshold_fails_when_enforced(self):
        nodeid = "pytorch_vision_single.py::test_metric[no-threshold]"
        gated = sorted(GATED_METRICS)
        thresholds = _gated_thresholds()
        del thresholds[f"training.{gated[0]}"]
        with self.assertRaises(Failed):
            _run(nodeid, _variant(thresholds), _results())
        self.assertEqual(_rows_by_metric(nodeid)[gated[0]]["status"], "fail")

    def test_not_enforced_value_passes_non_gating(self):
        nodeid = "pytorch_vision_single.py::test_metric[record-case]"
        gated = sorted(GATED_METRICS)
        metric_rows = []
        _run(nodeid, _variant(_gated_thresholds(), enforce=False), _results(**{gated[0]: 0.5}), metric_rows)
        row = _rows_by_metric(nodeid)[gated[0]]
        self.assertEqual(row["status"], "pass")
        self.assertFalse(row["enforced"])
        self.assertTrue(all(entry["status"] == "RECORD" for entry in metric_rows))

    def test_info_spec_passes_non_gating(self):
        nodeid = "pytorch_vision_single.py::test_metric[info-case]"
        gated = sorted(GATED_METRICS)
        thresholds = {**_gated_thresholds(), f"training.{gated[0]}": {"kind": "info", "value": 99.0}}
        _run(nodeid, _variant(thresholds), _results())
        row = _rows_by_metric(nodeid)[gated[0]]
        self.assertEqual(row["status"], "pass")
        self.assertFalse(row["enforced"])

    def test_checkpoint_loss_delta_gate_is_the_only_tolerance(self):
        gated = {**_gated_thresholds(), "training.checkpoint_loss_delta": {"kind": "max", "value": 0.01}}
        for delta, passes in ((0.0, True), (0.01, True), (0.0100001, False)):
            nodeid = f"pytorch_vision_single.py::test_metric[delta-{delta}]"
            with self.subTest(delta=delta):
                results = _results(checkpoint_loss_delta=delta)
                if passes:
                    _run(nodeid, _variant(gated), results)
                else:
                    with self.assertRaises(Failed):
                        _run(nodeid, _variant(gated), results)
                self.assertEqual(
                    _rows_by_metric(nodeid)["checkpoint_loss_delta"]["status"], "pass" if passes else "fail"
                )

    def test_skips_when_no_results(self):
        with self.assertRaises(Skipped):
            _run("x::test_metric[s]", _variant({}), {})


class ConvergenceEvidenceTests(unittest.TestCase):
    EVIDENCE = {"training.steps_to_target": 50.0, "training.time_to_target_seconds": 9.0}

    def test_the_convergence_stage_fails_on_the_aggregate_of_a_mixed_run(self):
        merged = _common._aggregate_repeats([{"h1": {"m": 1.0, **self.EVIDENCE}}, {"h1": {"m": 3.0}}])
        variant = SimpleNamespace(training=SimpleNamespace(convergence=SimpleNamespace(enabled=True)))
        with self.assertRaises(Failed) as raised:
            _common.convergence("a", variant, {"a": merged})
        self.assertIn("convergence target was not reached", str(raised.exception))

    def test_the_convergence_stage_passes_when_every_repeat_converged(self):
        merged = _common._aggregate_repeats([{"h1": {"m": 1.0, **self.EVIDENCE}}, {"h1": {"m": 3.0, **self.EVIDENCE}}])
        variant = SimpleNamespace(training=SimpleNamespace(convergence=SimpleNamespace(enabled=True)))
        _common.convergence("a", variant, {"a": merged})


if __name__ == "__main__":
    unittest.main()
