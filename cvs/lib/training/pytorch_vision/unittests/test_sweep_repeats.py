"""Tests for repeated-sweep scheduling and aggregation.

Sweeps read the same shards back to back, so position in the run decides page
cache warmth and can move a loader-bound sweep by ~2x. These cover the
aggregation that keeps that out of cross-sweep comparisons.
"""

import importlib.util
import random
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from cvs.lib.training.pytorch_vision.utils.metrics import required_metrics_for_run

_COMMON = Path(__file__).resolve().parents[4] / "tests" / "training" / "pytorch_vision" / "_common.py"


def _load_common():
    """Import _common.py as the suite does, with its real dependencies.

    Nothing is stubbed into ``sys.modules``: other tests in the process import the same
    modules, so a placeholder ``pytest`` would change their behaviour depending on which
    test module happened to load first. An import failure is a real failure, not a skip.
    """
    spec = importlib.util.spec_from_file_location("_vision_common", _COMMON)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_common = _load_common()


class TestAggregateRepeats(unittest.TestCase):
    def test_median_ignores_the_outlier_a_warm_cache_produces(self):
        repeats = [
            {"h1": {"training.images_per_sec": 18000.0}},
            {"h1": {"training.images_per_sec": 19000.0}},
            {"h1": {"training.images_per_sec": 34000.0}},
        ]
        merged = _common._aggregate_repeats(repeats)
        self.assertEqual(merged["h1"]["training.images_per_sec"], 19000.0)

    def test_every_host_is_aggregated_independently(self):
        repeats = [
            {"h1": {"m": 10.0}, "h2": {"m": 100.0}},
            {"h1": {"m": 20.0}, "h2": {"m": 200.0}},
            {"h1": {"m": 30.0}, "h2": {"m": 300.0}},
        ]
        merged = _common._aggregate_repeats(repeats)
        self.assertEqual(merged["h1"]["m"], 20.0)
        self.assertEqual(merged["h2"]["m"], 200.0)

    def test_convergence_evidence_is_dropped_unless_every_repeat_has_it(self):
        evidence = {"training.steps_to_target": 50.0, "training.time_to_target_seconds": 9.0}
        merged = _common._aggregate_repeats([{"h1": {"m": 1.0, **evidence}}, {"h1": {"m": 3.0}}])
        self.assertEqual(merged["h1"], {"m": 2.0})
        merged = _common._aggregate_repeats([{"h1": {"m": 1.0, **evidence}}, {"h1": {"m": 3.0, **evidence}}])
        self.assertEqual(merged["h1"]["training.steps_to_target"], 50.0)

    def test_non_numeric_metrics_survive_aggregation(self):
        repeats = [{"h1": {"note": "ok", "n": 1.0}}, {"h1": {"note": "ok", "n": 3.0}}]
        merged = _common._aggregate_repeats(repeats)
        self.assertEqual(merged["h1"]["note"], "ok")
        self.assertEqual(merged["h1"]["n"], 2.0)

    def test_a_host_missing_from_one_repeat_still_aggregates(self):
        repeats = [{"h1": {"m": 10.0}}, {}, {"h1": {"m": 20.0}}]
        merged = _common._aggregate_repeats(repeats)
        self.assertEqual(merged["h1"]["m"], 15.0)

    def test_one_failed_checkpoint_round_trip_fails_the_sweep(self):
        repeats = [
            {"h1": {"training.checkpoint_state_match": 1.0, "training.loss_decreased": 1.0}},
            {"h1": {"training.checkpoint_state_match": 1.0, "training.loss_decreased": 1.0}},
            {"h1": {"training.checkpoint_state_match": 0.0, "training.loss_decreased": 0.0}},
        ]
        merged = _common._aggregate_repeats(repeats)
        self.assertEqual(merged["h1"]["training.checkpoint_state_match"], 0.0)
        self.assertEqual(merged["h1"]["training.loss_decreased"], 0.0)

    def test_memory_and_resume_deltas_report_the_worst_repeat(self):
        repeats = [
            {"h1": {"training.peak_memory_used_gb": 100.0, "training.checkpoint_loss_delta": 0.0}},
            {"h1": {"training.peak_memory_used_gb": 300.0, "training.checkpoint_loss_delta": 0.5}},
            {"h1": {"training.peak_memory_used_gb": 200.0, "training.checkpoint_loss_delta": 0.0}},
        ]
        merged = _common._aggregate_repeats(repeats)
        self.assertEqual(merged["h1"]["training.peak_memory_used_gb"], 300.0)
        self.assertEqual(merged["h1"]["training.checkpoint_loss_delta"], 0.5)


def _sweep(name):
    return SimpleNamespace(
        name=name,
        model="m",
        model_id="",
        pretrained=False,
        backend="ddp",
        precision="bf16",
        image_size=224,
        batch_size=8,
        gradient_accumulation_steps=2,
        data_mode="synthetic",
        rocal_device="gpu",
        augmentation="standard",
    )


def _by_name(sweeps):
    def lookup(ref):
        return next(sweep for sweep in sweeps if ref in (sweep.name, getattr(sweep, "label", sweep.name)))

    return lookup


def _training(sweeps, repeats, convergence=False, codecarbon_required=False, harness="native", task="classification"):
    return SimpleNamespace(
        harness=harness,
        task=task,
        enabled_sweeps=lambda: sweeps,
        sweep_repeats=repeats,
        sweep_order_seed=2026,
        gpus_per_node=8,
        convergence=SimpleNamespace(enabled=convergence),
        run_mode="smoke",
        codecarbon=SimpleNamespace(required=codecarbon_required),
    )


def _variant(names, repeats, convergence=False, thresholds=None, codecarbon_required=False):
    sweeps = [_sweep(name) for name in names]
    return SimpleNamespace(
        training=_training(sweeps, repeats, convergence, codecarbon_required),
        thresholds=thresholds or {},
        sweep=_by_name(sweeps),
    )


def _complete_readings(variant, sweep_name):
    """Every raw reading one run of this sweep must report, as the run reports them."""
    training = variant.training
    names = required_metrics_for_run(
        training.run_mode,
        variant.sweep(sweep_name).data_mode,
        harness=training.harness,
        task=training.task,
        codecarbon_required=training.codecarbon.required,
        comparisons=_common._comparisons_for(variant, sweep_name),
    )
    return {f"training.{name}": 1.0 for name in names if f"training.{name}" not in _common._DERIVED_READINGS}


class TestRepeatSchedule(unittest.TestCase):
    def _run(
        self,
        outcomes,
        names=("a", "b", "c"),
        repeats=3,
        seeded=False,
        convergence=False,
        evidence=None,
        added_metrics=None,
        thresholds=None,
    ):
        calls = []

        def fake_run(_orch, run_variant, name):
            calls.append(name)
            outcome = outcomes.get(name, {}).get(calls.count(name))
            if isinstance(outcome, Exception):
                raise outcome
            job = SimpleNamespace(loss_series=[(1, 1.0)], grad_norm_series=[], startup_retries_used=0)
            metrics = {**_complete_readings(run_variant, name), "training.images_per_sec": 100.0}
            if evidence is None or evidence(calls.count(name)):
                metrics.update({"training.steps_to_target": 50.0, "training.time_to_target_seconds": 9.0})
            if added_metrics is not None:
                metrics.update(added_metrics(name, calls.count(name)))
            return job, {"h1": metrics}, outcome or []

        results, losses, failures = {}, {}, {}
        grad_norms = {}
        if seeded:
            for name in names:
                results[name] = {"h1": {"training.images_per_sec": 1.0}}
                losses[name] = [(1, 9.0)]
                grad_norms[name] = [(1, 9.0)]
        with mock.patch.object(_common, "_run_sweep_once", side_effect=fake_run):
            lifecycle = SimpleNamespace(sweep_failures=failures, grad_norm_series=grad_norms)
            _common._execute_sweeps_with_repeats(
                None, _variant(names, repeats, convergence, thresholds), results, losses, lifecycle
            )
        self.series = (losses, grad_norms)
        return calls, results, failures

    def test_a_converged_repeat_cannot_mask_an_unconverged_one(self):
        calls, results, failures = self._run(
            {}, names=("a",), repeats=3, convergence=True, evidence=lambda repeat: repeat != 2
        )
        self.assertEqual(failures, {"a": "round 2: configured convergence target was not reached"})
        merged = results["a"]["h1"]
        self.assertNotIn("training.steps_to_target", merged)
        self.assertNotIn("training.time_to_target_seconds", merged)

    def test_every_repeat_converging_keeps_the_evidence(self):
        _calls, results, failures = self._run({}, names=("a",), repeats=2, convergence=True)
        self.assertEqual(failures, {})
        self.assertEqual(results["a"]["h1"]["training.steps_to_target"], 50.0)

    def test_convergence_evidence_is_not_required_when_no_target_is_configured(self):
        _calls, _results, failures = self._run({}, names=("a",), repeats=2, evidence=lambda repeat: False)
        self.assertEqual(failures, {})

    def test_a_sweep_that_raises_is_recorded_and_not_rerun(self):
        calls, results, failures = self._run({"b": {2: RuntimeError("rank died")}})
        self.assertEqual(calls.count("b"), 2)
        self.assertEqual(calls.count("a"), 3)
        self.assertEqual(calls.count("c"), 3)
        self.assertIn("rank died", failures["b"])
        self.assertNotIn("b", results)
        self.assertEqual(set(results), {"a", "c"})

    def test_a_failed_repeat_discards_the_numbers_a_smoke_run_published(self):
        calls, results, failures = self._run({"b": {2: RuntimeError("rank died")}}, seeded=True)
        losses, grad_norms = self.series
        self.assertNotIn("b", results)
        self.assertNotIn("b", losses)
        self.assertNotIn("b", grad_norms)
        self.assertEqual(results["a"]["h1"]["training.images_per_sec"], 100.0)
        self.assertEqual(losses["a"], [(1, 1.0)])

    def test_dmesg_errors_fail_the_sweep_but_keep_its_results(self):
        calls, results, failures = self._run({"a": {1: ["MCE on gpu 3"]}})
        self.assertEqual(calls.count("a"), 3)
        self.assertIn("MCE on gpu 3", failures["a"])
        self.assertIn("a", results)


class TestGatedReadings(unittest.TestCase):
    """Every explicitly gated reading must come from every repeat, or the sweep fails."""

    GATE = {"training.images_per_sec": {"min": 1.0}, "training.energy_kwh": {"min": 0.0}}

    def test_a_gated_reading_missing_from_one_repeat_fails_the_sweep(self):
        test = TestRepeatSchedule()
        _calls, results, failures = test._run(
            {},
            names=("a",),
            repeats=2,
            added_metrics=lambda _name, repeat: {"training.energy_kwh": 1.0} if repeat == 1 else {},
            thresholds={"a": self.GATE},
        )
        self.assertEqual(failures, {"a": "round 2: missing required readings ['training.energy_kwh']"})
        self.assertNotIn("a", results)

    def test_a_reading_every_repeat_reports_passes(self):
        _calls, results, failures = TestRepeatSchedule()._run(
            {},
            names=("a",),
            repeats=2,
            added_metrics=lambda _name, _repeat: {"training.energy_kwh": 1.0},
            thresholds={"a": self.GATE},
        )
        self.assertEqual(failures, {})
        self.assertEqual(results["a"]["h1"]["training.energy_kwh"], 1.0)

    def test_record_only_readings_stay_optional(self):
        thresholds = {"a": {"training.energy_kwh": {"kind": "info"}}}
        _calls, _results, failures = TestRepeatSchedule()._run({}, names=("a",), repeats=2, thresholds=thresholds)
        self.assertEqual(failures, {})

    def test_a_host_that_does_not_report_a_reading_is_not_a_failure(self):
        """Rank zero alone measures energy; a reading any host reports is present."""
        thresholds = {"a": {"training.energy_kwh": {"min": 0.0}}}
        self.assertEqual(
            _common._missing_gated_readings(
                _variant(["a"], 1, thresholds=thresholds), "a", {"h0": {"training.energy_kwh": 1.0}, "h1": {}}
            ),
            [],
        )
        self.assertEqual(
            _common._missing_gated_readings(_variant(["a"], 1, thresholds=thresholds), "a", {"h0": {}, "h1": {}}),
            ["training.energy_kwh"],
        )


def _rocal_sweep(name, rocal_device, augmentation, batch_size):
    sweep = _sweep(name)
    sweep.data_mode = "rocal"
    sweep.rocal_device = rocal_device
    sweep.augmentation = augmentation
    sweep.batch_size = batch_size
    return sweep


class TestTaskRepeats(unittest.TestCase):
    """Per-repeat completeness follows the configured harness and task, not classification."""

    def _missing(self, harness, task, readings):
        sweep = _sweep("cell")
        sweep.data_mode = "dataset"
        variant = SimpleNamespace(
            training=_training([sweep], 2, harness=harness, task=task), thresholds={}, sweep=_by_name([sweep])
        )
        return _common._missing_required_readings(variant, "cell", {"h1": readings})

    def test_each_task_requires_its_own_quality_readings(self):
        cases = {
            "detection": ("training.map_50_95_pct", "training.top1_accuracy_pct"),
            "segmentation": ("training.miou_pct", "training.top1_accuracy_pct"),
            "vlm_sft": ("training.vlm_benchmark_score_pct", "training.data_loader_images_per_sec"),
        }
        for task, (own, foreign) in cases.items():
            with self.subTest(task=task):
                missing = self._missing("task", task, {})
                self.assertIn(own, missing)
                self.assertNotIn(foreign, missing)
                self.assertNotIn("training.checkpoint_loss_delta", missing)
        self.assertIn("training.tokens_per_sec", self._missing("task", "vlm_sft", {}))

    def test_a_task_repeat_with_its_readings_is_complete(self):
        sweep = _sweep("cell")
        sweep.data_mode = "dataset"
        variant = SimpleNamespace(
            training=_training([sweep], 2, harness="task", task="segmentation"), thresholds={}, sweep=_by_name([sweep])
        )
        self.assertEqual(self._missing("task", "segmentation", _complete_readings(variant, "cell")), [])

    def test_hosts_that_disagree_fail_instead_of_gating_the_first(self):
        same = {"training.images_per_sec": 1.0}
        self.assertEqual(_common._sweep_actuals("cell", {"h0": same, "h1": dict(same)}), ("h0", same))
        with self.assertRaisesRegex(RuntimeError, r"cell: hosts \['h1'\] report different readings from h0"):
            _common._sweep_actuals("cell", {"h0": same, "h1": {"training.images_per_sec": 2.0}})

    def test_convergence_evidence_must_come_from_every_host(self):
        evidence = {"training.steps_to_target": 3, "training.time_to_target_seconds": 1.0}
        self.assertFalse(_common._missing_convergence_evidence({"h0": evidence, "h1": evidence}))
        self.assertTrue(_common._missing_convergence_evidence({"h0": evidence, "h1": {}}))


class TestDerivedGates(unittest.TestCase):
    """A gate on a reading computed from two sweeps is judged once both have run."""

    LOADER_RATE = {"gpu": 100.0, "cpu": 80.0}

    def _schedule(self, thresholds, sweeps, omit=None, codecarbon_required=False):
        by_name = {sweep.name: sweep for sweep in sweeps}
        calls = []

        def fake_run(_orch, run_variant, name):
            calls.append(name)
            job = SimpleNamespace(loss_series=[(1, 1.0)], grad_norm_series=[], startup_retries_used=0)
            readings = _complete_readings(run_variant, name)
            readings["training.data_loader_images_per_sec"] = self.LOADER_RATE[by_name[name].rocal_device]
            for dropped in omit(name, calls.count(name)) if omit else ():
                del readings[dropped]
            return job, {"h1": readings}, []

        variant = SimpleNamespace(
            training=_training(sweeps, 2, codecarbon_required=codecarbon_required),
            thresholds=thresholds,
            sweep=_by_name(sweeps),
        )
        results, failures = {}, {}
        with mock.patch.object(_common, "_run_sweep_once", side_effect=fake_run):
            lifecycle = SimpleNamespace(sweep_failures=failures, grad_norm_series={})
            _common._execute_sweeps_with_repeats(None, variant, results, {}, lifecycle)
        return results, failures

    def test_a_cpu_overhead_gate_passes_for_a_valid_gpu_cpu_pair(self):
        thresholds = {"cpu": {"training.rocal_cpu_overhead_pct": {"kind": "max", "value": 30.0}}}
        sweeps = [_rocal_sweep("gpu", "gpu", "standard", 8), _rocal_sweep("cpu", "cpu", "standard", 8)]
        results, failures = self._schedule(thresholds, sweeps)
        self.assertEqual(failures, {})
        self.assertEqual(results["cpu"]["h1"]["training.rocal_cpu_overhead_pct"], 25.0)

    def test_a_raw_gated_reading_is_still_required_alongside_a_derived_one(self):
        thresholds = {
            "cpu": {
                "training.rocal_cpu_overhead_pct": {"kind": "max", "value": 30.0},
                "training.energy_kwh": {"min": 0.0},
            }
        }
        sweeps = [_rocal_sweep("gpu", "gpu", "standard", 8), _rocal_sweep("cpu", "cpu", "standard", 8)]
        _results, failures = self._schedule(thresholds, sweeps)
        self.assertEqual(failures, {"cpu": "round 1: missing required readings ['training.energy_kwh']"})

    def test_a_repeat_that_drops_required_raw_metrics_fails_its_round(self):
        """The raw readings the metric stage requires must come from every repeat, gated or not."""
        thresholds = {"cpu": {"training.rocal_cpu_overhead_pct": {"kind": "max", "value": 30.0}}}
        sweeps = [_rocal_sweep("gpu", "gpu", "standard", 8), _rocal_sweep("cpu", "cpu", "standard", 8)]
        dropped = ("training.data_loader_images_per_sec", "training.eval_loss")
        results, failures = self._schedule(
            thresholds, sweeps, omit=lambda name, call: dropped if (name, call) == ("cpu", 2) else ()
        )
        self.assertEqual(
            failures,
            {"cpu": "round 2: missing required readings ['training.data_loader_images_per_sec', 'training.eval_loss']"},
        )
        self.assertNotIn("cpu", results)
        self.assertIn("gpu", results)

    def test_the_raw_readings_are_required_even_when_nothing_is_gated(self):
        sweeps = [_rocal_sweep("gpu", "gpu", "standard", 8)]
        _results, failures = self._schedule(
            {}, sweeps, omit=lambda _name, call: ("training.eval_loss",) if call == 1 else ()
        )
        self.assertEqual(failures, {"gpu": "round 1: missing required readings ['training.eval_loss']"})

    def test_energy_is_required_per_repeat_when_codecarbon_is_required(self):
        sweeps = [_rocal_sweep("gpu", "gpu", "standard", 8)]
        _results, failures = self._schedule(
            {}, sweeps, codecarbon_required=True, omit=lambda _name, call: ("training.energy_kwh",) if call == 2 else ()
        )
        self.assertEqual(failures, {"gpu": "round 2: missing required readings ['training.energy_kwh']"})

    def test_a_derived_reading_is_not_a_per_run_reading(self):
        thresholds = {"cpu": {"training.rocal_cpu_overhead_pct": {"kind": "max", "value": 30.0}}}
        self.assertEqual(
            _common._missing_gated_readings(
                _variant(["cpu"], 1, thresholds=thresholds), "cpu", {"h1": {"training.images_per_sec": 1.0}}
            ),
            [],
        )
        variant = _variant(["cpu"], 1, thresholds=thresholds)
        self.assertEqual(
            _common._missing_required_readings(variant, "cpu", {"h1": _complete_readings(variant, "cpu")}), []
        )


class TestRocalOverheadBaselines(unittest.TestCase):
    def test_a_missing_throughput_reading_does_not_stop_the_peers(self):
        """One sweep lacks its throughput reading; the other pipeline group is still judged."""
        sweeps = [
            _rocal_sweep("base", "gpu", "standard", 8),
            _rocal_sweep("heavy", "gpu", "heavy", 8),
            _rocal_sweep("cpu", "cpu", "standard", 8),
            _rocal_sweep("base2", "gpu", "standard", 16),
            _rocal_sweep("cpu2", "cpu", "standard", 16),
        ]
        variant = SimpleNamespace(training=SimpleNamespace(enabled_sweeps=lambda: sweeps))
        results = {
            "base": {"h1": {}},
            "heavy": {"h1": {"training.data_loader_images_per_sec": 100.0}},
            "cpu": {"h1": {"training.data_loader_images_per_sec": 90.0}},
            "base2": {"h1": {"training.data_loader_images_per_sec": 200.0}},
            "cpu2": {"h1": {"training.data_loader_images_per_sec": 180.0}},
        }
        _common._refresh_pipeline_overheads(variant, results)
        self.assertNotIn("training.augmentation_overhead_pct", results["heavy"]["h1"])
        self.assertNotIn("training.rocal_cpu_overhead_pct", results["cpu"]["h1"])
        self.assertIn("training.rocal_cpu_overhead_pct", results["cpu2"]["h1"])


class TestRoundOrdering(unittest.TestCase):
    """Each sweep must take a different position across rounds; repeating a
    sweep consecutively would leave it in the same cache state every time."""

    def test_shuffling_gives_sweeps_different_positions(self):
        names = ["a", "b", "c", "d", "e"]
        rng = random.Random(2026)  # nosec B311 # sampling and shuffling, not security
        positions = {name: set() for name in names}
        for _round in range(8):
            order = list(names)
            rng.shuffle(order)
            for index, name in enumerate(order):
                positions[name].add(index)
        for name in names:
            self.assertGreater(len(positions[name]), 1, f"{name} never moved position")

    def test_the_seed_makes_the_schedule_reproducible(self):
        def schedule(seed):
            rng = random.Random(seed)  # nosec B311 # sampling and shuffling, not security
            out = []
            for _round in range(4):
                order = ["a", "b", "c"]
                rng.shuffle(order)
                out.append(tuple(order))
            return out

        self.assertEqual(schedule(2026), schedule(2026))


if __name__ == "__main__":
    unittest.main()
