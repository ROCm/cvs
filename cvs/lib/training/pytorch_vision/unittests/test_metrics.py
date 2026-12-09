import unittest

from cvs.lib.training.pytorch_vision.utils.metrics import (
    compute_scaling_efficiency,
    ARTIFACT_METRICS,
    codecarbon_tracking_active,
    gradient_accumulation_overhead_pct,
    loss_decreased,
    parse_codecarbon_metrics,
    required_metrics_for_run,
    series_relative_delta_pct,
    throughput_overhead_pct,
    tier_metric_specs,
    to_training_metrics,
    unproducible_metrics,
)

NATIVE = {"harness": "native", "task": "classification"}


class TestTrainingMetrics(unittest.TestCase):
    def setUp(self):
        self.raw = {
            "metrics": {
                name: 1.0 if unit == "bool" else index + 1.5 for index, (name, unit) in enumerate(ARTIFACT_METRICS)
            }
        }

    def test_namespaces_all_metrics(self):
        actual = to_training_metrics(self.raw)
        self.assertEqual(len(actual), len(ARTIFACT_METRICS))
        self.assertEqual(actual["training.images_per_sec"], 1.5)

    def test_rejects_missing_metric(self):
        self.raw["metrics"].pop("final_loss")
        with self.assertRaisesRegex(ValueError, "final_loss"):
            to_training_metrics(self.raw)

    def test_rejects_non_numeric_metric(self):
        self.raw["metrics"]["images_per_sec"] = "fast"
        with self.assertRaisesRegex(ValueError, "not numeric"):
            to_training_metrics(self.raw)

    def test_rejects_non_finite_metric(self):
        self.raw["metrics"]["images_per_sec"] = float("nan")
        with self.assertRaisesRegex(ValueError, "not finite"):
            to_training_metrics(self.raw)

    def test_rejects_missing_metrics_object(self):
        with self.assertRaisesRegex(ValueError, "metrics object"):
            to_training_metrics({})

    def test_evidence_metrics_that_are_absent_or_null_are_left_to_the_required_check(self):
        for name in ("eval_completed", "eval_sample_count", "codecarbon_tracking_active"):
            for label, setup in (
                ("absent", lambda metrics, name=name: metrics.pop(name, None)),
                ("null", lambda metrics, name=name: metrics.__setitem__(name, None)),
            ):
                with self.subTest(metric=name, value=label):
                    raw = {"metrics": dict(self.raw["metrics"])}
                    setup(raw["metrics"])
                    self.assertNotIn(f"training.{name}", to_training_metrics(raw))

    def test_evidence_metrics_of_zero_are_rejected(self):
        messages = {
            "eval_completed": "did not complete",
            "eval_sample_count": "must be positive",
        }
        for name, message in messages.items():
            with self.subTest(metric=name):
                raw = {"metrics": {**self.raw["metrics"], name: 0}}
                with self.assertRaisesRegex(ValueError, message):
                    to_training_metrics(raw)

    def test_checkpoint_state_match_must_be_a_boolean_verdict(self):
        for value in (2, -1, 0.5):
            with self.subTest(value=value):
                raw = {"metrics": {**self.raw["metrics"], "checkpoint_state_match": value}}
                with self.assertRaisesRegex(ValueError, "must be 0 or 1"):
                    to_training_metrics(raw)
        for value in (0, 1):
            with self.subTest(value=value):
                raw = {"metrics": {**self.raw["metrics"], "checkpoint_state_match": value}}
                self.assertEqual(to_training_metrics(raw)["training.checkpoint_state_match"], float(value))

    def test_flat_tracker_readings_are_discarded_without_a_validated_payload(self):
        # An inactive tracker must not leave a flat energy figure behind for a gate to read.
        raw = {
            "metrics": {
                **self.raw["metrics"],
                "energy_kwh": 1.5,
                "images_per_kwh": 3.0,
                "codecarbon_tracking_active": 0,
            }
        }
        out = to_training_metrics(raw)
        for name in ("energy_kwh", "images_per_kwh", "codecarbon_tracking_active"):
            self.assertNotIn(f"training.{name}", out)

    def test_rejects_incomplete_evaluation_evidence(self):
        self.raw["metrics"]["eval_completed"] = 0
        self.raw["metrics"]["eval_sample_count"] = 0
        with self.assertRaisesRegex(ValueError, "did not complete"):
            to_training_metrics(self.raw)

    def test_gradient_accumulation_overhead(self):
        self.assertAlmostEqual(gradient_accumulation_overhead_pct(80.0, 88.0), 10.0)

    def test_gradient_accumulation_overhead_rejects_bad_baseline(self):
        with self.assertRaisesRegex(ValueError, "baseline"):
            gradient_accumulation_overhead_pct(0.0, 88.0)

    def test_series_delta_averages_shared_steps(self):
        reference = [(1, 10.0), (2, 8.0), (3, 5.0)]
        candidate = [(2, 8.8), (3, 4.5), (4, 1.0)]
        self.assertAlmostEqual(series_relative_delta_pct(reference, candidate), 10.0)

    def test_series_delta_rejects_disjoint_series(self):
        with self.assertRaisesRegex(ValueError, "share no logged steps"):
            series_relative_delta_pct([(1, 1.0)], [(2, 1.0)])

    def test_series_delta_rejects_zero_reference(self):
        with self.assertRaisesRegex(ValueError, "step 1"):
            series_relative_delta_pct([(1, 0.0)], [(1, 1.0)])

    def test_throughput_overhead_uses_time_per_image(self):
        self.assertAlmostEqual(throughput_overhead_pct(1000.0, 800.0), 25.0)
        self.assertAlmostEqual(throughput_overhead_pct(1000.0, 1250.0), -20.0)

    def test_throughput_overhead_rejects_bad_candidate(self):
        with self.assertRaisesRegex(ValueError, "candidate"):
            throughput_overhead_pct(1000.0, 0.0)

    def test_loss_curve_decreases(self):
        self.assertTrue(loss_decreased([5.0, 4.5, 4.0]))

    def test_required_metrics_are_mode_aware(self):
        perf = required_metrics_for_run("perf", "synthetic", **NATIVE)
        training = required_metrics_for_run("train_5k", "rocal", **NATIVE, codecarbon_required=True)
        self.assertNotIn("top1_accuracy_pct", perf)
        self.assertIn("top1_accuracy_pct", training)
        self.assertIn("data_loader_images_per_sec", training)
        self.assertIn("codecarbon_tracking_active", training)

    def test_requesting_codecarbon_does_not_require_its_readings(self):
        energy = {"codecarbon_tracking_active", "energy_kwh", "images_per_kwh"}
        self.assertFalse(energy & required_metrics_for_run("train_5k", "rocal", **NATIVE))
        self.assertFalse(energy & required_metrics_for_run("train_5k", "rocal", **NATIVE, codecarbon_required=False))
        self.assertTrue(energy <= required_metrics_for_run("train_5k", "rocal", **NATIVE, codecarbon_required=True))

    def test_a_comparison_is_required_only_when_its_baseline_is_part_of_the_run(self):
        alone = required_metrics_for_run("smoke", "rocal", **NATIVE)
        compared = required_metrics_for_run(
            "perf", "rocal", **NATIVE, comparisons={"gradient_accumulation_overhead_pct"}
        )
        self.assertNotIn("gradient_accumulation_overhead_pct", alone)
        self.assertIn("gradient_accumulation_overhead_pct", compared)
        self.assertIn("images_per_sec", alone)

    def test_unknown_comparisons_do_not_become_requirements(self):
        self.assertNotIn(
            "images_per_kwh", required_metrics_for_run("smoke", "rocal", **NATIVE, comparisons={"images_per_kwh"})
        )

    def test_synthetic_smoke_requires_no_evaluation(self):
        required = required_metrics_for_run("smoke", "synthetic", **NATIVE)
        self.assertNotIn("eval_completed", required)
        self.assertNotIn("top1_accuracy_pct", required)

    def test_required_metrics_follow_the_task(self):
        detection = required_metrics_for_run("finetune", "dataset", harness="task", task="detection")
        segmentation = required_metrics_for_run("smoke", "dataset", harness="task", task="segmentation")
        vlm = required_metrics_for_run("finetune", "dataset", harness="task", task="vlm_sft")
        self.assertIn("map_50_95_pct", detection)
        self.assertNotIn("top1_accuracy_pct", detection)
        self.assertIn("miou_pct", segmentation)
        self.assertIn("vlm_benchmark_score_pct", vlm)
        self.assertIn("tokens_per_sec", vlm)
        self.assertNotIn("data_loader_images_per_sec", vlm)
        self.assertIn("loss_decreased", detection)

    def test_only_the_native_harness_must_report_resume_step_deltas(self):
        resume = {"checkpoint_loss_delta", "checkpoint_resume_optimizer_max_abs_delta"}
        self.assertTrue(resume <= required_metrics_for_run("smoke", "rocal", **NATIVE))
        for harness, task in (("task", "detection"), ("hf_trainer", "classification")):
            required = required_metrics_for_run("smoke", "dataset", harness=harness, task=task)
            with self.subTest(harness=harness):
                self.assertFalse(resume & required)
                self.assertIn("checkpoint_state_match", required)
                self.assertIn("checkpoint_resume_model_max_abs_delta", required)
                self.assertIn("data_loader_images_per_sec", required)

    def test_an_artifact_without_the_resume_step_readings_parses(self):
        for name in ("checkpoint_loss_delta", "checkpoint_resume_optimizer_max_abs_delta"):
            self.raw["metrics"].pop(name, None)
        actual = to_training_metrics(self.raw)
        self.assertNotIn("training.checkpoint_loss_delta", actual)

    def test_only_the_native_harness_must_report_the_resume_step_readings(self):
        resume = {"checkpoint_loss_delta", "checkpoint_resume_optimizer_max_abs_delta"}
        native = required_metrics_for_run("smoke", "rocal", **NATIVE)
        self.assertTrue(resume <= native)
        for harness, task in (("task", "detection"), ("hf_trainer", "classification")):
            with self.subTest(harness=harness):
                self.assertFalse(resume & required_metrics_for_run("smoke", "dataset", harness=harness, task=task))

    def test_unproducible_metrics_name_other_tasks_readings(self):
        detection = unproducible_metrics("task", "detection")
        self.assertIn("top1_accuracy_pct", detection)
        self.assertIn("tokens_per_sec", detection)
        self.assertNotIn("map_50_95_pct", detection)
        self.assertIn("data_loader_images_per_sec", unproducible_metrics("task", "vlm_sft"))
        self.assertFalse(
            {"top1_accuracy_pct", "checkpoint_loss_delta"} & unproducible_metrics("native", "classification")
        )
        with self.assertRaisesRegex(ValueError, "unknown harness/task"):
            unproducible_metrics("native", "classifcation")

    def test_harness_and_task_must_be_named(self):
        with self.assertRaises(TypeError):
            required_metrics_for_run("smoke", "rocal")

    def test_codecarbon_detection_and_parsing(self):
        payload = {
            "version": "3.2.4",
            "tracker": "amdsmi",
            "gpu_count": 8,
            "active": True,
            "emissions_kg_co2eq": 0.25,
            "energy_kwh": 1.5,
        }
        self.assertTrue(codecarbon_tracking_active(payload, 8))
        self.assertEqual(
            parse_codecarbon_metrics(payload, 8)["training.codecarbon_tracking_active"],
            1.0,
        )
        self.assertEqual(parse_codecarbon_metrics(payload, 8)["training.energy_kwh"], 1.5)

    def test_codecarbon_never_maps_unavailable_to_zero(self):
        with self.assertRaisesRegex(ValueError, "unavailable"):
            parse_codecarbon_metrics({"active": False, "reason": "no AMDSMI"}, 8)


if __name__ == "__main__":
    unittest.main()


class TestScalingEfficiency(unittest.TestCase):
    """P1 scorecard row: efficiency % = throughput_N / ((N/ref_N) * throughput_ref)."""

    def test_perfectly_linear_scaling_is_100_pct(self):
        self.assertAlmostEqual(compute_scaling_efficiency(20000.0, 2, 10000.0, 1), 100.0)

    def test_sublinear_scaling_reports_below_100(self):
        self.assertAlmostEqual(compute_scaling_efficiency(18000.0, 2, 10000.0, 1), 90.0)

    def test_superlinear_scaling_reports_above_100(self):
        self.assertAlmostEqual(compute_scaling_efficiency(21000.0, 2, 10000.0, 1), 105.0)

    def test_honours_a_multi_node_reference(self):
        """A 2-node reference scaled to 4 nodes must not be treated as 1-node."""
        self.assertAlmostEqual(compute_scaling_efficiency(40000.0, 4, 20000.0, 2), 100.0)

    def test_single_node_against_itself_is_100_pct(self):
        self.assertAlmostEqual(compute_scaling_efficiency(10000.0, 1, 10000.0, 1), 100.0)

    def test_uncalibrated_baseline_is_record_only(self):
        """A zero baseline must report nothing rather than divide by zero or
        invent a number that could then be gated on."""
        self.assertIsNone(compute_scaling_efficiency(20000.0, 2, 0.0, 1))

    def test_missing_throughput_is_record_only(self):
        self.assertIsNone(compute_scaling_efficiency(None, 2, 10000.0, 1))
        self.assertIsNone(compute_scaling_efficiency(0.0, 2, 10000.0, 1))

    def test_missing_node_counts_are_record_only(self):
        self.assertIsNone(compute_scaling_efficiency(20000.0, 0, 10000.0, 1))
        self.assertIsNone(compute_scaling_efficiency(20000.0, 2, 10000.0, 0))


class TestTierMetricSpecs(unittest.TestCase):
    CELL = {
        "training.images_per_sec_per_gpu": {"kind": "min", "value": 3000},
        "training.top1_accuracy_pct": {"kind": "min", "value": 75},
        "training.vlm_benchmark_score_pct": {"kind": "min", "value": 70},
        "training.step_time_p95_ms": {"kind": "max", "value": 90},
        "training.checkpoint_save_seconds": {"kind": "max", "value": 30},
        "training.mfu_pct": {"kind": "info"},
    }

    def test_tiers_follow_the_run_deck_profile(self):
        self.assertEqual(set(tier_metric_specs(self.CELL, "throughput")), {"training.images_per_sec_per_gpu"})
        self.assertEqual(
            set(tier_metric_specs(self.CELL, "convergence")),
            {"training.top1_accuracy_pct", "training.vlm_benchmark_score_pct"},
        )
        self.assertEqual(set(tier_metric_specs(self.CELL, "stability")), {"training.step_time_p95_ms"})
        self.assertEqual(set(tier_metric_specs(self.CELL, "record")), {"training.checkpoint_save_seconds"})

    def test_info_specs_and_missing_cells_gate_nothing(self):
        self.assertNotIn("training.mfu_pct", tier_metric_specs(self.CELL, "throughput"))
        self.assertEqual(tier_metric_specs(None, "throughput"), {})
        self.assertEqual(tier_metric_specs(self.CELL, "nope"), {})
