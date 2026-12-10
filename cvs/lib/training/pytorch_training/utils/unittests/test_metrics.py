import math
import unittest

from cvs.lib.training.pytorch_training.utils import metrics


def _artifact(**overrides):
    values = {name: 1.0 for name, _unit in metrics.ARTIFACT_METRICS}
    values.update(overrides)
    return {"metrics": values}


class TestMetricContract(unittest.TestCase):
    def test_names_are_unique(self):
        names = [name for name, _unit in metrics.METRICS]
        self.assertEqual(len(names), len(set(names)))

    def test_gated_metrics_are_artifact_metrics(self):
        artifact = {name for name, _unit in metrics.ARTIFACT_METRICS}
        self.assertLessEqual(metrics.GATED_METRICS, artifact)

    def test_benchmark_metrics_are_declared(self):
        declared = {name for name, _unit in metrics.METRICS}
        self.assertLessEqual(set(metrics.BENCHMARK_TASKS), declared)

    def test_to_training_metrics_namespaces_values(self):
        out = metrics.to_training_metrics(_artifact(eval_loss=2.5))
        self.assertEqual(out["training.tokens_per_sec"], 1.0)
        self.assertEqual(out["training.eval_loss"], 2.5)

    def test_to_training_metrics_rejects_missing(self):
        raw = _artifact()
        del raw["metrics"]["tokens_per_sec"]
        with self.assertRaisesRegex(ValueError, "missing metrics"):
            metrics.to_training_metrics(raw)

    def test_to_training_metrics_rejects_non_finite(self):
        with self.assertRaisesRegex(ValueError, "not finite"):
            metrics.to_training_metrics(_artifact(final_loss=math.nan))

    def test_to_training_metrics_rejects_incomplete_eval(self):
        with self.assertRaisesRegex(ValueError, "did not complete"):
            metrics.to_training_metrics(_artifact(eval_completed=0.0))

    def test_tier_specs_drop_info(self):
        cell = {
            "training.tokens_per_sec": {"kind": "min", "value": 10},
            "training.mfu_pct": {"kind": "info"},
        }
        self.assertEqual(list(metrics.tier_metric_specs(cell, "throughput")), ["training.tokens_per_sec"])


class TestArtifactHardening(unittest.TestCase):
    def test_flat_tracker_readings_are_discarded(self):
        out = metrics.to_training_metrics(_artifact(energy_kwh=5.0, tokens_per_kwh=9.0, codecarbon_tracking_active=1.0))
        self.assertFalse({"training.energy_kwh", "training.tokens_per_kwh"} & set(out))

    def test_boolean_verdicts_must_be_zero_or_one(self):
        with self.assertRaisesRegex(ValueError, "boolean verdict"):
            metrics.to_training_metrics(_artifact(checkpoint_state_match=0.5))

    def test_null_evaluation_readings_are_left_to_the_required_check(self):
        out = metrics.to_training_metrics(_artifact(eval_completed=None, eval_tokens=None))
        self.assertNotIn("training.eval_completed", out)

    def test_memory_is_reported_in_gib(self):
        self.assertEqual(metrics.METRIC_UNITS["peak_memory_allocated_gb"], "GiB")
        self.assertEqual(metrics.METRIC_UNITS["tflops_per_sec_per_gpu"], "TFLOP/s/GPU")


class TestDerivedMetrics(unittest.TestCase):
    def test_benchmark_scores_convert_to_percent(self):
        results = {"leaderboard_mmlu_pro": {"acc,none": 0.25}, "gsm8k": {"exact_match,strict-match": 0.5}}
        self.assertEqual(metrics.benchmark_scores(results), {"mmlu_pro_pct": 25.0, "gsm8k_pct": 50.0})

    def test_benchmark_scores_reject_out_of_range(self):
        with self.assertRaises(ValueError):
            metrics.benchmark_scores({"hellaswag": {"acc_norm,none": 1.5}})

    def test_required_metrics_by_mode(self):
        perf = metrics.required_metrics_for_run("perf")
        self.assertNotIn("eval_loss", perf)
        train = metrics.required_metrics_for_run("train_5k", codecarbon_required=True, benchmarks=["gsm8k_pct"])
        self.assertTrue({"eval_loss", "loss_step_5000", "loss_decreased", "tokens_per_kwh", "gsm8k_pct"} <= train)

    def test_requesting_codecarbon_does_not_require_its_readings(self):
        self.assertNotIn("energy_kwh", metrics.required_metrics_for_run("train_5k"))


if __name__ == "__main__":
    unittest.main()
