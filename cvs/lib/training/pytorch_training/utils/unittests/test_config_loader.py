import json
import tempfile
import unittest
import warnings
from pathlib import Path

from cvs.lib.training.pytorch_training.utils.config_loader import (
    TrainingSweep,
    TrainingVariantConfig,
    load_training_variant,
)
from cvs.lib.training.pytorch_training.utils.metrics import GATED_METRICS


FAKE_CRED_FILE = "/home/u/.hf"


def _sweep(**overrides):
    sweep = {
        "name": "W2-LLAMA-BF16-SL8192-MBS4-GBS128",
        "label": "W2-Llama-BF16",
        "model": "llama-3.1-8b",
        "model_path": "/models/Llama-3.1-8B",
        "precision": "BF16",
        "seq_len": 8192,
        "micro_batch_size": 4,
        "global_batch_size": 128,
    }
    sweep.update(overrides)
    return sweep


def _raw(**training_overrides):
    sweep = _sweep()
    training = {
        "workload": "W2",
        "phase": "performance",
        "run_mode": "perf",
        "peak_tflops_per_gpu": {"BF16": 1307.4, "FP8": 2614.9},
        "data": {"source": "/data/wikitext", "cache_dir": "/data/tokens"},
        "sweeps": [sweep],
    }
    training.update(training_overrides)
    return {
        "schema_version": 1,
        "framework": "pytorch_training",
        "gpu_name": "mi325x",
        "paths": {
            "shared_fs": "/home/u",
            "models_dir": "/m",
            "log_dir": "/home/u/LOGS",
            "hf_token_file": FAKE_CRED_FILE,
        },
        "model": {"id": "meta-llama/Llama-3.1-8B", "remote": 0},
        "container": {"image": "img", "name": "c", "runtime": {"name": "docker", "args": {}}},
        "thresholds": {
            sweep["name"]: {f"training.{name}": {"kind": "info"} for name in GATED_METRICS},
        },
        "training": training,
    }


class TestSweepBatch(unittest.TestCase):
    def test_global_batch_derives_accumulation(self):
        sweep = TrainingSweep(**_sweep())
        self.assertEqual(sweep.accumulation_steps(8), 4)
        self.assertEqual(sweep.accumulation_steps(32), 1)
        self.assertEqual(sweep.global_batch(16), 128)

    def test_global_batch_must_divide_world(self):
        sweep = TrainingSweep(**_sweep(global_batch_size=96, micro_batch_size=3))
        with self.assertRaisesRegex(ValueError, "not a multiple"):
            sweep.accumulation_steps(64)

    def test_fixed_accumulation_ignores_world(self):
        sweep = TrainingSweep(**_sweep(global_batch_size=None, gradient_accumulation_steps=2))
        self.assertEqual(sweep.accumulation_steps(32), 2)
        self.assertEqual(sweep.global_batch(32), 256)

    def test_tensor_parallel_splits_the_batch_over_data_ranks(self):
        sweep = TrainingSweep(**_sweep(tensor_parallel=4))
        self.assertEqual(sweep.data_parallel(16), 4)
        self.assertEqual(sweep.accumulation_steps(8), 16)
        self.assertEqual(sweep.global_batch(16), 128)
        with self.assertRaisesRegex(ValueError, "does not divide"):
            sweep.data_parallel(6)

    def test_tensor_parallel_rejects_mx_precisions(self):
        with self.assertRaisesRegex(ValueError, "BF16 and FP8"):
            TrainingSweep(**_sweep(tensor_parallel=2, precision="MXFP8"))
        self.assertEqual(TrainingSweep(**_sweep(tensor_parallel=2, precision="FP8")).tensor_parallel, 2)

    def test_exactly_one_batch_field(self):
        with self.assertRaises(ValueError):
            TrainingSweep(**_sweep(gradient_accumulation_steps=2))
        with self.assertRaises(ValueError):
            TrainingSweep(**_sweep(global_batch_size=None))

    def test_loss_chunk_tokens_defaults_off(self):
        self.assertEqual(TrainingSweep(**_sweep()).loss_chunk_tokens, 0)
        self.assertEqual(TrainingSweep(**_sweep(loss_chunk_tokens=8192)).loss_chunk_tokens, 8192)
        with self.assertRaises(ValueError):
            TrainingSweep(**_sweep(loss_chunk_tokens=-1))

    def test_flex_attention_accepted(self):
        sweep = TrainingSweep(**_sweep(attn_implementation="flex_attention"))
        self.assertEqual(sweep.attn_implementation, "flex_attention")


class TestVariantValidation(unittest.TestCase):
    def test_valid_config_loads(self):
        variant = TrainingVariantConfig(**_raw())
        self.assertEqual(variant.gpu_name, "MI325X")
        self.assertEqual(variant.cell_key("W2-Llama-BF16"), "W2-LLAMA-BF16-SL8192-MBS4-GBS128")

    def test_phase_must_match_run_mode(self):
        with self.assertRaisesRegex(ValueError, "requires training.phase"):
            TrainingVariantConfig(**_raw(run_mode="smoke"))

    def test_accuracy_modes_need_eval(self):
        with self.assertRaisesRegex(ValueError, "eval_enabled"):
            TrainingVariantConfig(**_raw(run_mode="finetune", phase="accuracy", warmup_steps=0))

    def test_accuracy_modes_forbid_warmup(self):
        with self.assertRaisesRegex(ValueError, "warmup_steps=0"):
            TrainingVariantConfig(**_raw(run_mode="finetune", phase="accuracy", eval_enabled=True, warmup_steps=3))

    def test_soak_is_protected(self):
        with self.assertRaisesRegex(ValueError, "protected long run"):
            TrainingVariantConfig(**_raw(run_mode="soak", phase="soak", max_duration_seconds=60, timeout_s=600))

    def test_missing_peak_for_precision(self):
        with self.assertRaisesRegex(ValueError, "peak_tflops_per_gpu"):
            TrainingVariantConfig(**_raw(peak_tflops_per_gpu={"FP8": 2614.9}))

    def test_tensor_parallel_stays_inside_a_node(self):
        raw = _raw()
        raw["training"]["sweeps"][0]["tensor_parallel"] = 3
        with self.assertRaisesRegex(ValueError, "inside one node"):
            TrainingVariantConfig(**raw)
        raw["training"]["sweeps"][0]["tensor_parallel"] = 8
        self.assertEqual(TrainingVariantConfig(**raw).training.sweeps[0].tensor_parallel, 8)

    def test_token_sweeps_need_data(self):
        with self.assertRaisesRegex(ValueError, "training.data"):
            TrainingVariantConfig(**_raw(data={}))

    def test_mx_precisions_rejected_off_mi355x(self):
        raw = _raw(peak_tflops_per_gpu={"MXFP8": 5033.2})
        raw["training"]["sweeps"][0]["precision"] = "MXFP8"
        with self.assertRaisesRegex(ValueError, "MI355X only"):
            TrainingVariantConfig(**raw)
        raw["gpu_name"] = "MI355X"
        TrainingVariantConfig(**raw)

    def test_threshold_coverage_enforced(self):
        raw = _raw()
        cell = raw["thresholds"]["W2-LLAMA-BF16-SL8192-MBS4-GBS128"]
        del cell["training.tokens_per_sec"]
        with self.assertRaisesRegex(ValueError, "missing gated-metric"):
            TrainingVariantConfig(**raw)
        raw["enforce_thresholds"] = False
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            TrainingVariantConfig(**raw)

    def test_sweep_baseline_overrides_workload_baseline(self):
        raw = _raw(scaling_baseline={"tokens_per_sec_total": 1000.0})
        raw["training"]["sweeps"][0]["scaling_baseline"] = {"tokens_per_sec_total": 2000.0, "eval_loss": 3.0}
        variant = TrainingVariantConfig(**raw)
        baseline = variant.scaling_baseline_for("W2-Llama-BF16")
        self.assertEqual(baseline.tokens_per_sec_total, 2000.0)
        self.assertEqual(baseline.eval_loss, 3.0)

    def test_unknown_benchmark_rejected(self):
        with self.assertRaisesRegex(ValueError, "unknown entries"):
            TrainingVariantConfig(**_raw(benchmarks={"enabled": True, "metrics": ["arc_pct"]}))


class TestThresholds(unittest.TestCase):
    def test_unknown_metrics_and_bad_specs_are_reported(self):
        raw = _raw()
        cell = raw["thresholds"][_sweep()["name"]]
        cell["training.not_a_metric"] = {"kind": "info"}
        cell["training.tokens_per_sec"] = {"kind": "min"}
        with self.assertRaisesRegex(ValueError, "not_a_metric") as caught:
            TrainingVariantConfig(**raw)
        self.assertIn("training.tokens_per_sec", str(caught.exception))


class TestHostLibibverbs(unittest.TestCase):
    def test_applies_to_distributed_runs_with_an_absolute_path(self):
        with self.assertRaisesRegex(ValueError, "distributed runs only"):
            TrainingVariantConfig(**_raw(host_libibverbs="/opt/cvs-host/libibverbs.so.1"))
        with self.assertRaisesRegex(ValueError, "absolute path"):
            TrainingVariantConfig(**_raw(distributed=True, host_libibverbs="libibverbs.so.1"))

    def test_requires_a_per_run_container(self):
        raw = _raw(distributed=True, host_libibverbs="/opt/cvs-host/libibverbs.so.1")
        raw["container"]["lifetime"] = "persistent"
        with self.assertRaisesRegex(ValueError, "per_run"):
            TrainingVariantConfig(**raw)


class TestLoadTrainingVariant(unittest.TestCase):
    CLUSTER = {"username": "tester", "node_dict": {"node0": {}}}

    def _write(self, raw, directory):
        thresholds = raw.pop("thresholds")
        raw["threshold_json"] = "x_threshold.json"
        config = Path(directory) / "x_config.json"
        config.write_text(json.dumps(raw))
        (Path(directory) / "x_threshold.json").write_text(json.dumps(thresholds))
        return config

    def test_a_config_and_its_threshold_file_load_into_a_validated_variant(self):
        with tempfile.TemporaryDirectory() as tmp:
            variant = load_training_variant(str(self._write(_raw(), tmp)), self.CLUSTER)
        self.assertEqual(variant.training.workload, "W2")
        self.assertEqual(set(variant.thresholds), {"W2-LLAMA-BF16-SL8192-MBS4-GBS128"})

    def test_a_placeholder_left_in_the_config_is_rejected_by_path(self):
        raw = _raw()
        raw["paths"]["models_dir"] = "<changeme-models>"
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, r"config has unfilled placeholders in: paths\.models_dir"):
                load_training_variant(str(self._write(raw, tmp)), self.CLUSTER)


if __name__ == "__main__":
    unittest.main()
