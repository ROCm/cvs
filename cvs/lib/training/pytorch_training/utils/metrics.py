"""Metric contract for PyTorch Training (LLM) artifacts."""

import math

from cvs.lib.training.pytorch_common.metrics import namespaced_metrics, record_metrics, tier_specs


ARTIFACT_METRICS = (
    ("tokens_per_sec", "tokens/s"),
    ("tokens_per_sec_per_gpu", "tokens/s/GPU"),
    ("tflops_per_sec_per_gpu", "TFLOP/s/GPU"),
    ("mfu_pct", "%"),
    ("step_time_mean_ms", "ms"),
    ("step_time_p50_ms", "ms"),
    ("step_time_p95_ms", "ms"),
    ("peak_memory_allocated_gb", "GiB"),
    ("peak_memory_reserved_gb", "GiB"),
    ("checkpoint_save_seconds", "s"),
    ("checkpoint_load_seconds", "s"),
    ("checkpoint_state_match", "bool"),
    ("checkpoint_loss_delta", "-"),
    ("first_loss", "-"),
    ("final_loss", "-"),
)
# Readings only a validated CodeCarbon payload may supply (see parse_codecarbon_metrics).
TRACKER_OWNED_METRICS = frozenset({"energy_kwh", "tokens_per_kwh", "codecarbon_tracking_active"})
OPTIONAL_ARTIFACT_METRICS = (
    ("checkpoint_io_seconds", "s"),
    ("checkpoint_size_gb", "GB"),
    ("scaling_efficiency_pct", "%"),
    ("peak_memory_used_gb", "GiB"),
    ("learning_rate_initial", "-"),
    ("learning_rate_final", "-"),
    ("loss_step_100", "-"),
    ("loss_step_500", "-"),
    ("loss_step_1000", "-"),
    ("loss_step_5000", "-"),
    ("eval_loss", "-"),
    ("perplexity", "-"),
    ("eval_tokens", "tokens"),
    ("eval_completed", "bool"),
    ("loss_curve_points", "count"),
    ("loss_decreased", "bool"),
    ("steps_to_target", "step"),
    ("time_to_target_seconds", "s"),
    ("energy_kwh", "kWh"),
    ("tokens_per_kwh", "tokens/kWh"),
    ("codecarbon_tracking_active", "bool"),
    ("mmlu_pro_pct", "%"),
    ("bbh_pct", "%"),
    ("math_lvl5_pct", "%"),
    ("gpqa_pct", "%"),
    ("musr_pct", "%"),
    ("gsm8k_pct", "%"),
    ("hellaswag_pct", "%"),
)
DERIVED_METRICS = (
    ("gradient_accumulation_overhead_pct", "%"),
    ("scale_parity_eval_loss_delta", "-"),
)
# Checkpoint benchmarks scored by lm-evaluation-harness, keyed by artifact
# metric. Each maps to (task, result key) with the score reported as percent.
BENCHMARK_TASKS = {
    "mmlu_pro_pct": ("leaderboard_mmlu_pro", "acc,none"),
    "bbh_pct": ("leaderboard_bbh", "acc_norm,none"),
    "math_lvl5_pct": ("leaderboard_math_hard", "exact_match,none"),
    "gpqa_pct": ("leaderboard_gpqa", "acc_norm,none"),
    "musr_pct": ("leaderboard_musr", "acc_norm,none"),
    "gsm8k_pct": ("gsm8k", "exact_match,strict-match"),
    "hellaswag_pct": ("hellaswag", "acc_norm,none"),
}
METRICS = ARTIFACT_METRICS + OPTIONAL_ARTIFACT_METRICS + DERIVED_METRICS

METRIC_UNITS = dict(METRICS)

# Run Deck tiers. Anything in METRICS that is not listed here lands in "record".
METRIC_TIERS = {
    "throughput": (
        "tokens_per_sec",
        "tokens_per_sec_per_gpu",
        "tflops_per_sec_per_gpu",
        "mfu_pct",
        "scaling_efficiency_pct",
        "tokens_per_kwh",
    ),
    "convergence": (
        "first_loss",
        "final_loss",
        "loss_decreased",
        "eval_loss",
        "perplexity",
        "steps_to_target",
        "time_to_target_seconds",
        *BENCHMARK_TASKS,
    ),
    "stability": (
        "step_time_mean_ms",
        "step_time_p50_ms",
        "step_time_p95_ms",
        "peak_memory_allocated_gb",
        "peak_memory_reserved_gb",
        "peak_memory_used_gb",
    ),
}
RECORD_METRICS = record_metrics(METRICS, METRIC_TIERS)

# A threshold cell must declare every one of these, so a gate cannot be
# dropped by omission. Specs may still be kind=info until calibrated.
GATED_METRICS = {
    "tokens_per_sec",
    "tokens_per_sec_per_gpu",
    "step_time_p95_ms",
    "peak_memory_allocated_gb",
    "peak_memory_reserved_gb",
    "checkpoint_state_match",
    "checkpoint_loss_delta",
}


def tier_metric_specs(thresholds_cell, tier):
    """Gating specs for one Run Deck tier, keyed by ``training.<short>``.

    ``kind: info`` specs are record-only and are left out so they cannot force
    a tier to ``na``. Metrics with no spec in this cell are omitted too.
    """
    return tier_specs(thresholds_cell, tier, METRIC_TIERS, RECORD_METRICS)


def benchmark_scores(lm_eval_results):
    """Map an lm-evaluation-harness ``results`` block onto artifact metrics in percent."""
    scores = {}
    for metric, (task, key) in BENCHMARK_TASKS.items():
        entry = (lm_eval_results or {}).get(task)
        if not isinstance(entry, dict) or entry.get(key) is None:
            continue
        value = float(entry[key])
        if not math.isfinite(value) or not 0.0 <= value <= 1.0:
            raise ValueError(f"lm-eval {task} {key} is not a fraction in [0, 1]: {entry[key]!r}")
        scores[metric] = value * 100.0
    return scores


def required_metrics_for_run(run_mode, codecarbon_required=False, benchmarks=()):
    """Return metrics whose absence is a structural failure for this run.

    ``codecarbon_required`` is the config's ``codecarbon.required``: requesting
    tracking (``enabled``) alone does not make the energy readings mandatory,
    because an optional tracker may be unavailable on the host and the run then
    reports no energy figure.
    """
    required = set(GATED_METRICS)
    if run_mode != "perf":
        required.update({"eval_loss", "perplexity", "eval_tokens", "eval_completed"})
    if run_mode not in {"smoke", "perf"}:
        required.update({"loss_curve_points", "loss_decreased"})
    if run_mode == "train_5k":
        required.update({"loss_step_100", "loss_step_500", "loss_step_1000", "loss_step_5000"})
    if codecarbon_required:
        required.update({"codecarbon_tracking_active", "energy_kwh", "tokens_per_kwh"})
    required.update(benchmarks)
    return required


def to_training_metrics(raw):
    """Validate a rank-zero artifact and return namespaced numeric metrics."""
    out = namespaced_metrics(raw, ARTIFACT_METRICS, OPTIONAL_ARTIFACT_METRICS, TRACKER_OWNED_METRICS, "training")
    # A null value is skipped, so these look at what was actually parsed; a metric
    # that is absent or null is reported by the required-metric check.
    if "training.eval_completed" in out and out["training.eval_completed"] != 1.0:
        raise ValueError("training evaluation did not complete")
    if "training.eval_tokens" in out and out["training.eval_tokens"] <= 0:
        raise ValueError("training evaluation token count must be positive")
    return out
