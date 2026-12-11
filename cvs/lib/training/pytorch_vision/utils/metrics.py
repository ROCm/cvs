"""Metric contract for PyTorch Vision training artifacts."""

import math

from cvs.lib.training.pytorch_common.metrics import namespaced_metrics, record_metrics, tier_specs

ARTIFACT_METRICS = (
    ("images_per_sec", "images/s"),
    ("images_per_sec_per_gpu", "images/s/GPU"),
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
    ("checkpoint_resume_model_max_abs_delta", "-"),
    ("first_loss", "-"),
    ("final_loss", "-"),
)
# Readings only a validated CodeCarbon payload may supply (see parse_codecarbon_metrics).
TRACKER_OWNED_METRICS = frozenset({"energy_kwh", "images_per_kwh", "codecarbon_tracking_active"})
# The two resume-step readings come from the native loop alone: it trains one more step from
# the restored checkpoint. The task and HF Trainer harnesses report only the state match.
OPTIONAL_ARTIFACT_METRICS = (
    ("checkpoint_loss_delta", "-"),
    ("checkpoint_resume_optimizer_max_abs_delta", "-"),
    ("data_loader_images_per_sec", "images/s"),
    ("scaling_efficiency_pct", "%"),
    ("peak_memory_used_gb", "GiB"),
    ("learning_rate_initial", "-"),
    ("learning_rate_final", "-"),
    ("loss_step_100", "-"),
    ("loss_step_500", "-"),
    ("loss_step_1000", "-"),
    ("loss_step_5000", "-"),
    ("top1_accuracy_pct", "%"),
    ("top5_accuracy_pct", "%"),
    ("eval_loss", "-"),
    ("eval_sample_count", "images"),
    ("eval_completed", "bool"),
    ("eval_label_classes_observed", "classes"),
    ("eval_label_min_per_class", "images"),
    ("eval_label_max_per_class", "images"),
    ("loss_curve_points", "count"),
    ("loss_decreased", "bool"),
    ("steps_to_target", "step"),
    ("time_to_target_seconds", "s"),
    ("energy_kwh", "kWh"),
    ("images_per_kwh", "images/kWh"),
    ("codecarbon_tracking_active", "bool"),
    ("map_50_95_pct", "%"),
    ("map_50_pct", "%"),
    ("miou_pct", "%"),
    ("pixel_accuracy_pct", "%"),
    ("vlm_benchmark_score_pct", "%"),
    ("multimodal_samples_per_sec", "samples/s"),
    ("tokens_per_sec", "tokens/s"),
)
DERIVED_METRICS = (
    ("gradient_accumulation_overhead_pct", "%"),
    ("augmentation_overhead_pct", "%"),
    ("rocal_cpu_overhead_pct", "%"),
    ("scale_parity_accuracy_delta", "pts"),
    ("precision_parity_loss_delta_pct", "%"),
    ("precision_parity_grad_norm_delta_pct", "%"),
)
HARNESSES = ("native", "hf_trainer", "task")
TASKS = ("classification", "detection", "segmentation", "vlm_sft")
# Readings each task's evaluation reports.
TASK_QUALITY_METRICS = {
    "classification": {
        "top1_accuracy_pct",
        "top5_accuracy_pct",
        "eval_label_classes_observed",
        "eval_label_min_per_class",
        "eval_label_max_per_class",
    },
    "detection": {"map_50_95_pct", "map_50_pct"},
    "segmentation": {"miou_pct", "pixel_accuracy_pct"},
    "vlm_sft": {"vlm_benchmark_score_pct"},
}
# The label histogram checks the evaluation split; it is not a quality score.
_EVAL_LABEL_METRICS = {"eval_label_classes_observed", "eval_label_min_per_class", "eval_label_max_per_class"}
# Scale parity compares one of these.
QUALITY_METRICS = set().union(*TASK_QUALITY_METRICS.values()) - _EVAL_LABEL_METRICS
# Only the VLM task counts tokens and multimodal samples.
VLM_THROUGHPUT_METRICS = {"multimodal_samples_per_sec", "tokens_per_sec"}
# Only the native harness resumes training from the checkpoint and compares a step
# on both copies; the task and HF Trainer harnesses check the saved state alone.
RESUME_STEP_METRICS = {"checkpoint_loss_delta", "checkpoint_resume_optimizer_max_abs_delta"}
METRICS = ARTIFACT_METRICS + OPTIONAL_ARTIFACT_METRICS + DERIVED_METRICS

METRIC_UNITS = dict(METRICS)

# Run Deck tiers. Anything in METRICS that is not listed here lands in "record".
METRIC_TIERS = {
    "throughput": (
        "images_per_sec",
        "images_per_sec_per_gpu",
        "tflops_per_sec_per_gpu",
        "mfu_pct",
        "data_loader_images_per_sec",
        "scaling_efficiency_pct",
        "images_per_kwh",
        "multimodal_samples_per_sec",
        "tokens_per_sec",
    ),
    "convergence": (
        "first_loss",
        "final_loss",
        "loss_decreased",
        "top1_accuracy_pct",
        "top5_accuracy_pct",
        "map_50_95_pct",
        "map_50_pct",
        "miou_pct",
        "pixel_accuracy_pct",
        "vlm_benchmark_score_pct",
        "eval_loss",
        "steps_to_target",
        "time_to_target_seconds",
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


def tier_metric_specs(thresholds_cell, tier):
    """Gating specs for one Run Deck tier, keyed by ``training.<short>``.

    ``kind: info`` specs are record-only and are left out so they cannot force
    a tier to ``na``. Metrics with no spec in this cell are omitted too.
    """
    return tier_specs(thresholds_cell, tier, METRIC_TIERS, RECORD_METRICS)


GATED_METRICS = {
    "images_per_sec",
    "images_per_sec_per_gpu",
    "step_time_p95_ms",
    "peak_memory_allocated_gb",
    "peak_memory_reserved_gb",
    "peak_memory_used_gb",
    "checkpoint_state_match",
    "checkpoint_loss_delta",
    "checkpoint_resume_model_max_abs_delta",
    "checkpoint_resume_optimizer_max_abs_delta",
    "gradient_accumulation_overhead_pct",
}


def gradient_accumulation_overhead_pct(baseline_step_ms, accumulated_step_ms):
    """Return GA optimizer-step overhead while effective global batch is fixed."""
    baseline = float(baseline_step_ms)
    accumulated = float(accumulated_step_ms)
    if not math.isfinite(baseline) or baseline <= 0:
        raise ValueError(f"baseline step time must be finite and positive, got {baseline_step_ms!r}")
    if not math.isfinite(accumulated) or accumulated <= 0:
        raise ValueError(f"accumulated step time must be finite and positive, got {accumulated_step_ms!r}")
    return (accumulated / baseline - 1.0) * 100.0


def series_relative_delta_pct(reference, candidate):
    """Mean of |candidate - reference| / |reference| over the steps both series logged, in percent.

    Both arguments are ordered ``(step, value)`` pairs. Steps present in only
    one series are ignored, so a sampled curve compares against a dense one.
    """
    reference_by_step = dict(reference)
    deltas = []
    for step, value in candidate:
        base = reference_by_step.get(step)
        if base is None:
            continue
        if not math.isfinite(base) or not math.isfinite(value) or base == 0:
            raise ValueError(f"step {step}: cannot compare {value!r} against reference {base!r}")
        deltas.append(abs(value - base) / abs(base))
    if not deltas:
        raise ValueError("the two series share no logged steps")
    return sum(deltas) / len(deltas) * 100.0


def loss_decreased(losses, minimum_points=2):
    """Return whether the least-squares loss slope is finite and negative."""
    if len(losses) < minimum_points:
        return False
    values = [float(value) for value in losses]
    if not all(math.isfinite(value) for value in values):
        return False
    x_mean = (len(values) - 1) / 2.0
    y_mean = sum(values) / len(values)
    numerator = sum((index - x_mean) * (value - y_mean) for index, value in enumerate(values))
    denominator = sum((index - x_mean) ** 2 for index in range(len(values)))
    return denominator > 0 and numerator / denominator < 0


# Steps whose training loss a train_5k run must report.
TRAIN_5K_LOSS_STEPS = (100, 500, 1000, 5000)

# Comparisons against another sweep. They exist only when that sweep is part of
# the run, so requiring them unconditionally would fail a valid configuration.
BASELINE_DEPENDENT_METRICS = {"gradient_accumulation_overhead_pct"}


def unproducible_metrics(harness, task):
    """Readings no run of this harness and task can report.

    A threshold spec or scale-parity reference naming one of them could never be
    satisfied, so the config loader rejects it before any GPU time is spent.
    """
    if harness not in HARNESSES or task not in TASKS:
        raise ValueError(f"unknown harness/task {harness!r}/{task!r}")
    absent = set().union(*(names for name, names in TASK_QUALITY_METRICS.items() if name != task))
    if task != "vlm_sft":
        absent |= VLM_THROUGHPUT_METRICS
    else:
        absent.add("data_loader_images_per_sec")
    if harness != "native":
        absent |= RESUME_STEP_METRICS
    return absent


def required_metrics_for_run(run_mode, data_mode, *, harness, task, codecarbon_required=False, comparisons=()):
    """Return metrics whose absence is a structural failure for this run.

    ``comparisons`` names the baseline-dependent metrics this sweep has a baseline
    for; only those are required. ``codecarbon_required`` is the config's
    ``codecarbon.required``: requesting tracking (``enabled``) alone does not make
    the energy readings mandatory, because an optional tracker may be unavailable
    on the host and the run then reports no energy figure.
    """
    required = set(GATED_METRICS) - BASELINE_DEPENDENT_METRICS
    required.update(set(comparisons) & BASELINE_DEPENDENT_METRICS)
    if data_mode != "synthetic":
        required.add("data_loader_images_per_sec")
    if task == "vlm_sft":
        required |= VLM_THROUGHPUT_METRICS
    if run_mode != "perf" and data_mode != "synthetic":
        required.update({"eval_loss", "eval_sample_count", "eval_completed", *TASK_QUALITY_METRICS[task]})
    if run_mode not in {"smoke", "perf"}:
        required.update(
            {
                "loss_curve_points",
                "loss_decreased",
            }
        )
    if run_mode == "train_5k":
        required.update(f"loss_step_{step}" for step in TRAIN_5K_LOSS_STEPS)
    if run_mode == "train_to_accuracy":
        required.update(
            {
                "learning_rate_initial",
                "learning_rate_final",
                "steps_to_target",
                "time_to_target_seconds",
            }
        )
    if codecarbon_required:
        required.update(
            {
                "codecarbon_tracking_active",
                "energy_kwh",
                "images_per_kwh",
            }
        )
    return required - unproducible_metrics(harness, task)


def to_training_metrics(raw):
    """Validate a rank-zero artifact and return namespaced numeric metrics."""
    out = namespaced_metrics(raw, ARTIFACT_METRICS, OPTIONAL_ARTIFACT_METRICS, TRACKER_OWNED_METRICS, "vision")
    # A null value is skipped, so these look at what was actually parsed; a metric
    # that is absent or null is reported by the required-metric check.
    if "training.eval_completed" in out and out["training.eval_completed"] != 1.0:
        raise ValueError("vision evaluation did not complete")
    if "training.eval_sample_count" in out and out["training.eval_sample_count"] <= 0:
        raise ValueError("vision evaluation sample count must be positive")
    return out
