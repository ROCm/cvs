"""Metric helpers shared by the PyTorch training suites."""

import math

from cvs.lib.training.pytorch_common.config import METRIC_PREFIX


def record_metrics(metrics, tiers):
    """Short names in ``metrics`` that no Run Deck tier lists; they land in "record"."""
    tiered = {short for names in tiers.values() for short in names}
    return tuple(short for short, _unit in metrics if short not in tiered)


def tier_specs(thresholds_cell, tier, tiers, record):
    """Gating specs for one Run Deck tier, keyed by ``training.<short>``.

    ``kind: info`` specs are record-only and are left out so they cannot force
    a tier to ``na``. Metrics with no spec in this cell are omitted too.
    """
    names = record if tier == "record" else tiers.get(tier, ())
    specs = {}
    for short in names:
        full = METRIC_PREFIX + short
        spec = (thresholds_cell or {}).get(full)
        if spec is None or (isinstance(spec, dict) and spec.get("kind") == "info"):
            continue
        specs[full] = spec
    return specs


def compute_scaling_efficiency(throughput_total, num_nodes, baseline_throughput_total, baseline_num_nodes=1):
    """Scaling efficiency % = throughput_N / ((N / ref_N) * throughput_ref) * 100.

    throughput_N is this run's total throughput on ``num_nodes`` nodes and
    throughput_ref the reference (typically single-node) total measured on
    ``baseline_num_nodes`` nodes. 100% means perfectly linear scaling. Same
    definition as the JAX MaxText suite, so numbers compare across suites.

    Returns None (record-only) when any input is missing or non-positive, so an
    uncalibrated baseline never produces a misleading number or a crash.
    """
    if not throughput_total or not baseline_throughput_total:
        return None
    if not num_nodes or not baseline_num_nodes:
        return None
    ideal = (num_nodes / baseline_num_nodes) * baseline_throughput_total
    if ideal <= 0:
        return None
    return throughput_total / ideal * 100.0


def throughput_overhead_pct(baseline_throughput, candidate_throughput):
    """Candidate time-per-item overhead from two throughput measurements, in percent."""
    baseline = float(baseline_throughput)
    candidate = float(candidate_throughput)
    if not math.isfinite(baseline) or baseline <= 0:
        raise ValueError(f"baseline throughput must be finite and positive, got {baseline_throughput!r}")
    if not math.isfinite(candidate) or candidate <= 0:
        raise ValueError(f"candidate throughput must be finite and positive, got {candidate_throughput!r}")
    return (baseline / candidate - 1.0) * 100.0


def codecarbon_tracking_active(payload, expected_gpus):
    """Validate explicit CodeCarbon/AMDSMI activation evidence."""
    return (
        payload.get("version") == "3.2.4"
        and payload.get("tracker") == "amdsmi"
        and int(payload.get("gpu_count") or 0) >= expected_gpus
        and payload.get("active") is True
    )


def parse_codecarbon_metrics(payload, expected_gpus):
    """Parse CodeCarbon output without treating unavailable tracking as zero usage."""
    if not codecarbon_tracking_active(payload, expected_gpus):
        reason = payload.get("reason") or "AMDSMI tracking is not active"
        raise ValueError(f"CodeCarbon metrics unavailable: {reason}")
    emissions = float(payload["emissions_kg_co2eq"])
    if not math.isfinite(emissions) or emissions < 0:
        raise ValueError(f"invalid CodeCarbon emissions value: {emissions!r}")
    metrics = {f"{METRIC_PREFIX}codecarbon_tracking_active": 1.0}
    energy_kwh = payload.get("energy_kwh")
    if energy_kwh is not None:
        energy_kwh = float(energy_kwh)
        if not math.isfinite(energy_kwh) or energy_kwh <= 0:
            raise ValueError(f"invalid CodeCarbon energy value: {energy_kwh!r}")
        metrics[f"{METRIC_PREFIX}energy_kwh"] = energy_kwh
    return metrics


def namespaced_metrics(raw, required, optional, tracker_owned, label):
    """Validate a rank-zero artifact's ``metrics`` object and return ``training.<name>`` floats.

    ``required`` and ``optional`` are ``(name, unit)`` pairs. Every required metric
    must be present; an optional one that is absent or null is skipped. Names in
    ``tracker_owned`` come only from a validated CodeCarbon payload
    (parse_codecarbon_metrics), so a flat value here, even with tracking
    inactive, must not reach an energy gate.
    """
    metrics = raw.get("metrics")
    if not isinstance(metrics, dict):
        raise ValueError(f"{label} result artifact is missing a metrics object")
    out = {}
    missing = []
    for name, unit in required:
        value = metrics.get(name)
        if value is None:
            missing.append(name)
            continue
        out[METRIC_PREFIX + name] = _finite(label, name, unit, value)
    if missing:
        raise ValueError(f"{label} result artifact is missing metrics: {missing}")
    for name, unit in optional:
        value = metrics.get(name)
        if name in tracker_owned or value is None:
            continue
        out[METRIC_PREFIX + name] = _finite(label, name, unit, value)
    return out


def _finite(label, name, unit, value):
    try:
        numeric = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} metric {name!r} is not numeric: {value!r}") from exc
    if not math.isfinite(numeric):
        raise ValueError(f"{label} metric {name!r} is not finite: {value!r}")
    # A boolean verdict is 0 or 1; a gate on it would accept any other number.
    if unit == "bool" and numeric not in (0.0, 1.0):
        raise ValueError(f"{label} metric {name!r} is a boolean verdict and must be 0 or 1: {numeric!r}")
    return numeric
