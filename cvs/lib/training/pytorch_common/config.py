"""Config checks shared by the PyTorch training suites: GPU names, sweep selectors and thresholds."""

import re
from collections import Counter

from pydantic import TypeAdapter, ValidationError

from cvs.parsers.schemas import FiniteNumber

ALLOWED_GPU_NAMES = ("MI300X", "MI325X", "MI355X")
METRIC_PREFIX = "training."

_SPEC_KINDS = ("info", "min", "max", "max_ms", "min_tok_s", "within", "min_ratio")
_SPEC_FIELDS = ("kind", "value", "tolerance_pct", "reference")
_SPEC_REQUIRES = {
    "min": ("value",),
    "max": ("value",),
    "max_ms": ("value",),
    "min_tok_s": ("value",),
    "within": ("value", "tolerance_pct"),
    "min_ratio": ("value", "reference"),
}
_FINITE_NUMBER = TypeAdapter(FiniteNumber)


def normalize_gpu_name(value):
    name = value.strip().upper()
    if name not in ALLOWED_GPU_NAMES:
        raise ValueError(f"gpu_name must be one of {list(ALLOWED_GPU_NAMES)}, got {value!r}")
    return name


def validate_sweep_selector(sweep_names, enabled_names, sweep_labels=None):
    """Reject duplicate sweeps/labels and enabled selectors with no declared run."""
    counts = Counter(sweep_names)
    duplicates = sorted(key for key, count in counts.items() if count > 1)
    if duplicates:
        raise ValueError(f"duplicate training.sweeps names: {duplicates}")

    known = set(counts)
    unknown = sorted(ref for ref in enabled_names if ref not in known)
    if unknown:
        raise ValueError(f"training.enabled_sweep_list references unknown sweeps: {unknown} (known: {sorted(known)})")

    if sweep_labels is not None:
        label_counts = Counter(sweep_labels)
        duplicate_labels = sorted(key for key, count in label_counts.items() if count > 1)
        if duplicate_labels:
            raise ValueError(f"duplicate training.sweeps labels: {duplicate_labels}")
        collisions = sorted(known & set(sweep_labels))
        if collisions:
            raise ValueError(f"training sweep names and labels must be distinct: {collisions}")


def _is_number(value):
    try:
        _FINITE_NUMBER.validate_python(value)
    except ValidationError:
        return False
    return True


def _spec_field_problem(spec, metric_units):
    """Problem with the fields a spec (or a by_nodes entry) sets, or None."""
    if not isinstance(spec, dict):
        return "must be an object"
    unknown = sorted(set(spec) - set(_SPEC_FIELDS))
    if unknown:
        return f"has unknown field(s) {unknown}; expected some of {list(_SPEC_FIELDS)}"
    for field in ("value", "tolerance_pct"):
        if field in spec and not _is_number(spec[field]):
            return f"{field} must be a number, got {spec[field]!r}"
    if "tolerance_pct" in spec and float(spec["tolerance_pct"]) < 0:
        return f"tolerance_pct must not be negative, got {spec['tolerance_pct']!r}"
    if "kind" in spec and spec["kind"] not in _SPEC_KINDS:
        return f"has unknown kind {spec['kind']!r}; expected one of {list(_SPEC_KINDS)}"
    if "reference" in spec:
        reference = spec["reference"]
        if not (isinstance(reference, str) and reference):
            return "reference must be a metric name"
        # Verdicts look the reference up in the artifact's training.* actuals, so a name
        # outside the registry could never be satisfied and would fail every run.
        short = reference[len(METRIC_PREFIX) :] if reference.startswith(METRIC_PREFIX) else None
        if short not in metric_units:
            return f"reference {reference!r} is not a registered training metric (use training.<name>)"
    return None


def spec_problem(spec, metric_units):
    """Problem with a fully resolved spec, or None."""
    problem = _spec_field_problem(spec, metric_units)
    if problem:
        return problem
    kind = spec.get("kind")
    if kind is None:
        return "has no kind"
    absent = [field for field in _SPEC_REQUIRES.get(kind, ()) if field not in spec]
    if absent:
        return f"kind {kind!r} needs {absent}"
    return None


def threshold_spec_problems(thresholds, metric_units):
    """Every malformed cell, unknown metric or invalid spec in resolved thresholds."""
    problems = []
    for cell, specs in sorted(thresholds.items()):
        if not isinstance(specs, dict):
            problems.append(f"{cell}: must map metric names to threshold specs")
            continue
        for metric, spec in sorted(specs.items()):
            if not metric.startswith(METRIC_PREFIX) or metric[len(METRIC_PREFIX) :] not in metric_units:
                problems.append(f"{cell}: unknown metric {metric!r}")
                continue
            problem = spec_problem(spec, metric_units)
            if problem:
                problems.append(f"{cell} {metric}: {problem}")
    return problems


def resolve_node_thresholds(thresholds, num_nodes, metric_units):
    """Select each spec's ``by_nodes`` entry for this cluster's node count.

    Throughput falls as nodes are added, so one cell can carry a bound per
    topology: ``{"kind": "min", "by_nodes": {"2": {"value": 4000}}}``. The
    entry for ``num_nodes`` is merged over the spec's other fields. A node
    count with no entry keeps the spec's own ``value`` if it has one and is
    otherwise record-only, so an uncalibrated topology never gates on another
    topology's numbers.
    """
    resolved = {}
    for cell, specs in thresholds.items():
        if not isinstance(specs, dict):
            resolved[cell] = specs
            continue
        resolved[cell] = {}
        for metric, spec in specs.items():
            if not isinstance(spec, dict) or "by_nodes" not in spec:
                resolved[cell][metric] = spec
                continue
            by_nodes = spec["by_nodes"]
            # Lookup below uses str(num_nodes), so "02" would validate yet never match.
            if not isinstance(by_nodes, dict) or not all(
                isinstance(key, str) and re.fullmatch(r"[1-9][0-9]*", key) and isinstance(entry, dict)
                for key, entry in by_nodes.items()
            ):
                raise ValueError(
                    f"{cell} {metric}: by_nodes must map canonical node counts (1, 2, 16; no leading zeros) "
                    "to threshold specs"
                )
            for key, entry in by_nodes.items():
                problem = _spec_field_problem(entry, metric_units)
                if problem:
                    raise ValueError(f"{cell} {metric}: by_nodes[{key}] {problem}")
            merged = {key: value for key, value in spec.items() if key != "by_nodes"}
            # The spec's own fields are checked on every topology, before the record-only
            # fallback below can replace them: a misspelled default ("vaule") must fail
            # here, not turn the gate off on a node count with no by_nodes entry.
            problem = _spec_field_problem(merged, metric_units)
            if problem:
                raise ValueError(f"{cell} {metric}: {problem}")
            if str(num_nodes) in by_nodes:
                # A listed topology must be complete: a typo in its bound has to fail
                # validation, not quietly turn the gate off.
                merged.update(by_nodes[str(num_nodes)])
            elif "value" not in merged and merged.get("kind") != "info":
                merged = {"kind": "info"}
            resolved[cell][metric] = merged
    return resolved


def cluster_node_count(cluster_dict):
    return len((cluster_dict or {}).get("node_dict") or {}) or 1
