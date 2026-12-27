"""Configuration and threshold loaders for the rocBLAS benchmark suite.

Copyright 2026 Advanced Micro Devices, Inc. All rights reserved.
"""

import json
import os

from cvs.lib.utils.placeholders import find_placeholders
from cvs.lib.utils_lib import resolve_test_config_placeholders

# These fields are detected at runtime when they are empty or still hold a placeholder.
_AUTODETECT_FIELDS = frozenset({"rocm_path", "rocblas_bench_path", "git_ref"})


def _validate_no_unresolved_placeholders(data, prefix=""):
    """Raise ValueError if any non-autodetect field still has a placeholder."""
    bad = []
    for path in find_placeholders(data):
        leaf = path.split(".")[-1]
        if leaf in _AUTODETECT_FIELDS:
            continue
        full_path = f"{prefix}.{path}" if prefix else path
        bad.append(full_path)
    if bad:
        raise ValueError("Unresolved configuration placeholders: " + ", ".join(bad))


def load_rocblas_config(config_path, cluster_dict=None):
    """Load and validate a rocBLAS benchmark JSON config file."""
    with open(config_path, encoding="utf-8") as handle:
        raw = json.load(handle)

    section = raw.get("rocblas", raw)
    if not isinstance(section, dict):
        raise ValueError(f"Expected a JSON object in {config_path}")

    if cluster_dict is not None:
        section = resolve_test_config_placeholders(section, cluster_dict)

    _validate_no_unresolved_placeholders(section)

    benchmarks = section.get("benchmarks")
    if not isinstance(benchmarks, dict) or not benchmarks:
        raise ValueError(f"rocBLAS config {config_path} must define a non-empty 'benchmarks' mapping")

    for name, spec in benchmarks.items():
        if not isinstance(spec, dict):
            raise ValueError(f"Benchmark {name!r} must be a JSON object")
        has_args = bool(spec.get("args"))
        has_yaml = bool(spec.get("yaml_file"))
        if not has_args and not has_yaml:
            raise ValueError(f"Benchmark {name!r} must specify either 'args' or 'yaml_file'")

    section["_config_dir"] = os.path.dirname(os.path.abspath(config_path))
    return section


def load_rocblas_thresholds(config_dict):
    """Load the sibling threshold JSON referenced by ``threshold_json``, if any."""
    threshold_file = config_dict.get("threshold_json")
    if not threshold_file:
        return {}

    if not os.path.isabs(threshold_file):
        base_dir = config_dict.get("_config_dir", "")
        threshold_file = os.path.join(base_dir, threshold_file)

    if not os.path.isfile(threshold_file):
        raise FileNotFoundError(f"rocBLAS threshold file not found: {threshold_file}")

    with open(threshold_file, encoding="utf-8") as handle:
        raw = json.load(handle)

    _validate_no_unresolved_placeholders(raw, prefix="thresholds")
    expected = raw.get("expected_results", raw)
    if not isinstance(expected, dict):
        raise ValueError(f"Expected a JSON object for 'expected_results' in {threshold_file}")
    return expected
