"""Parser and command builder for rocblas-bench output.

Copyright 2026 Advanced Micro Devices, Inc. All rights reserved.
"""

import re
import shlex

_CSV_SPLIT_RE = re.compile(r",\s*(?![^()]*\))")


def parse_rocblas_output(stdout):
    """Parse CSV header/data row pairs emitted by rocblas-bench.

    Returns a list of dicts containing at least ``gflops`` (float) and ``us``
    (float), plus ``gb_s`` (float) when ``rocblas-GB/s`` is present and ``raw``
    mapping column names to string values.
    """
    rows = []
    lines = stdout.splitlines()
    for idx, line in enumerate(lines):
        if "rocblas-Gflops" not in line or idx + 1 >= len(lines):
            continue
        header_cols = [col.strip() for col in line.split(",")]
        data_line = lines[idx + 1].strip()
        if not data_line or "rocblas-Gflops" in data_line:
            continue
        values = [val.strip() for val in _CSV_SPLIT_RE.split(data_line)]
        if len(values) != len(header_cols):
            continue
        col_map = dict(zip(header_cols, values))
        try:
            gflops = float(col_map["rocblas-Gflops"])
            us = float(col_map["us"])
        except (KeyError, ValueError):
            continue
        entry = {"gflops": gflops, "us": us, "raw": col_map}
        if "rocblas-GB/s" in col_map:
            try:
                entry["gb_s"] = float(col_map["rocblas-GB/s"])
            except ValueError:
                pass
        rows.append(entry)
    return rows


def best_gflops(runs):
    """Return the maximum GFLOPS across a sequence of parsed row lists, or None."""
    peak = None
    for rows in runs:
        for row in rows:
            val = row.get("gflops")
            if val is not None and (peak is None or val > peak):
                peak = val
    return peak


def build_rocblas_command(bench_bin, spec, gpu_id=0, hot_iters=None, cold_iters=None, env_vars=None):
    """Build a shell command string to run one rocblas-bench invocation on ``gpu_id``."""
    parts = [f"ROCR_VISIBLE_DEVICES={shlex.quote(str(gpu_id))}"]
    if env_vars:
        for key, val in sorted(env_vars.items()):
            parts.append(f"{key}={shlex.quote(str(val))}")

    parts.append(shlex.quote(bench_bin))

    yaml_file = spec.get("yaml_file")
    if yaml_file:
        parts.extend(["--yaml", shlex.quote(yaml_file), "--log_datatype"])
    else:
        raw_args = spec.get("args", [])
        if isinstance(raw_args, str):
            parts.append(raw_args)
        else:
            parts.extend(shlex.quote(str(arg)) for arg in raw_args)

    if hot_iters is not None and "-i" not in str(spec.get("args", "")) and "--iters" not in str(spec.get("args", "")):
        parts.extend(["-i", str(int(hot_iters))])
    if (
        cold_iters is not None
        and "-j" not in str(spec.get("args", ""))
        and "--cold_iters" not in str(spec.get("args", ""))
    ):
        parts.extend(["-j", str(int(cold_iters))])

    return " ".join(parts)
