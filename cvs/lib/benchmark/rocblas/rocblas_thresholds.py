"""Threshold evaluation for rocBLAS microbenchmark results.

Copyright 2026 Advanced Micro Devices, Inc. All rights reserved.
"""


def threshold_for_benchmark(thresholds, benchmark_name):
    """Return the ``min_gflops`` floor for ``benchmark_name``, or None if ungated."""
    if not thresholds:
        return None
    entry = thresholds.get(benchmark_name)
    if entry is None:
        return None
    if isinstance(entry, dict):
        val = entry.get("min_gflops")
        return float(val) if val is not None else None
    return float(entry)


def evaluate_benchmark_results(benchmark_name, node_gpu_gflops, thresholds, enforce=True):
    """Evaluate measured per-node, per-GPU GFLOPS against an optional threshold.

    ``node_gpu_gflops`` maps ``node -> {gpu_id: peak_gflops_or_None}``.
    When no threshold is configured (or ``enforce`` is False), measurements are
    recorded with status ``"report_only"`` and never fail the gate.
    """
    min_gflops = threshold_for_benchmark(thresholds, benchmark_name)
    verdicts = []
    failures = []

    for node, gpu_map in sorted(node_gpu_gflops.items()):
        for gpu_id, measured in sorted(gpu_map.items()):
            if measured is None:
                msg = f"{node} GPU {gpu_id}: no GFLOPS parsed for {benchmark_name}"
                verdicts.append(
                    {
                        "node": node,
                        "gpu_id": gpu_id,
                        "benchmark": benchmark_name,
                        "measured_gflops": None,
                        "min_gflops": min_gflops,
                        "status": "fail",
                        "message": msg,
                    }
                )
                failures.append(msg)
                continue

            if min_gflops is None or not enforce:
                verdicts.append(
                    {
                        "node": node,
                        "gpu_id": gpu_id,
                        "benchmark": benchmark_name,
                        "measured_gflops": measured,
                        "min_gflops": min_gflops,
                        "status": "report_only",
                        "message": f"{measured:.1f} GFLOPS (report-only)",
                    }
                )
                continue

            passed = measured >= min_gflops
            msg = (
                f"{node} GPU {gpu_id}: {benchmark_name} achieved {measured:.1f} GFLOPS "
                f"({'>=' if passed else '<'} {min_gflops:.1f} GFLOPS)"
            )
            verdicts.append(
                {
                    "node": node,
                    "gpu_id": gpu_id,
                    "benchmark": benchmark_name,
                    "measured_gflops": measured,
                    "min_gflops": min_gflops,
                    "status": "pass" if passed else "fail",
                    "message": msg,
                }
            )
            if not passed:
                failures.append(msg)

    return verdicts, failures
