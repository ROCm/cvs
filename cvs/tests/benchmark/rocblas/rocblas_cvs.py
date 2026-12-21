"""rocBLAS GEMM microbenchmarking suite for CVS.

Usage:
    cvs run rocblas_cvs --cluster_file cluster.json \
        --config_file mi325x_rocblas_gemm.json

Copyright 2026 Advanced Micro Devices, Inc. All rights reserved.
"""

import pytest

from cvs.lib import globals, host_configs_rundeck
from cvs.lib.benchmark.rocblas.rocblas_installer import (
    DEFAULT_BUILD_ROOT,
    detect_rocblas_bench,
    detect_rocm_path,
)
from cvs.lib.benchmark.rocblas.rocblas_parser import best_gflops, build_rocblas_command, parse_rocblas_output
from cvs.lib.benchmark.rocblas.rocblas_thresholds import evaluate_benchmark_results
from cvs.lib.report.health_lifecycle import timed_stage
from cvs.lib.utils_lib import fail_test, update_test_result
from cvs.lib.verify_lib import verify_dmesg_for_errors

log = globals.log


def _resolve_gpu_ids(orch, configured_gpu_ids):
    """Return the list of GPU IDs to benchmark on each node."""
    if isinstance(configured_gpu_ids, list) and configured_gpu_ids:
        return [int(g) for g in configured_gpu_ids]

    out_dict = orch.exec("bash -c 'ls -d /sys/class/kfd/kfd/topology/nodes/*/gpu_id 2>/dev/null | wc -l'", timeout=30)
    counts = []
    for out in out_dict.values():
        try:
            val = int((out or "").strip())
            if val > 0:
                counts.append(val)
        except ValueError:
            pass
    gpu_count = min(counts) if counts else 1
    return list(range(gpu_count))


@pytest.fixture(scope="module")
def rocblas_bench_paths(orch, rocblas_config):
    rocm_path = detect_rocm_path(orch, rocblas_config.get("rocm_path", ""))
    build_root = rocblas_config.get("build_root", DEFAULT_BUILD_ROOT)
    paths = detect_rocblas_bench(
        orch,
        configured_path=rocblas_config.get("rocblas_bench_path", ""),
        rocm_path=rocm_path,
        build_root=build_root,
    )
    missing = [node for node, path in paths.items() if not path]
    if missing:
        pytest.fail(
            f"rocblas-bench not found on nodes: {', '.join(missing)}. "
            "Run 'cvs run install_rocblas' first or set 'rocblas_bench_path' in the config."
        )
    return paths


def _capture_rundeck(rocblas_res_dict, cluster_dict, benchmark_name, verdicts):
    if rocblas_res_dict is None:
        return
    try:
        by_node = {}
        for verdict in verdicts:
            node = verdict["node"]
            entry = by_node.setdefault(node, {"failed": False, "summaries": []})
            if verdict["status"] == "fail":
                entry["failed"] = True
            entry["summaries"].append(verdict["message"])
        records = {
            node: host_configs_rundeck.build_node_record(
                "fail" if info["failed"] else "pass",
                items_summary="; ".join(info["summaries"]),
            )
            for node, info in by_node.items()
        }
        meta = host_configs_rundeck.make_meta(cluster_dict, "rocblas_cvs")
        host_configs_rundeck.record_group(rocblas_res_dict, benchmark_name, records, meta=meta)
    except Exception as exc:
        log.warning("rocBLAS '%s': could not capture Run Deck results: %s", benchmark_name, exc)


def test_rocblas_benchmark(
    orch,
    rocblas_config,
    rocblas_thresholds,
    rocblas_bench_paths,
    benchmark_name,
    rocblas_res_dict,
    cluster_dict,
    lifecycle,
):
    """Run one configured rocblas-bench case across nodes and GPUs and check its GFLOPS threshold."""
    globals.error_list = []
    spec = rocblas_config["benchmarks"][benchmark_name]
    gpu_ids = _resolve_gpu_ids(orch, rocblas_config.get("gpu_ids", [0]))
    repeat_runs = max(1, int(rocblas_config.get("repeat_runs", 3)))
    hot_iters = spec.get("hot_iters", rocblas_config.get("hot_iters", 10))
    cold_iters = spec.get("cold_iters", rocblas_config.get("cold_iters", 2))
    timeout = int(rocblas_config.get("timeout_seconds", 300))
    env_vars = rocblas_config.get("env_vars") or {}
    enforce = bool(rocblas_config.get("enforce_thresholds", True))

    start_time = orch.exec('date +"%a %b %e %H:%M:%S"', timeout=30)

    node_gpu_runs = {node: {gpu_id: [] for gpu_id in gpu_ids} for node in rocblas_bench_paths}
    with timed_stage(lifecycle, benchmark_name):
        for gpu_id in gpu_ids:
            for run_idx in range(repeat_runs):
                cmd_by_node = {
                    node: build_rocblas_command(
                        bench_bin,
                        spec,
                        gpu_id=gpu_id,
                        hot_iters=hot_iters,
                        cold_iters=cold_iters,
                        env_vars=env_vars,
                    )
                    for node, bench_bin in rocblas_bench_paths.items()
                }
                unique_cmds = set(cmd_by_node.values())
                if len(unique_cmds) == 1:
                    out_dict = orch.exec(next(iter(unique_cmds)), timeout=timeout)
                else:
                    out_dict = {}
                    for node, cmd in cmd_by_node.items():
                        out_dict.update(orch.exec(cmd, timeout=timeout, hosts=[node]))

                for node, output in out_dict.items():
                    rows = parse_rocblas_output(output or "")
                    node_gpu_runs[node][gpu_id].append(rows)
                    log.info(
                        "rocBLAS %s on %s GPU %d (run %d/%d): %s GFLOPS",
                        benchmark_name,
                        node,
                        gpu_id,
                        run_idx + 1,
                        repeat_runs,
                        best_gflops([rows]),
                    )

    end_time = orch.exec('date +"%a %b %e %H:%M:%S"', timeout=30)
    verify_dmesg_for_errors(orch, start_time, end_time, till_end_flag=False)

    node_gpu_peak = {
        node: {gpu_id: best_gflops(runs) for gpu_id, runs in gpu_map.items()} for node, gpu_map in node_gpu_runs.items()
    }
    verdicts, failures = evaluate_benchmark_results(
        benchmark_name,
        node_gpu_peak,
        rocblas_thresholds,
        enforce=enforce,
    )
    _capture_rundeck(rocblas_res_dict, cluster_dict, benchmark_name, verdicts)
    for verdict in verdicts:
        log.info("rocBLAS verdict [%s]: %s", verdict["status"], verdict["message"])
    for failure in failures:
        fail_test(failure)

    update_test_result()
