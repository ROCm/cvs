"""Installer suite to provision rocblas-bench against the node's installed ROCm.

Usage:
    cvs run install_rocblas --cluster_file cluster.json \
        --config_file mi325x_rocblas_gemm.json

Copyright 2026 Advanced Micro Devices, Inc. All rights reserved.
"""

from cvs.lib import globals
from cvs.lib.benchmark.rocblas.rocblas_installer import (
    DEFAULT_BUILD_ROOT,
    DEFAULT_GIT_REF,
    DEFAULT_REPO_URL,
    build_install_command,
    detect_rocblas_bench,
    detect_rocm_path,
    is_autodetect,
)
from cvs.lib.utils_lib import fail_test, update_test_result

log = globals.log


def test_install_rocblas(orch, rocblas_config):
    """Ensure rocblas-bench is present on every node, building clients-only if missing."""
    globals.error_list = []
    rocm_path = detect_rocm_path(orch, rocblas_config.get("rocm_path", ""))
    build_root = rocblas_config.get("build_root", DEFAULT_BUILD_ROOT)
    existing = detect_rocblas_bench(
        orch,
        configured_path=rocblas_config.get("rocblas_bench_path", ""),
        rocm_path=rocm_path,
        build_root=build_root,
    )
    missing = [node for node, path in existing.items() if not path]
    if not missing:
        log.info("rocblas-bench already available on all nodes: %s", existing)
        update_test_result()
        return

    repo_url = rocblas_config.get("repo_url") or DEFAULT_REPO_URL
    git_ref = rocblas_config.get("git_ref", "")
    if is_autodetect(git_ref):
        git_ref = DEFAULT_GIT_REF
    install_timeout = int(rocblas_config.get("install_timeout_seconds", 600))

    cmd = build_install_command(
        rocm_path=rocm_path,
        build_root=build_root,
        repo_url=repo_url,
        git_ref=git_ref,
    )
    log.info("Building rocblas-bench clients-only on nodes %s against %s", missing, rocm_path)
    out_dict = orch.exec(cmd, timeout=install_timeout, detailed=True)
    for node, info in out_dict.items():
        if info.get("exit_code") != 0:
            fail_test(f"Failed to build rocblas-bench on {node}: {info.get('stderr') or info.get('stdout')}")

    after = detect_rocblas_bench(
        orch,
        configured_path=rocblas_config.get("rocblas_bench_path", ""),
        rocm_path=rocm_path,
        build_root=build_root,
    )
    for node, path in after.items():
        if not path:
            fail_test(f"rocblas-bench still not found on {node} after install")
        else:
            log.info("rocblas-bench ready on %s: %s", node, path)

    update_test_result()
