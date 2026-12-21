"""Module-scoped fixtures for the rocBLAS benchmark and installer suites.

Copyright 2026 Advanced Micro Devices, Inc. All rights reserved.
"""

import json

import pytest

from cvs.lib.benchmark.rocblas.rocblas_config import load_rocblas_config, load_rocblas_thresholds
from cvs.lib.report.health_lifecycle import HealthLifecycle
from cvs.lib.utils_lib import resolve_cluster_config_placeholders


@pytest.fixture(scope="module")
def cluster_dict(pytestconfig):
    path = pytestconfig.getoption("cluster_file")
    if not path:
        pytest.fail("--cluster_file is required")
    with open(path, encoding="utf-8") as source:
        return resolve_cluster_config_placeholders(json.load(source))


@pytest.fixture(scope="module")
def rocblas_config(pytestconfig, cluster_dict):
    path = pytestconfig.getoption("config_file")
    if not path:
        pytest.fail("--config_file is required")
    try:
        return load_rocblas_config(path, cluster_dict)
    except (OSError, ValueError) as exc:
        pytest.fail(str(exc))


@pytest.fixture(scope="module")
def rocblas_thresholds(rocblas_config):
    try:
        return load_rocblas_thresholds(rocblas_config)
    except (OSError, ValueError) as exc:
        pytest.fail(str(exc))


@pytest.fixture(scope="module")
def lifecycle():
    return HealthLifecycle()


@pytest.fixture(scope="module")
def rocblas_res_dict():
    return {}


def pytest_generate_tests(metafunc):
    if "benchmark_name" not in metafunc.fixturenames:
        return
    config_path = metafunc.config.getoption("config_file")
    if not config_path:
        metafunc.parametrize("benchmark_name", [])
        return
    with open(config_path, encoding="utf-8") as handle:
        raw = json.load(handle)
    section = raw.get("rocblas", raw)
    names = list((section.get("benchmarks") or {}).keys())
    metafunc.parametrize("benchmark_name", names)
