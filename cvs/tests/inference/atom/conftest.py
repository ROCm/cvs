'''
Copyright 2025 Advanced Micro Devices, Inc.
All rights reserved.
'''

import json
import os
import shlex

import pytest

from cvs.core.orchestrators.factory import OrchestratorConfig, OrchestratorFactory
from cvs.lib import globals
from cvs.lib.inference.utils.inference_suite_lifecycle import (
    InferenceLifecycle,
    sort_lifecycle_items,
)
from cvs.lib.inference.atom.atom_config_loader import atom_container_block, resolved_atom_image_pin
from cvs.lib.inference.atom.atom_inference_config import load_inference_config
from cvs.lib.inference.atom.atom_dmesg import capture_dmesg_timestamp
from cvs.lib.inference.atom.hf_token_redaction import install_hf_token_log_redaction
from cvs.lib.utils_lib import resolve_cluster_config_placeholders

log = globals.log


def _resolve_config_profile(pytestconfig):
    profile = pytestconfig.getoption("config_profile", default=None)
    if not profile:
        profile = os.environ.get("CVS_CONFIG_PROFILE")
    return (profile or "").strip() or None


def _log_variant_run_card(variant_config, config_profile=None):
    rc = variant_config.run_card
    parts = [
        f"gpu_arch={variant_config.gpu_arch}",
        f"driver={variant_config.atom.driver}",
        f"model={variant_config.model.id}",
    ]
    if config_profile:
        parts.append(f"profile={config_profile}")
    atom_args = variant_config.atom.atom_args
    if atom_args:
        parts.append(f"atom_args={len(atom_args)} tokens")
    image = resolved_atom_image_pin(variant_config)
    if image:
        parts.append(f"image={image}")
    if rc.upstream_run_url:
        parts.append(f"upstream_run={rc.upstream_run_url}")
    if rc.notes:
        parts.append(f"notes={rc.notes}")
    nnodes = variant_config.server_params.nnodes or 1
    if nnodes > 1:
        parts.append(f"nnodes={nnodes}")
        parts.append(f"pp={variant_config.server_params.pp}")
    log.info("ATOM run card: %s", "; ".join(parts))


@pytest.fixture(scope="module", autouse=True)
def _emit_variant_run_card(variant_config, config_profile):
    """Log the variant run card once per module (not once per sweep cell)."""
    _log_variant_run_card(variant_config, config_profile)


@pytest.fixture(scope="module")
def config_profile(pytestconfig):
    return _resolve_config_profile(pytestconfig)


LIFECYCLE_RANK = {
    "test_launch_container": 0,
    "test_support_matrix_gate": 1,
    "test_setup_sshd": 2,
    "test_discover_topology": 3,
    "test_model_fetch": 4,
    "test_openai_compatible_smoke": 5,
    "test_server_health": 5,
    "test_atom_inference": 6,
    "test_cell_metrics": 7,
    "test_accuracy_eval": 8,
    "test_atom_long_context_accuracy": 8,
    "test_atom_mtp_quality": 8,
    "test_atom_quant_parity": 8,
    "test_verify_dmesg": 9,
    "test_print_results_table": 9,
    "test_teardown": 10,
}


@pytest.fixture(scope="module", autouse=True)
def _capture_dmesg_start(orch, variant_config, lifecycle):
    if variant_config.platform.dmesg_scan:
        lifecycle.dmesg_start = capture_dmesg_timestamp(orch)
    yield


@pytest.fixture(scope="module")
def cluster_dict(pytestconfig):
    cluster_file = pytestconfig.getoption("cluster_file")
    if not cluster_file:
        pytest.fail("--cluster_file is required")
    with open(cluster_file) as fp:
        d = json.load(fp)
    return resolve_cluster_config_placeholders(d)


@pytest.fixture(scope="module")
def variant_config(pytestconfig, cluster_dict, config_profile):
    config_file = pytestconfig.getoption("config_file")
    if not config_file:
        pytest.fail("--config_file is required")
    return load_inference_config(config_file, cluster_dict, profile=config_profile)


@pytest.fixture(scope="module")
def lifecycle():
    return InferenceLifecycle()


def _require_hf_token_on_nodes(orch, path):
    # ``test -s`` alone is true for the empty directory docker creates when the file is missing.
    quoted = shlex.quote(path)
    out = orch.exec_on_host(f"test -f {quoted} && test -s {quoted}", detailed=True, timeout=30)
    missing = sorted(host for host, result in out.items() if result.get("exit_code") != 0)
    if missing:
        pytest.fail(f"HF token file missing or empty on {missing}: {path}")


@pytest.fixture(scope="module")
def orch(cluster_dict, variant_config, lifecycle):
    # also injects atom.env — do not replace with .container.model_dump()
    container_block = atom_container_block(cluster_dict.get("container", {}), variant_config)
    testsuite_config = {
        "orchestrator": "container",
        "container": container_block,
    }
    cfg = OrchestratorConfig.from_configs(cluster_dict, testsuite_config)
    o = OrchestratorFactory.create_orchestrator(log, cfg)
    try:
        _require_hf_token_on_nodes(o, variant_config.paths.hf_token_file)
        yield o
        if not lifecycle.torn_down:
            log.info("orch fixture leak-guard: tearing down ATOM containers")
            o.teardown_containers()
    finally:
        o.close()


@pytest.fixture(scope="module")
def hf_token(variant_config):
    path = variant_config.paths.hf_token_file
    if not os.path.isfile(path) or os.path.getsize(path) == 0:
        pytest.skip(f"hf_token file missing: {path}")
    # The container reads the bind mount. Returning the file contents would put
    # the secret in pytest failure reports.
    return ""


@pytest.fixture(scope="module")
def server_session():
    """Tracks the active server session key to allow reuse across sweep cells when reuse_server_across_sweep=true."""
    return {"key": None}


@pytest.fixture(scope="module")
def cvs_results_dict():
    return {}


@pytest.fixture(scope="module")
def inf_res_dict(cvs_results_dict):
    """Same dict as ``cvs_results_dict`` so existing cell tests fill the report store."""
    return cvs_results_dict


def pytest_configure(config):
    del config
    install_hf_token_log_redaction()


def pytest_collection_modifyitems(items):
    sort_lifecycle_items(items, LIFECYCLE_RANK)
