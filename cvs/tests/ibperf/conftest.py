'''
Copyright 2026 Advanced Micro Devices, Inc.
All rights reserved. This notice is intended as a precaution against inadvertent publication and does not imply publication or any waiver of confidentiality.
The year included in the foregoing notice is the year of creation of the work.
All code contained here is Property of Advanced Micro Devices, Inc.
'''

import json
import re
from types import SimpleNamespace

import pytest

from cvs.core.orchestrators.factory import OrchestratorConfig, OrchestratorFactory
from cvs.lib import acceptance_profile, globals, ibperf_lib, ibperf_reporting
from cvs.lib.utils_lib import resolve_cluster_config_placeholders, resolve_test_config_placeholders

log = globals.log
_RESULTS_KEY = pytest.StashKey[dict]()


@pytest.fixture(scope="module")
def cluster_dict(pytestconfig):
    cluster_file = pytestconfig.getoption("cluster_file")
    if not cluster_file:
        pytest.fail("--cluster_file is required")
    with open(cluster_file) as fp:
        d = resolve_cluster_config_placeholders(json.load(fp))
    log.info('Loaded cluster config: %d nodes, user=%s', len(d.get('node_dict', {})), d.get('username'))
    log.debug('Cluster config: %s', d)
    return d


@pytest.fixture(scope="module")
def config_dict(pytestconfig, cluster_dict):
    config_file = pytestconfig.getoption("config_file")
    if not config_file:
        pytest.fail("--config_file is required")
    with open(config_file) as fp:
        d = resolve_test_config_placeholders(json.load(fp)['ibperf'], cluster_dict)
    try:
        d = acceptance_profile.apply_ibperf_profile(d)
    except acceptance_profile.AcceptanceProfileError as error:
        pytest.fail(str(error), pytrace=False)
    log.info(
        'Loaded ibperf config: install_dir=%s, msg_sizes=%s, qp_counts=%s, bw_tests=%s, lat_tests=%s',
        d.get('install_dir'),
        d.get('msg_size_list'),
        d.get('qp_count_list'),
        d.get('ib_bw_test_list'),
        d.get('ib_lat_test_list'),
    )
    if re.search('True', d.get('verify_bw', ''), re.I):
        for path in ibperf_lib.find_unmatched_thresholds(
            d.get('expected_results', {}), d.get('msg_size_list', []), d.get('qp_count_list', [])
        ):
            log.warning(
                'expected_results.%s is not covered by msg_size_list/qp_count_list and will not be checked', path
            )
    path_types = ibperf_lib.configured_path_types(d)
    ibperf_lib.configured_sweep_mode(d)
    ibperf_lib.configured_nic_link_speed(d)
    path_bars = ibperf_lib.resolve_path_bars(d)
    # Without an explicit path_type_list only the default path runs, so the other shipped bars are not a mistake.
    if 'path_type_list' in d:
        for path in ibperf_lib.find_unused_path_bars(path_bars, path_types):
            log.warning('path_bars.%s is not in path_type_list %s and will not be checked', path, path_types)
    log.debug('Ibperf config: %s', d)
    return d


@pytest.fixture(scope="module")
def lifecycle():
    """Per-module container state: ``failed`` skips the tests after a failed launch,
    ``torn_down`` stops the orch fixture's leak guard once test_teardown_containers ran."""
    return SimpleNamespace(failed=False, torn_down=False)


@pytest.fixture(autouse=True)
def skip_after_failed_launch(request, lifecycle):
    if lifecycle.failed and request.node.name != 'test_teardown_containers':
        pytest.skip('ibperf container launch failed')


def launch_containers(orch, lifecycle):
    """No setup_sshd(): perftest pairs connect over TCP without MPI."""
    if orch.orchestrator_type != 'container':
        pytest.skip('baremetal orchestrator: no container to launch')
    lifecycle.failed = True
    if not orch.setup_containers():
        pytest.fail('setup_containers() returned False')
    lifecycle.failed = False


def teardown_containers(orch, lifecycle):
    lifecycle.torn_down = True
    if orch.orchestrator_type != 'container':
        pytest.skip('baremetal orchestrator: no container to tear down')
    if not orch.teardown_containers():
        pytest.fail('teardown_containers() returned False')


def close_orch(o, lifecycle):
    try:
        if o.orchestrator_type == 'container' and not lifecycle.torn_down:
            log.info('orch fixture leak-guard: tearing down containers (test_teardown_containers did not run)')
            o.teardown_containers()
    finally:
        o.close()


@pytest.fixture(scope="module")
def orch(cluster_dict, lifecycle):
    """Suite-local orchestrator over every cluster node for installation and verification."""
    node_dict = cluster_dict['node_dict']
    if len(node_dict) < 2:
        raise ValueError('At least 2 nodes are required to run this test')
    cfg = OrchestratorConfig.from_configs({**cluster_dict, 'node_dict': node_dict}, {})
    o = OrchestratorFactory.create_orchestrator(log, cfg)
    yield o
    close_orch(o, lifecycle)


@pytest.fixture(scope="module")
def cvs_results_dict(request):
    """The Run Deck store, shared with pytest_runtest_makereport whichever of them needs it first."""
    return request.config.stash.setdefault(_RESULTS_KEY, {})


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    """Record every failed or errored test in the Run Deck, so a test the deck does not chart still fails it."""
    outcome = yield
    report = outcome.get_result()
    if report.failed:
        reason = call.excinfo.exconly() if call.excinfo else report.outcome
        results = item.config.stash.setdefault(_RESULTS_KEY, {})
        ibperf_reporting.record_test_failure(results, item.name, report.when, reason)


@pytest.fixture(scope="module")
def ibperf_variant_config(config_dict, orch):
    """Run-card fields for the ibperf Run Deck; the tests add dmabuf and nic_count once probed."""
    return {
        'hosts': list(orch.hosts),
        'node_count': len(orch.hosts),
        'ib_bw_test_list': ibperf_lib.configured_bw_tests(config_dict),
        'ib_lat_test_list': ibperf_lib.configured_lat_tests(config_dict),
        'msg_size_list': config_dict.get('msg_size_list'),
        'qp_count_list': config_dict.get('qp_count_list'),
        'duration': config_dict.get('duration'),
        'expected_results': config_dict.get('expected_results'),
        'verify_bw': config_dict.get('verify_bw'),
        'path_type_list': ibperf_lib.configured_path_types(config_dict),
        'sweep_mode': ibperf_lib.configured_sweep_mode(config_dict),
        'path_bars': ibperf_lib.resolve_path_bars(config_dict),
        'nic_link_speed': ibperf_lib.configured_nic_link_speed(config_dict),
    }
