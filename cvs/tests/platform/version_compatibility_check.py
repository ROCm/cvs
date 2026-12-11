'''
Copyright 2026 Advanced Micro Devices, Inc.
All rights reserved.

Platform version drift and version-matrix compliance.

Drift compares every node with a reference node (the head node unless
version_drift_reference names another host). Compliance compares each node
with the version matrix. The expected-values check compares each node with
the values set in the file named by expected_values_file, only when it is
set; a blank value in it is not checked. The three results are separate
from the host-config checks.
'''

import json
import os
import shutil
import tempfile

import pytest

from cvs.lib import globals, host_configs_rundeck, version_matrix
from cvs.lib.report.health_lifecycle import HealthLifecycle, timed_stage
from cvs.lib.utils_lib import (
    fail_test,
    omit_doc_config_keys,
    resolve_cluster_config_placeholders,
    resolve_test_config_placeholders,
    update_test_result,
)

log = globals.log

INVENTORY_STAGE = 'inventory_collection'


@pytest.fixture(scope='module')
def cluster_file(pytestconfig):
    return pytestconfig.getoption('cluster_file')


@pytest.fixture(scope='module')
def config_file(pytestconfig):
    return pytestconfig.getoption('config_file')


@pytest.fixture(scope='module')
def cluster_dict(cluster_file):
    with open(cluster_file, encoding='utf-8') as handle:
        loaded = json.load(handle)
    loaded = resolve_cluster_config_placeholders(loaded)
    log.info('%s', loaded)
    return loaded


@pytest.fixture(scope='module')
def config_dict(config_file, cluster_dict):
    with open(config_file, encoding='utf-8') as handle:
        loaded = json.load(handle)
    config = omit_doc_config_keys(loaded['version'])
    config = resolve_test_config_placeholders(config, cluster_dict)
    log.info('%s', config)
    return config


@pytest.fixture(scope='module')
def lifecycle():
    return HealthLifecycle()


@pytest.fixture(scope='module')
def version_res_dict():
    '''Per-node drift and compliance records. The deck profile names this fixture.'''
    return {}


_SUMMARY_MARKUP = {'PASS': {'green': True}, 'FAIL': {'red': True}, 'WARN': {'yellow': True}, 'SKIP': {}}


class VersionSummary:
    '''Prints the result of every check at the end of the run, including checks that passed.

    Pytest shows captured logs only for failed tests, so a passing matrix or
    expected-values check would otherwise leave no line beside a failing drift check.
    '''

    def __init__(self, run):
        self.run = run

    def pytest_terminal_summary(self, terminalreporter):
        terminalreporter.write_sep('=', 'version compatibility summary')
        for status, text in version_matrix.terminal_summary_lines(self.run):
            terminalreporter.write_line(f'{status:<4}  {text}', **_SUMMARY_MARKUP[status])


@pytest.fixture(scope='module')
def version_run(orch, config_dict, pytestconfig, lifecycle):
    '''One inventory for every check; its wall clock is the deck's only timed stage.'''
    try:
        with timed_stage(lifecycle, INVENTORY_STAGE):
            run = version_matrix.prepare_version_run(orch, config_dict)
    except version_matrix.SetupError as exc:
        pytest.fail(str(exc))
    # Not unregistered at teardown: pytest prints its terminal summary after module fixtures are gone.
    pytestconfig.pluginmanager.register(VersionSummary(run))
    return run


def _attach_version_page(run, request):
    '''Link the version page from a test item. A module fixture's node has no user_properties.'''
    if request is None or run.get('page_attached'):
        return
    manager = getattr(getattr(request, 'config', None), '_html_report_manager', None)
    if manager is None:
        return
    directory = tempfile.mkdtemp(prefix='cvs-version-')
    try:
        html_path = os.path.join(directory, 'version_compatibility.html')
        json_path = os.path.join(directory, 'version_inventory.json')
        with open(html_path, 'w', encoding='utf-8') as handle:
            handle.write(version_matrix.render_version_page(run))
        with open(json_path, 'w', encoding='utf-8') as handle:
            handle.write(version_matrix.render_inventory_json(run))
        manager.add_html_to_report(html_path, link_name='Version compatibility', request=request)
        manager.add_html_to_report(
            json_path, link_name='Version inventory', request=request, dest_name='version_inventory.json'
        )
        run['page_attached'] = True
    except Exception as exc:
        log.warning('Version compatibility page was not attached: %s', exc)
    finally:
        # add_html_to_report copies each file before it returns, so the temp directory can go now.
        shutil.rmtree(directory, ignore_errors=True)


def _capture(version_res_dict, cluster_dict, group, records, version):
    if version_res_dict is None:
        return
    try:
        meta = host_configs_rundeck.make_meta(cluster_dict, 'version_compatibility_check', version)
        host_configs_rundeck.record_group(version_res_dict, group, records, meta=meta)
    except Exception as exc:
        log.warning("Version compatibility '%s': could not capture Run Deck results: %s", group, exc)


def _rocm_version(run):
    reference = run['drift']['reference']
    return (run['inventories'].get(reference) or {}).get('rocm')


def _fail_unreachable(run):
    for message in version_matrix.unreachable_messages(run['unreachable']):
        fail_test(message)


def test_check_version_drift(version_run, version_res_dict, cluster_dict, request):
    '''Fail when any node differs from the reference, or devices on one node disagree.

    A node the suite could not connect to fails here and is left out of the comparison.
    If the reference node is unreachable, no node can be compared and every node fails.
    '''
    _attach_version_page(version_run, request)
    globals.error_list = []
    log.info('Testcase check version drift')
    records = version_matrix.drift_records(version_run['drift'])
    records.update(version_matrix.unreachable_records(version_run['unreachable']))
    _capture(version_res_dict, cluster_dict, 'version_drift', records, _rocm_version(version_run))
    log.info(version_matrix.drift_summary(version_run['drift']))
    for message in version_run['drift']['messages']:
        fail_test(message)
    _fail_unreachable(version_run)
    update_test_result()


def test_check_version_matrix(version_run, version_res_dict, cluster_dict, request):
    '''Fail nodes that are not compliant, unsupported, or unreadable, unless enforcement is off.

    Skipped when the matrix has no BKC rows. A deprecated full match is a warning. So is a
    node whose devices report different values that the matrix all allows.
    '''
    _attach_version_page(version_run, request)
    globals.error_list = []
    log.info('Testcase check version matrix')
    compliance = version_run['compliance']
    records = version_matrix.compliance_records(compliance, version_run['inventories'])
    if not compliance.get('skipped'):
        records.update(version_matrix.unreachable_records(version_run['unreachable']))
    _capture(version_res_dict, cluster_dict, 'version_matrix', records, _rocm_version(version_run))
    if compliance.get('skipped'):
        pytest.skip(compliance['skipped'])
    for node, verdict in compliance['nodes'].items():
        if verdict['verdict'] == 'Compliant, deprecated':
            log.warning('%s matches deprecated BKC %s', node, verdict['bkc_id'])
        for message in verdict.get('warnings') or []:
            log.warning('%s %s', node, message)
    log.info(version_matrix.compliance_summary(compliance, version_run['enforce']))
    if version_run['enforce']:
        for message in compliance['messages']:
            fail_test(message)
    _fail_unreachable(version_run)
    update_test_result()


def test_check_expected_values(version_run, version_res_dict, cluster_dict, request):
    '''Fail a node that differs from an expected value that is set.

    Skipped when expected_values_file is blank or every value in it is blank.
    '''
    _attach_version_page(version_run, request)
    globals.error_list = []
    log.info('Testcase check expected values')
    result = version_run['golden']
    records = version_matrix.golden_records(result, version_run['inventories'])
    if not result.get('skipped'):
        records.update(version_matrix.unreachable_records(version_run['unreachable']))
    _capture(version_res_dict, cluster_dict, 'expected_values', records, _rocm_version(version_run))
    if result.get('skipped'):
        pytest.skip(result['skipped'])
    log.info(version_matrix.golden_summary(result))
    for message in result['messages']:
        fail_test(message)
    _fail_unreachable(version_run)
    update_test_result()
