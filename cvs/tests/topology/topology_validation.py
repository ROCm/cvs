"""Validate cluster GPU-to-backend-NIC topology."""

import json
import os
import tempfile

import pytest

from cvs.lib import globals
from cvs.lib.report.health_lifecycle import HealthLifecycle, timed_stage
from cvs.lib.utils_lib import *
from cvs.lib.topology import inventory as topo_inventory
from cvs.lib.topology import pairing as topo_pairing
from cvs.lib.topology import report as topo_report
from cvs.lib.topology import rails as topo_rails
from cvs.lib.topology import settings as topo_settings

log = globals.log


@pytest.fixture(scope='module')
def cluster_file(pytestconfig):
    return pytestconfig.getoption('cluster_file')


@pytest.fixture(scope='module')
def config_file(pytestconfig):
    return pytestconfig.getoption('config_file')


@pytest.fixture(scope='module')
def cluster_dict(cluster_file):
    with open(cluster_file, encoding='utf-8') as stream:
        return resolve_cluster_config_placeholders(json.load(stream))


@pytest.fixture(scope='module')
def config_dict(config_file, cluster_dict):
    with open(config_file, encoding='utf-8') as stream:
        full = json.load(stream)
    if 'topology_validation' not in full:
        raise ValueError('Configuration file must contain topology_validation section')
    section = resolve_test_config_placeholders(full['topology_validation'], cluster_dict)
    return topo_settings.load_topology_config(section)


@pytest.fixture(scope='module')
def env_overrides():
    return topo_settings.read_env_overrides()


@pytest.fixture(scope='module')
def lifecycle():
    return HealthLifecycle()


@pytest.fixture(scope='module')
def topology_state():
    return {}


@pytest.fixture(scope='module')
def topology_res_dict():
    """The topology profile binds this fixture as its results source."""
    return {}


@pytest.fixture(scope='module', autouse=True)
def _bind_topology_rundeck(topology_state, topology_res_dict, cluster_dict):
    yield
    try:
        topology_res_dict.clear()
        topology_res_dict.update(topo_report.build_topology_deck(topology_state, cluster_dict))
    except Exception as exc:
        log.warning('Could not capture topology Run Deck results: %s', exc)


@pytest.fixture(scope='module')
def topology_inventory(orch, config_dict, env_overrides, topology_state, lifecycle, cluster_dict):
    inventory = topo_inventory.collect_inventory(
        orch, config_dict, env_overrides, lifecycle, username=cluster_dict.get('username')
    )
    topology_state['inventory'] = inventory
    return inventory


@pytest.fixture(scope='module')
def topology_links(orch, topology_state, lifecycle):
    links = topo_rails.collect_links(orch, lifecycle)
    topology_state['links'] = links
    return links


def test_node_reachability(orch, topology_state, lifecycle):
    globals.error_list = []
    with timed_stage(lifecycle, 'node_reachability'):
        output = orch.all.exec("echo 'SSH_OK'", timeout=60)
        reachability = {node: 'SSH_OK' in str(value) for node, value in output.items()}
        topology_state['reachability'] = reachability
        failed = [node for node, reachable in reachability.items() if not reachable]
        removable = [node for node in failed if node in orch.all.reachable_hosts]
        if removable:
            orch.all.prune_nodes(removable)
        for node in failed:
            fail_test(f'Node {node} is unreachable; it is excluded from the remaining topology checks')
    update_test_result()


def test_gpu_nic_pairing(topology_inventory, env_overrides, topology_state, lifecycle):
    globals.error_list = []
    with timed_stage(lifecycle, 'gpu_nic_pairing'):
        pairing = topo_pairing.evaluate_pairing(
            topology_inventory, env_overrides.get('EXPECTED_GPUS'), env_overrides.get('EXPECTED_NICS')
        )
        topology_state['pairing'] = pairing
        if not pairing or all(record['status'] == 'na' for record in pairing.values()):
            reasons = [record['reason'] for record in pairing.values()]
            pytest.skip('No reachable node to evaluate GPU-NIC topology: ' + '; '.join(reasons))
        for node, record in pairing.items():
            if record['status'] == 'na':
                log.warning('Topology unavailable on %s: %s', node, record['reason'])
                continue
            for advisory in record['advisories']:
                log.warning('%s', advisory)
            for finding in record['findings']:
                fail_test(finding)
            if record['gpu_count'] is not None:
                log.info(
                    'Node %s: %s GPUs, %s NICs, ratio %s',
                    node,
                    record['gpu_count'],
                    record['nic_count'],
                    topo_pairing.format_ratio(record['gpus_per_nic']),
                )
    update_test_result()


def test_rail_validation(topology_inventory, topology_links, topology_state, lifecycle):
    globals.error_list = []
    with timed_stage(lifecycle, 'rail_validation'):
        topology_state['nic_ipv4'] = topo_inventory.build_nic_ipv4_map(
            topology_inventory, {node: link['ip_brief'] for node, link in topology_links.items()}
        )
        reason = topo_rails.skip_reason(topology_inventory, topology_links)
        if reason:
            topology_state['rails'] = topo_rails.skipped_result(topology_inventory, reason)
            pytest.skip(reason)
        rails = topo_rails.evaluate_rails(topology_inventory, topology_links)
        topology_state['rails'] = rails
        log.info('Rail mode %s: %s', rails['mode'], ', '.join(rail['label'] for rail in rails['rails']))
        for node, record in rails['nodes'].items():
            if record['status'] == 'na':
                log.warning('Rail validation skipped on %s: %s', node, record['reason'])
                continue
            for finding in record['findings']:
                if finding['severity'] == topo_rails.FAIL:
                    fail_test(finding['message'])
                else:
                    log.warning('%s', finding['message'])
    update_test_result()


def test_generate_topology_report(request, config_dict, env_overrides, topology_state, lifecycle):
    with timed_stage(lifecycle, 'report'):
        settings = topo_settings.resolve_settings(config_dict, env_overrides, topology_state.get('inventory'))
        topology_state['settings'] = settings
        log.info('Resolved settings')
        for row in settings.rows():
            log.info('%-28s %-40s %-8s %s', row['name'], row['value'], row['source'], row['override'])
        doc = topo_report.build_topology_json(
            settings,
            topology_state.get('inventory'),
            topology_state.get('pairing'),
            topology_state.get('reachability'),
            rails=topology_state.get('rails'),
            nic_ipv4=topology_state.get('nic_ipv4'),
            links=topology_state.get('links'),
        )
        path = os.path.join(tempfile.mkdtemp(prefix='cvs_topology_'), 'topology.json')
        topo_report.write_topology_json(doc, path)
        manager = getattr(request.config, '_html_report_manager', None)
        if manager is not None:
            try:
                manager.add_html_to_report(path, link_name='topology.json', request=request, dest_name='topology.json')
            except Exception as exc:
                log.warning('Could not attach topology.json: %s', exc)
