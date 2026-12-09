"""Suite behavior with mocked orchestrator and pytest report manager."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from cvs.lib.topology import settings
from cvs.lib.topology.unittests.test_pairing import inventory
from cvs.lib.topology.unittests.test_rails import rail_inventory, rail_links
from cvs.tests.topology import topology_validation as suite


class TestTopologySuite(unittest.TestCase):
    def test_rail_validation_skip_fail_and_advisory(self):
        state = {}
        with self.assertRaisesRegex(pytest.skip.Exception, 'test_gpu_nic_pairing'):
            suite.test_rail_validation({'nodes': {'nodeA': {'backend_nics': []}}}, {}, state, None)
        data = rail_inventory(['nodeA', 'nodeB'])
        links = rail_links(['nodeA', 'nodeB'])
        for link in links.values():
            link['lldpcli'] = False
        with self.assertRaisesRegex(pytest.skip.Exception, 'lldpcli not found'):
            suite.test_rail_validation(data, links, state, None)
        self.assertIn('lldpcli not found', state['rails']['skipped'])
        self.assertIn('ionic_0', state['nic_ipv4']['nodeA'])
        links = rail_links(['nodeA', 'nodeB', 'nodeC'], multi=True)
        data = rail_inventory(['nodeA', 'nodeB', 'nodeC'])
        links['nodeC']['neighbors']['benic1']['sysname'] = 'leaf-0'
        links['nodeC']['neighbors']['benic1']['chassis_id'] = 'aa:bb:cc:00'
        with self.assertRaisesRegex(pytest.fail.Exception, 'Node nodeC: GPU 2'):
            suite.test_rail_validation(data, links, state, None)
        with self.assertLogs(suite.log, level='WARNING') as messages:
            suite.test_rail_validation(rail_inventory(['nodeA', 'nodeB']), rail_links(['nodeA', 'nodeB']), state, None)
        self.assertTrue(any('Advisory' in message for message in messages.output))

    def test_links_fixture_stores_state(self):
        orch = MagicMock()
        orch.sudo_prefix.return_value = 'sudo -n '
        orch.exec_on_host.return_value = {'nodeA': 'CVS_LLDPCLI_MISSING'}
        state = {}
        self.assertEqual(suite.topology_links.__wrapped__(orch, state, None), state['links'])

    def test_report_includes_rails(self):
        config = settings.load_topology_config({})
        manager = MagicMock()
        request = SimpleNamespace(config=SimpleNamespace(_html_report_manager=manager))
        inv = rail_inventory(['nodeA'])
        links = rail_links(['nodeA'])
        suite.test_rail_validation(inv, links, state := {'inventory': inv}, None)
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(suite.tempfile, 'mkdtemp', return_value=directory):
                suite.test_generate_topology_report(request, config, {}, state, None)
                doc = json.loads((Path(directory) / 'topology.json').read_text())
        self.assertIn('rail_validation', doc)
        self.assertIn('ionic_0', doc['nic_ipv4']['nodeA'])

    def test_reachability_prunes_and_fails(self):
        orch = MagicMock()
        orch.all.exec.return_value = {'a': 'SSH_OK', 'b': 'ABORT: Host Unreachable Error'}
        orch.all.reachable_hosts = ['a', 'b']
        state = {}
        with self.assertRaises(pytest.fail.Exception):
            suite.test_node_reachability(orch, state, None)
        self.assertEqual(state['reachability'], {'a': True, 'b': False})
        orch.all.prune_nodes.assert_called_once_with(['b'])

    def test_pairing_skip_fail_and_pass(self):
        state = {}
        unreachable = {'nodes': {'a': {'topology_error': 'down', 'unreachable': True}}}
        with self.assertRaises(pytest.skip.Exception):
            suite.test_gpu_nic_pairing(unreachable, {}, state, None)
        healthy = inventory(['a'])
        healthy['nodes']['a']['pairing_nics'][-1]['closest_gpus'] = [6]
        with self.assertRaisesRegex(pytest.fail.Exception, 'GPU 7'):
            suite.test_gpu_nic_pairing(healthy, {}, state, None)
        suite.test_gpu_nic_pairing(inventory(['a']), {}, state, None)
        self.assertEqual(state['pairing']['a']['status'], 'pass')

    def test_unreadable_topology_on_reachable_node_fails_naming_tb_bin(self):
        data = {
            'nodes': {
                'a': {
                    'topology': None,
                    'topology_error': 'CVS_TOPO_TB_BIN=/nonexistent is not an executable TransferBench on a',
                }
            }
        }
        with self.assertRaisesRegex(pytest.fail.Exception, 'CVS_TOPO_TB_BIN'):
            suite.test_gpu_nic_pairing(data, {}, {}, None)

    def test_one_unevaluated_node_fails_the_test_when_others_pass(self):
        data = inventory(['a', 'b'])
        data['nodes']['b'].update(topology=None, topology_error='Node b: set CVS_TOPO_TB_BIN')
        state = {}
        with self.assertRaisesRegex(pytest.fail.Exception, 'Node b'):
            suite.test_gpu_nic_pairing(data, {}, state, None)
        self.assertEqual(state['pairing']['a']['status'], 'pass')

    def test_expected_counts_come_from_env_overrides(self):
        suite.test_gpu_nic_pairing(inventory(['a']), {'EXPECTED_GPUS': 8, 'EXPECTED_NICS': 4}, {}, None)
        with self.assertRaisesRegex(pytest.fail.Exception, 'expected 16 GPUs'):
            suite.test_gpu_nic_pairing(inventory(['a']), {'EXPECTED_GPUS': 16}, {}, None)

    def test_report_with_and_without_inventory(self):
        config = settings.load_topology_config({})
        manager = MagicMock()
        request = SimpleNamespace(config=SimpleNamespace(_html_report_manager=manager))
        state = {}
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(suite.tempfile, 'mkdtemp', return_value=directory):
                suite.test_generate_topology_report(request, config, {}, state, None)
                self.assertEqual(json.loads((Path(directory) / 'topology.json').read_text())['nodes'], {})
        self.assertIn('settings', state)
        self.assertEqual(manager.add_html_to_report.call_args.kwargs['dest_name'], 'topology.json')

    def test_config_fixture(self):
        section = {'topology_validation': {'advanced': {'transferbench_env': {'NUM_CPU_DEVICES': 2}}}}
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as directory:
            path = Path(directory) / 'config.json'
            path.write_text(json.dumps(section))
            result = suite.config_dict.__wrapped__(path, {})
        self.assertEqual(result['advanced']['transferbench_env'], {'NUM_CPU_DEVICES': '2'})
