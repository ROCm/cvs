"""NIC bandwidth stage behaviour with a mocked orchestrator.

Node names, NIC names and PCI addresses are synthetic; no cluster is used.
"""

import unittest
from unittest.mock import MagicMock, patch

import pytest

from cvs.lib import globals
from cvs.lib.topology import nic_matrix
from cvs.lib.topology.settings import load_topology_config
from cvs.tests.topology import topology_validation as suite


def _probe(node_nics):
    """Output of the per-port probe, one line per device and port."""
    lines = []
    for index, (name, ports) in enumerate(node_nics.items()):
        for port, active in ports.items():
            state = '4: ACTIVE' if active else '1: DOWN'
            lines.append(f'CVSNIC|{name}|000{index}:44:00.0|{port}|{state}|400 Gb/sec (4X NDR)')
    return '\n'.join(lines)


def _orch(probe_by_node, hosts=None):
    orch = MagicMock()
    orch.all = MagicMock()
    orch.all.reachable_hosts = list(hosts or probe_by_node)
    orch.exec.return_value = {node: {'output': text, 'exit_code': 0} for node, text in probe_by_node.items()}
    return orch


def _pairing_nic(name, index, gpus=(0,), active=True):
    return {'name': name, 'index': index, 'closest_gpus': list(gpus), 'active': active}


def _inventory(nodes, nics=None, **overrides):
    """An inventory shaped like the one test_gpu_nic_pairing produces."""
    nics = nics if nics is not None else [_pairing_nic('nic0', 1, (0,)), _pairing_nic('nic1', 0, (1,))]
    node_data = {}
    for node in nodes:
        data = {'topology_error': '', 'pairing_nics': [dict(nic) for nic in nics], 'excluded_nics': []}
        data.update(overrides.get(node, {}))
        node_data[node] = data
    return {'rocm_path': '/opt/rocm', 'nodes': node_data}


def _two_node_probe(nodes=('nodeA', 'nodeB'), ports=None):
    ports = ports or {'nic0': {'1': True}, 'nic1': {'1': True}}
    return {node: _probe(ports) for node in nodes}


def _matrix(nodes=('nodeA', 'nodeB'), value=100.0):
    inv = {node: [{'nic': 'nic0', 'index': 1, 'gpu': 0}, {'nic': 'nic1', 'index': 0, 'gpu': 1}] for node in nodes}
    matrix = {}
    for pair in nic_matrix.build_pairs(inv):
        matrix.setdefault((pair['src_node'], pair['src_nic']), {})[(pair['dst_node'], pair['dst_nic'])] = value
    return matrix


class TestAddressableNics(unittest.TestCase):
    def test_an_active_nic_keeps_transferbenchs_own_index_and_closest_gpu(self):
        # Deriving either from our ordering addresses a different device:
        # nic0 is TransferBench's index 1 here, not 0.
        by_node, _excluded, _failures, _scope, port = suite._addressable_nics(
            _orch(_two_node_probe()), _inventory(['nodeA', 'nodeB'])
        )
        self.assertEqual(port, 1)
        rows = {row['nic']: row for row in by_node['nodeA']}
        self.assertEqual(rows['nic0']['index'], 1)
        self.assertEqual(rows['nic0']['gpu'], 0)
        self.assertEqual(rows['nic1']['index'], 0)

    def test_a_down_link_is_excluded_with_a_reason_not_measured(self):
        inv = _inventory(['nodeA'], nics=[_pairing_nic('nic0', 0, active=False)])
        _by_node, excluded, _failures, _scope, _port = suite._addressable_nics(
            _orch({'nodeA': _probe({'nic0': {'1': False}})}), inv
        )
        self.assertEqual(excluded['nodeA'][0]['reason'], suite.nic_ports.EXCLUDED_LINK_DOWN)

    def test_a_nic_transferbench_does_not_number_is_excluded_not_misnumbered(self):
        inv = _inventory(['nodeA'], nics=[_pairing_nic('nic0', None)])
        _by_node, excluded, _failures, _scope, _port = suite._addressable_nics(
            _orch({'nodeA': _probe({'nic0': {'1': True}})}), inv
        )
        self.assertEqual(excluded['nodeA'][0]['reason'], suite.EXCLUDED_NO_TB_INDEX)

    def test_a_nic_with_no_closest_gpu_is_excluded(self):
        # No GPU means no transfer can be written for it at all.
        inv = _inventory(['nodeA'], nics=[_pairing_nic('nic0', 0, gpus=())])
        _by_node, excluded, _failures, _scope, _port = suite._addressable_nics(
            _orch({'nodeA': _probe({'nic0': {'1': True}})}), inv
        )
        self.assertEqual(excluded['nodeA'][0]['reason'], suite.EXCLUDED_NO_CLOSEST_GPU)

    def test_a_device_the_port_probe_never_reported_is_excluded(self):
        _by_node, excluded, _failures, _scope, _port = suite._addressable_nics(
            _orch({'nodeA': _probe({'nic1': {'1': True}})}), _inventory(['nodeA'])
        )
        reasons = [nic['reason'] for nic in excluded['nodeA']]
        self.assertIn(suite.EXCLUDED_NOT_PROBED, reasons)

    def test_a_node_the_override_emptied_is_out_of_scope_not_failed(self):
        # CVS_TOPO_NICS doing its job. Failing the node would send the user to
        # fix hardware over a setting they chose.
        inv = _inventory(['nodeA', 'nodeB'])
        inv['nodes']['nodeB'] = {
            'topology_error': '',
            'pairing_nics': [],
            'excluded_nics': [{'name': 'nic0', 'reason': suite.FILTER_REASON}],
        }
        _by_node, _excluded, failures, out_of_scope, _port = suite._addressable_nics(_orch(_two_node_probe()), inv)
        self.assertEqual(out_of_scope, {'nodeB'})
        self.assertNotIn('nodeB', failures)

    def test_a_node_that_failed_discovery_is_a_failure_not_an_exclusion(self):
        inv = _inventory(['nodeA', 'nodeB'])
        inv['nodes']['nodeB']['topology_error'] = 'unreachable during TransferBench discovery'
        _by_node, _excluded, failures, _scope, _port = suite._addressable_nics(_orch(_two_node_probe()), inv)
        self.assertIn('unreachable', failures['nodeB'])

    def test_the_port_is_chosen_over_every_active_port_not_the_first(self):
        # A cluster up only on port 2 must be measured on port 2; picking 1
        # would drive traffic down a link that is down.
        probe = _two_node_probe(ports={'nic0': {'1': False, '2': True}, 'nic1': {'1': False, '2': True}})
        _by_node, _excluded, _failures, _scope, port = suite._addressable_nics(
            _orch(probe), _inventory(['nodeA', 'nodeB'])
        )
        self.assertEqual(port, 2)


class TestSwitchByNode(unittest.TestCase):
    def test_a_nodes_rail_becomes_its_switch_identity(self):
        rails = {
            'nodes': {
                'nodeA': {'wiring': {'nic0': {'rail': ('leaf-1', 'id1')}}},
                'nodeB': {'wiring': {'nic0': {'rail': ('leaf-2', 'id2')}}},
            }
        }
        self.assertEqual(suite._switch_by_node(rails), {'nodeA': ('leaf-1', 'id1'), 'nodeB': ('leaf-2', 'id2')})

    def test_a_node_without_a_neighbour_is_absent_so_it_stays_eligible(self):
        rails = {'nodes': {'nodeA': {'wiring': {'nic0': {'rail': None}}}}}
        self.assertEqual(suite._switch_by_node(rails), {})

    def test_no_rail_data_at_all_is_not_an_error(self):
        self.assertEqual(suite._switch_by_node(None), {})


class _StageCase(unittest.TestCase):
    """Runs the stage with run_matrix mocked, and returns what it recorded."""

    def setUp(self):
        globals.error_list = []

    def _run(self, inventory=None, probe=None, run_matrix=None, hosts=None, config=None):
        state = {}
        inventory = inventory if inventory is not None else _inventory(['nodeA', 'nodeB'])
        orch = _orch(probe or _two_node_probe(), hosts=hosts)
        result = run_matrix if run_matrix is not None else (_matrix(), list(range(8)), [])
        kwargs = {'side_effect': result} if isinstance(result, Exception) else {'return_value': result}
        raised = None
        with patch.object(suite.nic_runner, 'run_matrix', **kwargs):
            try:
                suite.test_nic_bandwidth(orch, inventory, state, load_topology_config(config or {}), {}, {}, None)
            except BaseException as exc:
                raised = exc
        return state, raised, list(globals.error_list)


class TestTheStagePublishesWhateverItLearned(_StageCase):
    def test_a_healthy_run_records_the_matrix_and_fails_nothing(self):
        state, raised, errors = self._run()
        self.assertIsNone(raised)
        self.assertEqual(errors, [])
        self.assertTrue(state['nic_bandwidth']['matrix'])
        self.assertEqual(state['nic_bandwidth']['node_failures'], {})

    def test_a_node_that_failed_discovery_is_failed_and_recorded(self):
        inv = _inventory(['nodeA', 'nodeB'])
        inv['nodes']['nodeB']['topology_error'] = 'unreachable during TransferBench discovery'
        state, _raised, errors = self._run(inventory=inv, probe=_two_node_probe(['nodeA']), hosts=['nodeA', 'nodeB'])
        self.assertIn('nodeB', state['nic_bandwidth']['node_failures'])
        self.assertTrue(any('was not validated' in str(err) for err in errors))

    def test_a_node_that_produced_no_measurement_is_named_not_quietly_dropped(self):
        # Good bandwidth on the rest must not certify a node never tested.
        partial = _matrix(('nodeA',))
        state, _raised, errors = self._run(run_matrix=(partial, [1, 2], []))
        self.assertIn('nodeB', state['nic_bandwidth']['node_failures'])
        self.assertTrue(any('was not measured' in str(err) for err in errors))

    def test_results_are_published_even_when_the_run_blows_up(self):
        # The record of which nodes went untested is the whole value here, and
        # it must survive the error rather than be replaced by it.
        state, raised, _errors = self._run(run_matrix=RuntimeError('dispatch died'))
        self.assertIsInstance(raised, RuntimeError)
        self.assertIn('nic_bandwidth', state)
        failures = state['nic_bandwidth']['node_failures']
        self.assertEqual(sorted(failures), ['nodeA', 'nodeB'])
        self.assertIn('did not complete', failures['nodeA'][0])

    def test_configured_values_reach_the_run_rather_than_the_defaults(self):
        # config_dict arrives already loaded; looking the section up inside it
        # again finds nothing and the run silently falls back to defaults.
        state, _raised, _errors = self._run(
            config={'coverage': 'full', 'traffic_class': 96, 'advanced': {'message_size': '16M'}}
        )
        meta = state['nic_bandwidth_json']['meta']
        self.assertEqual(meta['coverage'], 'full')
        self.assertEqual(meta['traffic_class'], 96)
        self.assertEqual(meta['message_size'], '16M')

    def test_the_topology_json_fragment_counts_measured_pairs_from_the_matrix(self):
        # run_matrix returns the pairs it planned even when none ran; a file
        # saying 8 pairs measured beside an empty matrix contradicts itself.
        state, _raised, _errors = self._run(run_matrix=({}, list(range(8)), ['staging failed']))
        meta = state['nic_bandwidth_json']['meta']
        self.assertEqual(meta['pairs_measured'], 0)
        self.assertEqual(meta['pairs_planned'], 8)

    def test_a_flagged_pair_fails_the_test_with_a_message_naming_it(self):
        slow = _matrix()
        slow[('nodeA', 'nic0')][('nodeB', 'nic1')] = 1.0
        state, _raised, errors = self._run(run_matrix=(slow, list(range(8)), []))
        self.assertTrue(errors, 'a pair below the threshold must fail the test')
        self.assertTrue(any('nic1' in str(err) for err in errors))
        self.assertEqual(state['nic_bandwidth']['flags']['threshold_pct'], 90)


class TestWhenTheStageDoesNotApply(_StageCase):
    def test_a_single_node_cluster_skips(self):
        _state, raised, _errors = self._run(
            inventory=_inventory(['nodeA']), probe=_two_node_probe(['nodeA']), hosts=['nodeA']
        )
        self.assertIsInstance(raised, pytest.skip.Exception)

    def test_too_few_measurable_nodes_skips_rather_than_failing(self):
        # No fault, just nothing left to pair.
        inv = _inventory(['nodeA', 'nodeB'])
        inv['nodes']['nodeB'] = {
            'topology_error': '',
            'pairing_nics': [],
            'excluded_nics': [{'name': 'nic0', 'reason': suite.FILTER_REASON}],
        }
        _state, raised, _errors = self._run(inventory=inv)
        self.assertIsInstance(raised, pytest.skip.Exception)

    def test_an_override_that_matches_nothing_anywhere_fails(self):
        # A narrower run is intended; measuring nothing at all is a mistake.
        inv = _inventory(['nodeA', 'nodeB'])
        for node in ('nodeA', 'nodeB'):
            inv['nodes'][node] = {
                'topology_error': '',
                'pairing_nics': [],
                'excluded_nics': [{'name': 'nic0', 'reason': suite.FILTER_REASON}],
            }
        _state, _raised, errors = self._run(inventory=inv)
        self.assertTrue(any('CVS_TOPO_NICS matched no usable NIC' in str(err) for err in errors))


if __name__ == '__main__':
    unittest.main()
