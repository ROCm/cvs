"""Unit tests for NIC selection and isolated inventory collection."""

import unittest
from unittest.mock import MagicMock, patch

from cvs.lib.topology import inventory, settings
from cvs.lib.topology.unittests.fixtures import MI455_DPX_TOPOLOGY
from cvs.lib.transferbench.tool import parse_topology_table


class TestInventory(unittest.TestCase):
    def setUp(self):
        self.nics = parse_topology_table(MI455_DPX_TOPOLOGY)['nics']

    def test_ip_brief_and_nic_ipv4_map(self):
        text = 'lo UNKNOWN 127.0.0.1/8\nbenic0 UP 10.1.2.3/24 10.1.2.4/24\nvlan0@eth0 UP 192.0.2.1/24\nbenic1 DOWN\n'
        parsed = inventory.parse_ip_brief(text)
        self.assertEqual(parsed['benic0'], ['10.1.2.3/24', '10.1.2.4/24'])
        self.assertEqual(parsed['vlan0'], ['192.0.2.1/24'])
        self.assertNotIn('benic1', parsed)
        data = {'nodes': {'nodeA': {'nic_net': {'ionic_0': {'netdev': 'benic0'}, 'ionic_1': {'netdev': 'benic1'}}}}}
        result = inventory.build_nic_ipv4_map(data, {'nodeA': parsed})['nodeA']
        self.assertEqual(result['ionic_0'], {'netdev': 'benic0', 'ipv4': '10.1.2.3', 'cidr': '10.1.2.3/24'})
        self.assertEqual(result['ionic_1'], {'netdev': 'benic1', 'ipv4': '', 'cidr': ''})
        self.assertEqual(inventory.output_text({'output': 'hello'}), 'hello')

    def test_gid_selection_per_nic(self):
        roce_v2 = {
            'gid': '0000:0000:0000:0000:0000:ffff:c000:0201',
            'gid_type': 'RoCE v2',
            'link_layer': 'Ethernet',
        }
        tables = {'a': {'ionic_0': {3: roce_v2}}}
        indices, errors = inventory.infer_gid_indices(tables, {'a': ['ionic_0']})
        self.assertEqual(indices['a']['ionic_0'], '3')
        self.assertEqual(errors['a'], [])

    def test_gid_selection_failure_names_the_override(self):
        indices, errors = inventory.infer_gid_indices({}, {'a': ['ionic_0']})
        self.assertEqual(indices['a'], {})
        self.assertIn(settings.ENV_GID_INDEX, errors['a'][0])

    def test_gid_override_skips_inference_entirely(self):
        indices, errors = inventory.infer_gid_indices({}, {'a': ['ionic_0']}, '5')
        self.assertEqual(indices['a']['ionic_0'], '5')
        self.assertEqual(errors['a'], [])

    def test_one_unreadable_nic_does_not_cost_the_others(self):
        # Each NIC is resolved on its own, so a cluster whose NICs disagree
        # still measures the ones that are readable.
        roce_v2 = {'gid': '0000:0000:0000:0000:0000:ffff:c000:0201', 'gid_type': 'RoCE v2', 'link_layer': 'Ethernet'}
        tables = {'a': {'ionic_0': {3: roce_v2}, 'ionic_1': {}}}
        indices, errors = inventory.infer_gid_indices(tables, {'a': ['ionic_0', 'ionic_1']})
        self.assertEqual(indices['a'], {'ionic_0': '3'})
        self.assertEqual(len(errors['a']), 1)
        self.assertIn('ionic_1', errors['a'][0])

    def test_nic_net_probe_and_parse(self):
        cmd = inventory.build_nic_net_cmd(['ionic_0'])
        self.assertIn('/sys/class/infiniband/ionic_0', cmd)
        parsed = inventory.parse_nic_net_output('NICNET|ionic_0|eth0\nNICNET|ionic_0|eth1\nnoise')
        self.assertEqual(parsed, {'ionic_0': {'netdev': 'eth0'}})

    def test_backend_selection(self):
        backends = {f'ionic_{i}' for i in range(4)}
        selected = inventory.select_pairing_nics('a', self.nics, backends)
        self.assertEqual(selected['backend'], sorted(backends))
        self.assertIn('bng_re0', [item['name'] for item in selected['excluded']])
        self.nics[2]['active'] = False
        selected = inventory.select_pairing_nics('a', self.nics, backends)
        self.assertEqual(len(selected['pairing']), 4)
        self.assertNotIn('ionic_2', selected['backend'])

    def test_selection_errors(self):
        self.assertIn('CVS_TOPO_NICS', inventory.select_pairing_nics('a', self.nics, None)['errors'][0])
        self.assertIn('CVS_TOPO_NICS', inventory.select_pairing_nics('a', self.nics, set())['errors'][0])
        error = inventory.select_pairing_nics('a', self.nics, None, ['missing'])['errors'][0]
        self.assertIn('Node a: NIC missing from CVS_TOPO_NICS', error)

    def test_collect_two_nodes_and_distinct_paths(self):
        orch = MagicMock()
        orch.orchestrator_type = 'container'
        calls = []

        def execute(cmd, **kwargs):
            calls.append((cmd, kwargs))
            if 'CVS_TB_BIN' in cmd:
                return {'a': 'CVS_TB_BIN /tb/a/TransferBench', 'b': 'CVS_TB_BIN /tb/b/TransferBench'}
            if 'NICNET' in cmd:
                return {node: 'NICNET|ionic_0|benic0\nNICNET|ionic_1|benic1' for node in ('a', 'b')}
            return {host: MI455_DPX_TOPOLOGY for host in kwargs['hosts']}

        orch.exec.side_effect = execute
        backend = {node: {f'eth{i}': {'rdma_dev': f'ionic_{i}'} for i in range(4)} for node in ('a', 'b')}
        with (
            patch('cvs.lib.topology.inventory.tool.detect_rocm_path', return_value='/opt/rocm'),
            patch('cvs.lib.topology.inventory.tool.detect_num_cpu_devices', return_value=2),
            patch('cvs.lib.topology.inventory.linux_utils.get_lshw_backend_nic_dict', return_value=backend),
        ):
            result = inventory.collect_inventory(orch, settings.load_topology_config({}), {})
        self.assertEqual(set(result['nodes']), {'a', 'b'})
        self.assertEqual(result['nodes']['a']['backend_nics'], ['ionic_0', 'ionic_1', 'ionic_2', 'ionic_3'])
        self.assertIn('bng_re0', [entry['name'] for entry in result['nodes']['a']['excluded_nics']])
        self.assertEqual(result['nodes']['b']['nic_net']['ionic_1'], {'netdev': 'benic1'})
        runs = [kwargs['hosts'] for cmd, kwargs in calls if 'TransferBench' in cmd and 'CVS_TB_BIN' not in cmd]
        self.assertEqual(runs, [['a'], ['b']])

    def test_missing_binary_and_unreachable(self):
        orch = MagicMock()
        orch.exec.return_value = {'a': 'CVS_TB_BIN_NOT_FOUND', 'b': 'ABORT: Host Unreachable Error'}
        config = settings.load_topology_config({})
        with (
            patch('cvs.lib.topology.inventory.tool.detect_rocm_path', return_value='/opt/rocm'),
            patch('cvs.lib.topology.inventory.tool.detect_num_cpu_devices', return_value=None),
            patch('cvs.lib.topology.inventory.linux_utils.get_lshw_backend_nic_dict', return_value={}),
        ):
            result = inventory.collect_inventory(orch, config, {})
        self.assertIn('CVS_TOPO_TB_BIN', result['nodes']['a']['topology_error'])
        self.assertIn('unreachable', result['nodes']['b']['topology_error'])

    def test_missing_binary_preserves_other_node(self):
        orch = MagicMock()
        orch.orchestrator_type = 'container'
        orch.exec.side_effect = [
            {'a': 'CVS_TB_BIN_NOT_FOUND', 'b': 'CVS_TB_BIN /tb/TransferBench'},
            {'b': MI455_DPX_TOPOLOGY},
        ]
        with (
            patch('cvs.lib.topology.inventory.tool.detect_rocm_path', return_value='/opt/rocm'),
            patch('cvs.lib.topology.inventory.tool.detect_num_cpu_devices', return_value=None),
            patch('cvs.lib.topology.inventory.linux_utils.get_lshw_backend_nic_dict', side_effect=KeyError('lshw')),
        ):
            result = inventory.collect_inventory(orch, settings.load_topology_config({}), {})
        self.assertIn('CVS_TOPO_TB_BIN', result['nodes']['a']['topology_error'])
        self.assertEqual(result['nodes']['b']['topology']['gpu_count'], 8)
        self.assertIn('CVS_TOPO_NICS', result['nodes']['b']['errors'][0])

    def test_override_avoids_lshw(self):
        orch = MagicMock()
        orch.orchestrator_type = 'container'
        orch.exec.side_effect = [{'a': 'CVS_TB_BIN /tb'}, {'a': MI455_DPX_TOPOLOGY}, {'a': 'NICNET|ionic_0|benic0'}]
        with (
            patch('cvs.lib.topology.inventory.tool.detect_rocm_path', return_value='/opt/rocm'),
            patch('cvs.lib.topology.inventory.tool.detect_num_cpu_devices', return_value=None),
            patch('cvs.lib.topology.inventory.linux_utils.get_lshw_backend_nic_dict') as lshw,
        ):
            result = inventory.collect_inventory(orch, settings.load_topology_config({}), {'NICS': ['ionic_0']})
        lshw.assert_not_called()
        self.assertEqual(result['nodes']['a']['backend_nics'], ['ionic_0'])
        self.assertEqual(result['nodes']['a']['nic_net'], {'ionic_0': {'netdev': 'benic0'}})


class TestExcludedGpus(unittest.TestCase):
    def setUp(self):
        self.topology = parse_topology_table(MI455_DPX_TOPOLOGY)
        self.backend = {f'ionic_{i}' for i in range(4)}

    def test_nic_no_gpu_picked_stays_backend(self):
        self.topology['nics'][3]['closest_gpus'] = []
        selected = inventory.select_pairing_nics('a', self.topology['nics'], self.backend)
        self.assertIn('ionic_3', selected['backend'])
        self.assertEqual(selected['excluded'][0]['name'], 'bng_re0')

    def test_down_nic_with_no_picking_gpu_is_kept_for_the_active_check(self):
        # TransferBench never assigns a GPU to a NIC without an active port, so a down NIC always has a blank column.
        self.topology['nics'][3].update(active=False, active_raw='No', closest_gpus=[])
        selected = inventory.select_pairing_nics('a', self.topology['nics'], self.backend)
        self.assertIn('ionic_3', [nic['name'] for nic in selected['pairing']])
        self.assertNotIn('ionic_3', selected['backend'])

    def test_gpu_paired_only_with_excluded_nic_is_reported(self):
        self.topology['nics'][3]['closest_gpus'] = [6]
        self.topology['nics'][4]['closest_gpus'] = [7]
        selected = inventory.select_pairing_nics('a', self.topology['nics'], self.backend)
        result = inventory.excluded_gpu_map(self.topology, selected['pairing'], selected['excluded'])
        self.assertEqual(result, {7: 'bng_re0 (front-end (not a backend NIC per lshw))'})

    def test_gpu_count_unknown_reports_nothing(self):
        self.topology['gpu_count'] = None
        self.assertEqual(inventory.excluded_gpu_map(self.topology, [], []), {})

    def test_override_deselecting_nics_names_the_override(self):
        orch = MagicMock()
        orch.orchestrator_type = 'container'
        orch.exec.side_effect = [{'a': 'CVS_TB_BIN /tb'}, {'a': MI455_DPX_TOPOLOGY}, {'a': 'NICNET|ionic_0|benic0'}]
        with (
            patch('cvs.lib.topology.inventory.tool.detect_rocm_path', return_value='/opt/rocm'),
            patch('cvs.lib.topology.inventory.tool.detect_num_cpu_devices', return_value=None),
            patch('cvs.lib.topology.inventory.linux_utils.get_lshw_backend_nic_dict') as lshw,
        ):
            result = inventory.collect_inventory(
                orch, settings.load_topology_config({}), {'NICS': ['ionic_0', 'ionic_1']}
            )
        lshw.assert_not_called()
        node = result['nodes']['a']
        self.assertEqual(sorted(node['excluded_gpus']), [4, 5, 6, 7])
        self.assertIn('ionic_2 (not selected by CVS_TOPO_NICS)', node['excluded_gpus'][4])


class TestDiscoveryMessages(unittest.TestCase):
    def collect(self, outputs, env, username=None):
        orch = MagicMock()
        orch.exec.return_value = outputs
        with (
            patch('cvs.lib.topology.inventory.tool.detect_rocm_path', return_value='/opt/rocm/core-7.1'),
            patch('cvs.lib.topology.inventory.tool.detect_num_cpu_devices', return_value=None),
        ):
            result = inventory.collect_inventory(orch, settings.load_topology_config({}), env, username=username)
        return orch, result

    def test_not_found_message_shows_real_paths_and_installer_dir(self):
        orch, result = self.collect({'a': 'CVS_TB_BIN_NOT_FOUND'}, {}, 'alice')
        error = result['nodes']['a']['topology_error']
        self.assertNotIn('{', error)
        self.assertIn('/opt/rocm/core-7.1/bin', error)
        self.assertIn('/home/alice/INSTALL/TransferBench', error)
        self.assertIn('/opt/amdtools/rvs/bin', error)
        self.assertIn('CVS_TOPO_TB_BIN', error)
        self.assertIn('/home/alice/INSTALL/TransferBench/TransferBench', orch.exec.call_args_list[0].args[0])

    def test_unreadable_override_names_the_variable(self):
        _, result = self.collect({'a': 'CVS_TB_BIN_NOT_FOUND'}, {'TB_BIN': '/nonexistent'})
        self.assertIn('CVS_TOPO_TB_BIN=/nonexistent', result['nodes']['a']['topology_error'])

    def test_unreachable_node_is_flagged(self):
        _, result = self.collect({'a': 'ABORT: Host Unreachable Error'}, {})
        self.assertTrue(result['nodes']['a']['unreachable'])
