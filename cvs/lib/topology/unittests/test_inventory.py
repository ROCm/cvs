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

    def test_nic_net_probe_and_parse(self):
        cmd = inventory.build_nic_net_cmd(['ionic_0'])
        self.assertIn('/sys/class/infiniband/ionic_0', cmd)
        self.assertIn('ip || echo /usr/sbin/ip', cmd)
        parsed = inventory.parse_nic_net_output('NICNET|ionic_0|eth0|192.0.2.1/24\nNICNET|ionic_0|eth1|')
        self.assertEqual(parsed, {'ionic_0': {'netdev': 'eth0', 'ipv4': '192.0.2.1'}})

    def test_backend_selection_and_filter(self):
        backends = {f'ionic_{i}' for i in range(4)}
        selected = inventory.select_pairing_nics('a', self.nics, backends)
        self.assertEqual(selected['backend'], sorted(backends))
        self.assertIn('bng_re0', [item['name'] for item in selected['excluded']])
        self.assertEqual(inventory.build_nic_filter(['ionic_10', 'ionic_2', 'ionic_0']), '(ionic_0|ionic_2|ionic_10)')
        self.assertEqual(inventory.build_nic_filter(['nic.0']), '(nic\\.0)')
        with self.assertRaises(ValueError):
            inventory.build_nic_filter([])
        self.nics[2]['active'] = False
        selected = inventory.select_pairing_nics('a', self.nics, backends)
        self.assertEqual(len(selected['pairing']), 4)
        self.assertNotIn('ionic_2', selected['backend'])

    def test_selection_errors(self):
        self.assertIn('CVS_TOPO_NICS', inventory.select_pairing_nics('a', self.nics, None)['errors'][0])
        self.assertIn('CVS_TOPO_NICS', inventory.select_pairing_nics('a', self.nics, set())['errors'][0])
        error = inventory.select_pairing_nics('a', self.nics, None, ['missing'])['errors'][0]
        self.assertIn('Node a: NIC missing from CVS_TOPO_NICS', error)

    def test_gid_selection(self):
        table = {
            'a': {
                'ionic_0': {
                    3: {
                        'gid': '0000:0000:0000:0000:0000:ffff:c000:0201',
                        'gid_type': 'RoCE v2',
                        'link_layer': 'Ethernet',
                    }
                }
            }
        }
        indices, errors = inventory.infer_gid_indices(table, {'a': ['ionic_0']})
        self.assertEqual(indices['a']['ionic_0'], '3')
        self.assertEqual(errors['a'], [])
        indices, errors = inventory.infer_gid_indices({}, {'a': ['ionic_0']})
        self.assertIn('CVS_TOPO_GID_INDEX', errors['a'][0])
        indices, errors = inventory.infer_gid_indices({}, {'a': ['ionic_0']}, '5')
        self.assertEqual(indices['a']['ionic_0'], '5')
        self.assertEqual(errors['a'], [])
        self.assertEqual(inventory.common_value({'a': {'n': '3'}, 'b': {'n': '3'}}), '3')
        self.assertIsNone(inventory.common_value({'a': {'n': '3'}, 'b': {'n': '4'}}))

    def test_collect_two_nodes_and_distinct_paths(self):
        orch = MagicMock()
        orch.orchestrator_type = 'container'
        calls = []

        def execute(cmd, **kwargs):
            calls.append((cmd, kwargs))
            if 'CVS_TB_BIN' in cmd:
                return {'a': 'CVS_TB_BIN /tb/a/TransferBench', 'b': 'CVS_TB_BIN /tb/b/TransferBench'}
            if 'TransferBench' in cmd:
                return {host: MI455_DPX_TOPOLOGY for host in kwargs['hosts']}
            return {
                node: (
                    'GIDENT|ionic_0|3|0000:0000:0000:0000:0000:ffff:c000:0201|RoCE v2|Ethernet\n'
                    'NICNET|ionic_0|eth0|192.0.2.1/24'
                )
                for node in ('a', 'b')
            }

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
        self.assertEqual(result['nodes']['a']['nic_filter'], '(ionic_0|ionic_1|ionic_2|ionic_3)')
        self.assertIn('bng_re0', [entry['name'] for entry in result['nodes']['a']['excluded_nics']])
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
            patch('cvs.lib.topology.inventory.linux_utils.get_gpu_nic_mapping_dict', return_value={}),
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
            {'a': '', 'b': ''},
        ]
        with (
            patch('cvs.lib.topology.inventory.tool.detect_rocm_path', return_value='/opt/rocm'),
            patch('cvs.lib.topology.inventory.tool.detect_num_cpu_devices', return_value=None),
            patch('cvs.lib.topology.inventory.linux_utils.get_lshw_backend_nic_dict', side_effect=KeyError('lshw')),
            patch('cvs.lib.topology.inventory.linux_utils.get_gpu_nic_mapping_dict', return_value={}),
        ):
            result = inventory.collect_inventory(orch, settings.load_topology_config({}), {})
        self.assertIn('CVS_TOPO_TB_BIN', result['nodes']['a']['topology_error'])
        self.assertEqual(result['nodes']['b']['topology']['gpu_count'], 8)
        self.assertIn('CVS_TOPO_NICS', result['nodes']['b']['pairing_errors'][0])

    def test_override_avoids_lshw(self):
        orch = MagicMock()
        orch.orchestrator_type = 'container'
        orch.exec.side_effect = [{'a': 'CVS_TB_BIN /tb'}, {'a': MI455_DPX_TOPOLOGY}, {'a': ''}]
        with (
            patch('cvs.lib.topology.inventory.tool.detect_rocm_path', return_value='/opt/rocm'),
            patch('cvs.lib.topology.inventory.tool.detect_num_cpu_devices', return_value=None),
            patch('cvs.lib.topology.inventory.linux_utils.get_lshw_backend_nic_dict') as lshw,
        ):
            result = inventory.collect_inventory(orch, settings.load_topology_config({}), {'NICS': ['ionic_0']})
        lshw.assert_not_called()
        self.assertEqual(result['nodes']['a']['backend_nics'], ['ionic_0'])


def _card_map(pairs):
    return {f'card{idx}': {'gpu_bdf': bdf, 'rdma_dev': rdma} for idx, (bdf, rdma) in enumerate(pairs)}


GPU_BDFS = [f'1000:{10 + idx // 2}:00.{idx % 2}' for idx in range(8)]
PCI_PAIRS = [(bdf, f'ionic_{idx // 2}') for idx, bdf in enumerate(GPU_BDFS)]


class TestPairingSource(unittest.TestCase):
    def setUp(self):
        self.topology = parse_topology_table(MI455_DPX_TOPOLOGY)
        self.backend = {f'ionic_{i}' for i in range(4)}
        self.nics = inventory.select_pairing_nics('a', self.topology['nics'], self.backend)['pairing']
        self.by_key, self.bdfs = inventory.fallback_map_for_node(_card_map(PCI_PAIRS), self.backend)
        self.lshw_info = {
            f'ionic_{i}': {'rdma_dev': f'ionic_{i}', 'pci_bus': '1000:01:00.0', 'device_status': 'ACTIVE'}
            for i in range(4)
        }

    def test_nic_no_gpu_picked_stays_backend(self):
        self.nics[3]['closest_gpus'] = []
        selected = inventory.select_pairing_nics('a', self.topology['nics'][:3] + self.nics[3:], self.backend)
        self.assertIn('ionic_3', selected['backend'])
        self.assertEqual(inventory.build_nic_filter(selected['backend']), '(ionic_0|ionic_1|ionic_2|ionic_3)')
        self.assertEqual(selected['excluded'], [])

    def test_down_nic_with_no_picking_gpu_is_kept_for_the_active_check(self):
        # TransferBench never assigns a GPU to a NIC without an active port, so a down NIC always has a blank column.
        self.nics[3].update(active=False, active_raw='No', closest_gpus=[])
        selected = inventory.select_pairing_nics('a', self.topology['nics'][:3] + self.nics[3:], self.backend)
        self.assertIn('ionic_3', [nic['name'] for nic in selected['pairing']])
        self.assertNotIn('ionic_3', selected['backend'])
        self.assertEqual(selected['excluded'], [])

    def test_transferbench_is_used_when_it_pairs_every_gpu(self):
        resolved = inventory.resolve_pairing(
            'a', self.topology, '', self.nics, self.by_key, self.bdfs, self.lshw_info, self.backend
        )
        self.assertEqual(resolved['source'], 'transferbench')
        self.assertEqual(resolved['fallback_gpus'], [])

    def test_gpu_left_unpaired_uses_pci_fallback_for_that_gpu(self):
        self.nics[3]['closest_gpus'] = [6]
        resolved = inventory.resolve_pairing(
            'a', self.topology, '', self.nics, self.by_key, self.bdfs, self.lshw_info, self.backend
        )
        self.assertEqual(resolved['source'], 'pci_fallback')
        self.assertEqual(resolved['fallback_gpus'], [7])
        self.assertIn('GPU 7', resolved['reason'])
        self.assertEqual(resolved['nics'][3]['closest_gpus'], [6, 7])
        self.assertEqual(self.nics[3]['closest_gpus'], [6])

    def test_gpu_paired_by_transferbench_with_excluded_nic_is_not_re_paired(self):
        self.topology['nics'][3]['closest_gpus'] = [6]
        self.topology['nics'][4]['closest_gpus'] = [7]
        selected = inventory.select_pairing_nics('a', self.topology['nics'], self.backend)
        resolved = inventory.resolve_pairing(
            'a',
            self.topology,
            '',
            selected['pairing'],
            self.by_key,
            self.bdfs,
            self.lshw_info,
            self.backend,
            selected['excluded'],
        )
        self.assertEqual(resolved['source'], 'transferbench')
        self.assertEqual(resolved['fallback_gpus'], [])
        self.assertEqual(resolved['excluded_gpus'], {7: 'bng_re0 (front-end (not a backend NIC per lshw))'})

    def test_unreadable_transferbench_uses_pci_fallback(self):
        resolved = inventory.resolve_pairing(
            'a', None, 'no table', [], self.by_key, self.bdfs, self.lshw_info, self.backend
        )
        self.assertEqual(resolved['source'], 'pci_fallback')
        self.assertEqual(resolved['reason'], 'no table')
        self.assertEqual(resolved['view']['gpu_count'], 8)
        self.assertEqual(resolved['view']['gpus'][1]['pci_bus'], GPU_BDFS[1])
        self.assertEqual([nic['closest_gpus'] for nic in resolved['nics']], [[0, 1], [2, 3], [4, 5], [6, 7]])

    def test_both_sources_failing_leaves_no_view(self):
        resolved = inventory.resolve_pairing('a', None, 'no table', [], {}, {}, {}, self.backend)
        self.assertIsNone(resolved['view'])
        self.assertIn('no table', resolved['reason'])
        self.assertIn('PCI-topology pairing', resolved['reason'])

    def test_fallback_ignores_nics_outside_the_allowed_set(self):
        by_key, _ = inventory.fallback_map_for_node(_card_map(PCI_PAIRS), {'ionic_0'})
        self.assertEqual(sum(1 for rdma in by_key.values() if rdma), 2)

    def test_bdf_key_normalises_domain_and_case(self):
        self.assertEqual(inventory.bdf_key('0000:0A:00.1'), inventory.bdf_key('0a:00.1'))
        self.assertIsNone(inventory.bdf_key('garbage'))

    def test_collect_inventory_falls_back_when_transferbench_is_unreadable(self):
        orch = MagicMock()
        orch.orchestrator_type = 'container'
        orch.exec.side_effect = [{'a': 'CVS_TB_BIN_NOT_FOUND'}, {'a': ''}]
        backend = {'a': {f'eth{i}': {'rdma_dev': f'ionic_{i}', 'pci_bus': '1000:01:00.0'} for i in range(4)}}
        with (
            patch('cvs.lib.topology.inventory.tool.detect_rocm_path', return_value='/opt/rocm'),
            patch('cvs.lib.topology.inventory.tool.detect_num_cpu_devices', return_value=None),
            patch('cvs.lib.topology.inventory.linux_utils.get_lshw_backend_nic_dict', return_value=backend),
            patch(
                'cvs.lib.topology.inventory.linux_utils.get_gpu_nic_mapping_dict',
                return_value={'a': _card_map(PCI_PAIRS)},
            ),
        ):
            result = inventory.collect_inventory(orch, settings.load_topology_config({}), {})
        node = result['nodes']['a']
        self.assertEqual(node['pairing_source'], 'pci_fallback')
        self.assertIn('CVS_TOPO_TB_BIN', node['pairing_reason'])
        self.assertEqual(node['backend_nics'], ['ionic_0', 'ionic_1', 'ionic_2', 'ionic_3'])
        self.assertEqual(node['pairing_view']['gpu_count'], 8)

    def test_override_deselecting_nics_fails_their_gpus_without_pci_fallback(self):
        orch = MagicMock()
        orch.orchestrator_type = 'container'
        orch.exec.side_effect = [{'a': 'CVS_TB_BIN /tb'}, {'a': MI455_DPX_TOPOLOGY}, {'a': ''}]
        with (
            patch('cvs.lib.topology.inventory.tool.detect_rocm_path', return_value='/opt/rocm'),
            patch('cvs.lib.topology.inventory.tool.detect_num_cpu_devices', return_value=None),
            patch('cvs.lib.topology.inventory.linux_utils.get_lshw_backend_nic_dict') as lshw,
            patch('cvs.lib.topology.inventory.linux_utils.get_gpu_nic_mapping_dict') as pci,
        ):
            result = inventory.collect_inventory(
                orch, settings.load_topology_config({}), {'NICS': ['ionic_0', 'ionic_1']}
            )
        lshw.assert_not_called()
        pci.assert_not_called()
        node = result['nodes']['a']
        self.assertEqual(node['pairing_source'], 'transferbench')
        self.assertEqual(sorted(node['excluded_gpus']), [4, 5, 6, 7])
        self.assertIn('ionic_2 (not selected by CVS_TOPO_NICS)', node['excluded_gpus'][4])
