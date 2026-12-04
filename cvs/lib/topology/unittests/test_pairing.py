"""Synthetic cluster pairing verdict tests."""

import copy
import unittest

from cvs.lib.topology import pairing
from cvs.lib.topology.unittests.fixtures import MI455_DPX_TOPOLOGY
from cvs.lib.transferbench.tool import parse_topology_table


def inventory(nodes):
    topology = parse_topology_table(MI455_DPX_TOPOLOGY)
    base = {'topology': topology, 'topology_error': '', 'pairing_nics': topology['nics'][:4], 'errors': []}
    return {'nodes': {node: copy.deepcopy(base) for node in nodes}}


class TestPairing(unittest.TestCase):
    def test_mi455_dpx_passes(self):
        result = pairing.evaluate_pairing(inventory(['nodeA']))['nodeA']
        self.assertEqual(result['status'], 'pass')
        self.assertEqual(pairing.format_ratio(result['gpus_per_nic']), '2')
        self.assertEqual(len(result['gpus']), 8)

    def test_gpu_without_nic(self):
        data = inventory(['nodeB'])
        data['nodes']['nodeB']['pairing_nics'][-1]['closest_gpus'] = [6]
        result = pairing.evaluate_pairing(data)['nodeB']
        self.assertIn('Node nodeB: GPU 7 has no closest backend NIC', result['findings'])

    def test_inactive_nic(self):
        data = inventory(['nodeB'])
        data['nodes']['nodeB']['pairing_nics'][2].update(active=False, active_raw='No')
        result = pairing.evaluate_pairing(data)['nodeB']
        self.assertTrue(any('ionic_2 is not Active' in finding for finding in result['findings']))
        self.assertEqual(result['gpus'][4]['status'], 'fail')
        self.assertEqual(result['gpus'][5]['status'], 'fail')

    def test_down_nic_that_no_gpu_picks_fails_as_not_active(self):
        data = inventory(['nodeB'])
        nics = data['nodes']['nodeB']['pairing_nics']
        for gpu in nics[2]['closest_gpus']:
            nics[1]['closest_gpus'].append(gpu)
        nics[2].update(active=False, active_raw='No', closest_gpus=[])
        result = pairing.evaluate_pairing(data)['nodeB']
        self.assertEqual(result['status'], 'fail')
        self.assertIn("Node nodeB: NIC ionic_2 is not Active (TransferBench reports 'No')", result['findings'])

    def test_ratio_majority_and_tie(self):
        data = inventory(['nodeA', 'nodeB', 'nodeC'])
        for idx in range(4, 8):
            data['nodes']['nodeC']['pairing_nics'].append(
                {
                    'name': f'ionic_{idx}',
                    'active': True,
                    'active_raw': 'Yes',
                    'closest_gpus': [idx],
                    'pci_bus': '',
                    'index': idx,
                }
            )
        results = pairing.evaluate_pairing(data)
        self.assertTrue(any('majority 2' in finding for finding in results['nodeC']['findings']))
        self.assertEqual(results['nodeA']['status'], 'pass')
        tie = pairing.evaluate_pairing({'nodes': {'nodeA': data['nodes']['nodeA'], 'nodeC': data['nodes']['nodeC']}})
        self.assertTrue(all(any('no majority' in finding for finding in result['findings']) for result in tie.values()))

    def test_pattern_mismatch(self):
        data = inventory(['a', 'b', 'c'])
        data['nodes']['c']['pairing_nics'][0]['closest_gpus'] = [2, 3]
        data['nodes']['c']['pairing_nics'][1]['closest_gpus'] = [0, 1]
        records = pairing.evaluate_pairing(data)
        self.assertTrue(any('pattern' in finding for finding in records['c']['findings']))

    def test_unreachable_is_na_and_missing_count_fails(self):
        data = inventory(['a', 'b'])
        data['nodes']['b'].update(topology=None, topology_error='gone', unreachable=True)
        records = pairing.evaluate_pairing(data)
        self.assertEqual(records['b']['status'], 'na')
        self.assertEqual(records['b']['findings'], [])
        self.assertEqual(records['a']['status'], 'pass')
        data['nodes']['a']['topology']['gpu_count'] = None
        self.assertIn('did not report the GPU count', pairing.evaluate_pairing(data)['a']['findings'][0])
        self.assertEqual(pairing.format_ratio(None), 'unknown')

    def test_unevaluated_reachable_node_fails_naming_tb_bin(self):
        data = inventory(['a', 'b'])
        data['nodes']['b'].update(
            topology=None, topology_error='CVS_TOPO_TB_BIN=/nonexistent is not an executable TransferBench on b'
        )
        records = pairing.evaluate_pairing(data)
        self.assertEqual(records['b']['status'], 'fail')
        self.assertIn('CVS_TOPO_TB_BIN', records['b']['findings'][0])
        self.assertEqual(records['a']['status'], 'pass')
        data['nodes']['b']['topology_error'] = ''
        self.assertIn('CVS_TOPO_TB_BIN', pairing.evaluate_pairing(data)['b']['findings'][0])

    def test_selection_errors_fail_the_node(self):
        data = inventory(['a'])
        data['nodes']['a']['errors'] = ['Node a: could not classify backend NICs; set CVS_TOPO_NICS']
        self.assertEqual(pairing.evaluate_pairing(data)['a']['status'], 'fail')

    def test_no_majority_flags_every_node(self):
        # Ratios 2, 2, 4/3, 4/3, 1 give two tied leaders and a lone third value.
        data = inventory([f'n{i}' for i in range(5)])
        for node, nic_count in zip(data['nodes'], (4, 4, 6, 6, 8)):
            data['nodes'][node]['pairing_nics'] = [
                {
                    'name': f'ionic_{idx}',
                    'active': True,
                    'active_raw': 'Yes',
                    'closest_gpus': [gpu for gpu in range(8) if gpu % nic_count == idx],
                    'pci_bus': '',
                    'index': idx,
                }
                for idx in range(nic_count)
            ]
        records = pairing.evaluate_pairing(data)
        for node, record in records.items():
            with self.subTest(node=node):
                self.assertEqual(record['status'], 'fail')
                self.assertTrue(
                    any('no majority' in finding and 'GPUs per NIC' in finding for finding in record['findings'])
                )

    def test_expected_counts_match_mismatch(self):
        self.assertEqual(pairing.evaluate_pairing(inventory(['a']), 8, 4)['a']['status'], 'pass')
        records = pairing.evaluate_pairing(inventory(['a']), 4, 2)
        self.assertEqual(records['a']['status'], 'fail')
        self.assertIn('Node a: expected 4 GPUs (CVS_TOPO_EXPECTED_GPUS), found 8', records['a']['findings'])
        self.assertIn('Node a: expected 2 backend NICs (CVS_TOPO_EXPECTED_NICS), found 4', records['a']['findings'])

    def test_expected_counts_check_every_node_even_when_the_vote_agrees(self):
        records = pairing.evaluate_pairing(inventory(['a', 'b', 'c']), 16)
        self.assertTrue(all(record['status'] == 'fail' for record in records.values()))


class TestPairingAdvisories(unittest.TestCase):
    def test_more_nics_than_gpus_keeps_unpicked_nics_as_info(self):
        topology = {'gpu_count': 4, 'gpus': {}}
        nics = [
            {
                'name': f'ionic_{idx}',
                'active': True,
                'active_raw': 'Yes',
                'closest_gpus': [idx] if idx < 4 else [],
                'pci_bus': '',
                'index': idx,
            }
            for idx in range(8)
        ]
        result = pairing.evaluate_node_pairing('a', topology, nics)
        self.assertEqual(result['status'], 'pass')
        self.assertEqual(pairing.format_ratio(result['gpus_per_nic']), '1/2')
        self.assertEqual(
            result['advisories'][:1],
            ['Node a: no GPU selects ionic_4 as its closest NIC'],
        )
        self.assertEqual(len(result['advisories']), 4)

    def test_gpu_paired_with_excluded_nic_fails_naming_nic_and_reason(self):
        data = inventory(['nodeB'])
        node = data['nodes']['nodeB']
        node['pairing_nics'][3]['closest_gpus'] = [6]
        node['excluded_gpus'] = {7: 'bng_re0 (front-end (not a backend NIC per lshw))'}
        result = pairing.evaluate_pairing(data)['nodeB']
        self.assertEqual(result['status'], 'fail')
        self.assertIn(
            'Node nodeB: GPU 7 has no closest backend NIC; TransferBench pairs it with excluded NIC '
            'bng_re0 (front-end (not a backend NIC per lshw))',
            result['findings'],
        )
