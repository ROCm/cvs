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

    def test_na_excluded_and_missing_count(self):
        data = inventory(['a', 'b'])
        data['nodes']['b']['topology_error'] = 'no table'
        records = pairing.evaluate_pairing(data)
        self.assertEqual(records['b']['status'], 'na')
        self.assertEqual(records['a']['status'], 'pass')
        data['nodes']['a']['topology']['gpu_count'] = None
        self.assertIn('did not report the GPU count', pairing.evaluate_pairing(data)['a']['findings'][0])
        self.assertEqual(pairing.format_ratio(None), 'unknown')

    def test_probe_errors_do_not_change_pairing_verdict(self):
        data = inventory(['a'])
        data['nodes']['a']['errors'] = ['Node a: NIC ionic_0 has no netdev/IPv4; set CVS_TOPO_NICS']
        self.assertEqual(pairing.evaluate_pairing(data)['a']['status'], 'pass')
        data['nodes']['a']['pairing_errors'] = ['Node a: could not classify backend NICs; set CVS_TOPO_NICS']
        self.assertEqual(pairing.evaluate_pairing(data)['a']['status'], 'fail')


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

    def test_fallback_is_recorded_per_node_and_per_gpu(self):
        data = inventory(['a'])
        node = data['nodes']['a']
        node.update(pairing_source='pci_fallback', pairing_reason='TransferBench left GPU 7 without a backend NIC')
        node['fallback_gpus'] = [7]
        result = pairing.evaluate_pairing(data)['a']
        self.assertEqual(result['pairing_source'], 'pci_fallback')
        self.assertEqual(result['gpus'][7]['source'], 'pci_fallback')
        self.assertEqual(result['gpus'][0]['source'], 'transferbench')
        self.assertIn('PCI-topology fallback', result['advisories'][0])
        self.assertEqual(result['status'], 'pass')

    def test_node_with_no_pairing_source_is_na_with_reason(self):
        data = inventory(['a'])
        node = data['nodes']['a']
        node.update(topology=None, pairing_view=None, pairing_reason='no table; PCI-topology pairing found nothing')
        result = pairing.evaluate_pairing(data)['a']
        self.assertEqual(result['status'], 'na')
        self.assertIn('PCI-topology pairing', result['reason'])

    def test_gpu_paired_with_excluded_nic_fails_naming_nic_and_reason(self):
        data = inventory(['nodeB'])
        node = data['nodes']['nodeB']
        node['pairing_nics'][3]['closest_gpus'] = [6]
        node['excluded_gpus'] = {7: 'bng_re0 (front-end (not a backend NIC per lshw))'}
        result = pairing.evaluate_pairing(data)['nodeB']
        self.assertEqual(result['status'], 'fail')
        self.assertEqual(result['pairing_source'], 'transferbench')
        self.assertIn(
            'Node nodeB: GPU 7 has no closest backend NIC; TransferBench pairs it with excluded NIC '
            'bng_re0 (front-end (not a backend NIC per lshw))',
            result['findings'],
        )
