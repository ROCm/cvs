"""Unit tests for topology JSON and Run Deck adapters."""

import json
import tempfile
import unittest
from pathlib import Path

from cvs.lib.topology import pairing, rails, report, settings
from cvs.lib.topology.unittests.test_rails import rail_inventory, rail_links
from cvs.lib.topology.unittests.test_pairing import inventory


class TestTopologyReport(unittest.TestCase):
    def test_rail_json_and_deck(self):
        inv = rail_inventory(['nodeA', 'nodeB'])
        links = rail_links(['nodeA', 'nodeB'])
        result = rails.evaluate_rails(inv, links)
        nic_ipv4 = {'nodeA': {'ionic_0': {'netdev': 'benic0', 'ipv4': '10.1.0.1', 'cidr': '10.1.0.1/24'}}}
        doc = report.build_topology_json(None, inv, None, None, rails=result, nic_ipv4=nic_ipv4, links=links)
        wire = doc['rail_validation']['nodes']['nodeA']['wiring']['ionic_0']
        self.assertIn('Celestica', wire['switch'])
        self.assertEqual(wire['port_id'], 'nodeA-Eth0')
        self.assertIn('Celestica', wire['rail'])
        self.assertEqual(doc['nic_ipv4'], nic_ipv4)
        self.assertIn('benic0', doc['nodes']['nodeA']['ipv4_addresses'])
        json.dumps(doc)
        deck = report.build_topology_deck({'inventory': inv, 'rails': result}, {})
        self.assertIn('rail_validation', deck['groups'])
        self.assertTrue({'rail_findings', 'rails', 'rail_map'} <= set(deck['tables']))
        heatmap = deck['heatmaps'][0]
        self.assertEqual(heatmap['rows'], ['nodeA', 'nodeB'])
        self.assertEqual(heatmap['cols'], [f'GPU {gpu}' for gpu in range(8)])
        items = deck['groups']['rail_validation']['nodes']['nodeA']['items']
        self.assertTrue(any(item['status'] == 'pass' and 'Advisory' in item['message'] for item in items))
        self.assertNotIn('heatmaps', report.build_topology_deck({'rails': None}, {}))

    def test_json_full_and_partial(self):
        inv = inventory(['a'])
        pairs = pairing.evaluate_pairing(inv)
        resolved = settings.resolve_settings(settings.load_topology_config({}), {}, inv)
        doc = report.build_topology_json(resolved, inv, pairs, {'a': True})
        self.assertEqual(doc['gpu_nic_pairing']['a']['gpus_per_nic'], '2')
        self.assertIn('preflight test_node_health', doc['scaleup_admission'])
        self.assertEqual(len(report.pairing_table(pairs)['rows']), 8)
        partial = report.build_topology_json(None, None, None, None)
        self.assertEqual(partial['nodes'], {})
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'topology.json'
            report.write_topology_json(doc, path)
            self.assertEqual(json.loads(path.read_text())['gpu_nic_pairing']['a']['gpu_count'], 8)

    def test_deck_full_and_partial(self):
        inv = inventory(['a'])
        pairs = pairing.evaluate_pairing(inv)
        state = {
            'inventory': inv,
            'pairing': pairs,
            'reachability': {'a': True},
            'settings': settings.resolve_settings(settings.load_topology_config({}), {}, inv),
        }
        deck = report.build_topology_deck(state, {'name': 'cluster'})
        self.assertEqual(list(deck['groups']), ['node_reachability', 'gpu_nic_pairing'])
        cell = deck['groups']['gpu_nic_pairing']['nodes']['a']
        self.assertEqual(len(cell['items']), 8)
        self.assertIn('8 PASSED', cell['items_summary'])
        self.assertIn('resolved_settings', deck['tables'])
        self.assertEqual(report.build_topology_deck({}, {})['groups'], {})
        self.assertEqual(
            report.build_topology_deck({'pairing': {'a': {'status': 'na'}}}, {})['groups']['gpu_nic_pairing']['nodes'][
                'a'
            ]['status'],
            'na',
        )


class TestPairingSourceReporting(unittest.TestCase):
    def setUp(self):
        self.inv = inventory(['a'])
        node = self.inv['nodes']['a']
        node.update(pairing_source='pci_fallback', pairing_reason='TransferBench left GPU 7 without a backend NIC')
        node['fallback_gpus'] = [7]
        node['pairing_nics'][3]['closest_gpus'] = [6, 7]
        self.pairs = pairing.evaluate_pairing(self.inv)

    def test_source_is_in_json_table_resolved_settings_and_deck(self):
        resolved = settings.resolve_settings(settings.load_topology_config({}), {}, self.inv)
        doc = report.build_topology_json(resolved, self.inv, self.pairs, {'a': True})
        self.assertEqual(doc['gpu_nic_pairing']['a']['pairing_source'], 'pci_fallback')
        self.assertTrue(doc['gpu_nic_pairing']['a']['advisories'])
        row = next(row for row in resolved.rows() if row['name'] == 'GPU-NIC pairing source')
        self.assertIn('pci_fallback', row['value'])
        table = report.pairing_table(self.pairs)
        self.assertEqual(table['headers'][-2], 'Pairing source')
        self.assertEqual(table['rows'][7][-2], 'pci_fallback')
        deck = report.build_topology_deck({'inventory': self.inv, 'pairing': self.pairs}, {})
        items = deck['groups']['gpu_nic_pairing']['nodes']['a']['items']
        self.assertTrue(any(item['name'] == 'advisory' and item['status'] == 'na' for item in items))
