"""Unit tests for topology JSON and Run Deck adapters."""

import json
import tempfile
import unittest
from pathlib import Path

from cvs.lib.topology import pairing, report, settings
from cvs.lib.topology.unittests.test_pairing import inventory


class TestTopologyReport(unittest.TestCase):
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
