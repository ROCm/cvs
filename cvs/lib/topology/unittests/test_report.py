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


class TestUnevaluatedReporting(unittest.TestCase):
    def test_unreadable_node_has_a_table_row_and_a_deck_failure(self):
        inv = inventory(['a'])
        inv['nodes']['a'].update(topology=None, topology_error='Node a: set CVS_TOPO_TB_BIN')
        pairs = pairing.evaluate_pairing(inv)
        table = report.pairing_table(pairs)
        self.assertEqual(table['rows'], [['a', '', '', '', '', 'Node a: set CVS_TOPO_TB_BIN']])
        deck = report.build_topology_deck({'inventory': inv, 'pairing': pairs}, {})
        self.assertEqual(deck['groups']['gpu_nic_pairing']['nodes']['a']['status'], 'fail')

    def test_unpicked_nic_advisory_reaches_the_deck(self):
        inv = inventory(['a'])
        inv['nodes']['a']['pairing_nics'].append(
            {'name': 'ionic_9', 'active': True, 'active_raw': 'Yes', 'closest_gpus': [], 'pci_bus': '', 'index': 9}
        )
        pairs = pairing.evaluate_pairing(inv)
        deck = report.build_topology_deck({'inventory': inv, 'pairing': pairs}, {})
        items = deck['groups']['gpu_nic_pairing']['nodes']['a']['items']
        self.assertTrue(any(item['name'] == 'advisory' and item['status'] == 'na' for item in items))
