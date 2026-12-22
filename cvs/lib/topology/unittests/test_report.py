"""Unit tests for topology JSON and Run Deck adapters."""

import json
import tempfile
import unittest
from pathlib import Path

from cvs.lib.topology import pairing, rails, report, settings
from cvs.lib.topology.unittests.fixtures import SINGLE_SWITCH_NAME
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
        self.assertTrue({'rail_findings', 'switches', 'rail_key', 'rail_map'} <= set(deck['tables']))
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


class TestRailCards(unittest.TestCase):
    """The switches, the per-GPU key, and the wiring are three different things."""

    def setUp(self):
        self.inv = rail_inventory(['nodeA', 'nodeB'])
        self.single = rails.evaluate_rails(self.inv, rail_links(['nodeA', 'nodeB']))
        self.multi = rails.evaluate_rails(self.inv, rail_links(['nodeA', 'nodeB'], multi=True))

    def test_a_single_switch_fabric_still_names_its_switch(self):
        # The defect: the card headed "Rails" rendered the per-GPU key, which
        # on one switch is a list of subnets, so no card ever named a switch.
        tables = report.rail_tables(self.single)
        self.assertEqual(tables['switches']['rows'][0][1], SINGLE_SWITCH_NAME)
        self.assertEqual(tables['switches']['rows'][0][3], 8)

    def test_the_key_column_says_what_it_is_keyed_on(self):
        self.assertIn('subnet', report.rail_tables(self.single)['rail_key']['headers'][2])
        self.assertIn('switch', report.rail_tables(self.multi)['rail_key']['headers'][2])

    def test_the_wiring_table_drops_the_repeated_chassis_column(self):
        headers = report.rail_tables(self.single)['rail_map']['headers']
        self.assertNotIn('Chassis ID', headers)
        self.assertIn('Switch port', headers)

    def test_the_wiring_row_keeps_the_front_panel_label(self):
        rows = report.rail_tables(self.single)['rail_map']['rows']
        self.assertTrue(any('Ethernet' in str(row[6]) for row in rows), rows[0])

    def test_an_unreachable_node_row_still_matches_the_header_width(self):
        inv = rail_inventory(['nodeA'])
        result = rails.evaluate_rails(inv, {})
        tables = report.rail_tables(result)
        width = len(tables['rail_map']['headers'])
        for row in tables['rail_map']['rows']:
            self.assertEqual(len(row), width)

    def test_node_names_replace_addresses_across_every_rail_table(self):
        names = {'nodeA': 'node-a'}
        tables = report.rail_tables(self.single, names)
        self.assertEqual(tables['rail_map']['rows'][0][0], 'node-a')


class TestPortLabel(unittest.TestCase):
    def test_both_names_are_shown_when_they_differ(self):
        self.assertEqual(report.port_label({'port_id': 'Ethernet40', 'port_descr': 'Eth6/1'}), 'Eth6/1 (Ethernet40)')

    def test_one_name_is_not_printed_twice(self):
        self.assertEqual(report.port_label({'port_id': 'Eth6/1', 'port_descr': 'Eth6/1'}), 'Eth6/1')

    def test_either_alone_is_enough(self):
        self.assertEqual(report.port_label({'port_id': 'Ethernet40', 'port_descr': ''}), 'Ethernet40')
        self.assertEqual(report.port_label({'port_id': '', 'port_descr': 'Eth6/1'}), 'Eth6/1')

    def test_a_neighbour_that_never_answered_yields_nothing(self):
        self.assertEqual(report.port_label({}), '')
        self.assertEqual(report.port_label(None), '')


class TestRailHeatmapColouring(unittest.TestCase):
    """The number is the rail key; the colour is whether the nodes agree."""

    def test_a_rail_key_is_not_coloured_by_magnitude(self):
        # Key 8 is not "hotter" than key 1 -- the order is only the sort order
        # of the keys -- so the grid states a verdict instead of a ramp.
        result = rails.evaluate_rails(rail_inventory(['nodeA', 'nodeB']), rail_links(['nodeA', 'nodeB']))
        heat = report.rail_heatmap(result)
        # No threshold and no scale is what sent this grid down the renderer's
        # continuous-ramp branch; a verdict per cell is what replaces it.
        self.assertNotIn('threshold', heat)
        self.assertNotIn('scale', heat)
        self.assertEqual(len(heat['cell_status']), len(heat['rows']))
        self.assertEqual(len(heat['cell_status'][0]), len(heat['cols']))
        self.assertTrue(all(cell in ('pass', 'fail', 'na') for row in heat['cell_status'] for cell in row))

    def test_a_disagreeing_gpu_is_marked_failed_on_a_multi_switch_fabric(self):
        inv = rail_inventory(['nodeA', 'nodeB', 'nodeC'])
        links = rail_links(['nodeA', 'nodeB', 'nodeC'], multi=True)
        # Move one GPU's NIC onto another leaf so the nodes disagree.
        links['nodeC']['neighbors']['benic2']['sysname'] = 'leaf-0'
        links['nodeC']['neighbors']['benic2']['chassis_id'] = 'aa:bb:cc:00'
        heat = report.rail_heatmap(rails.evaluate_rails(inv, links))
        self.assertIn('fail', [cell for row in heat['cell_status'] for cell in row])

    def test_a_cell_with_no_key_is_neither_a_pass_nor_a_fail(self):
        self.assertEqual(report._rail_cell_status(None), 'na')
        self.assertEqual(report._rail_cell_status({'key_index': None, 'status': 'pass'}), 'na')

    def test_the_hover_carries_the_reason_the_colour_cannot(self):
        result = rails.evaluate_rails(rail_inventory(['nodeA', 'nodeB']), rail_links(['nodeA', 'nodeB']))
        heat = report.rail_heatmap(result)
        self.assertEqual(len(heat['hover']), len(heat['rows']))

    def test_node_names_reach_the_heatmap_rows(self):
        result = rails.evaluate_rails(rail_inventory(['nodeA', 'nodeB']), rail_links(['nodeA', 'nodeB']))
        self.assertIn('node-a', report.rail_heatmap(result, {'nodeA': 'node-a'})['rows'])


class TestWiringDiagramData(unittest.TestCase):
    def test_every_backend_nic_becomes_a_link(self):
        result = rails.evaluate_rails(rail_inventory(['nodeA', 'nodeB']), rail_links(['nodeA', 'nodeB']))
        diagram = report.wiring_diagram(result)
        self.assertEqual(len(diagram['nodes']), 2)
        self.assertEqual(sum(len(node['links']) for node in diagram['nodes']), 8)
        self.assertEqual(diagram['switches'][0]['links'], 8)

    def test_a_fabric_with_no_neighbours_draws_nothing(self):
        result = rails.evaluate_rails(rail_inventory(['nodeA']), {})
        self.assertIsNone(report.wiring_diagram(result))

    def test_no_rails_at_all_draws_nothing(self):
        self.assertIsNone(report.wiring_diagram(None))

    def test_a_link_carries_the_gpu_its_nic_belongs_to(self):
        result = rails.evaluate_rails(rail_inventory(['nodeA']), rail_links(['nodeA']))
        link = report.wiring_diagram(result)['nodes'][0]['links'][0]
        self.assertIsNotNone(link['gpu'])
        self.assertIn('Eth', link['port'])

    def test_the_diagram_is_published_for_the_deck_to_bind(self):
        inv = rail_inventory(['nodeA', 'nodeB'])
        result = rails.evaluate_rails(inv, rail_links(['nodeA', 'nodeB']))
        deck = report.build_topology_deck({'inventory': inv, 'rails': result}, {})
        self.assertIn('wiring_diagram', deck['_meta'])


class TestDeckNodeLabels(unittest.TestCase):
    def test_resolved_hostnames_reach_the_deck_meta(self):
        inv = rail_inventory(['nodeA', 'nodeB'])
        result = rails.evaluate_rails(inv, rail_links(['nodeA', 'nodeB']))
        state = {'inventory': inv, 'rails': result, 'hostnames': {'nodeA': 'node-a', 'nodeB': 'node-b'}}
        deck = report.build_topology_deck(state, {})
        self.assertEqual(deck['_meta']['node_labels'], {'nodeA': 'node-a', 'nodeB': 'node-b'})

    def test_the_group_keys_stay_the_node_keys_the_cluster_file_uses(self):
        # The label is for the reader; the key is what every group, table and
        # grid joins on, so renaming it would break the join.
        inv = rail_inventory(['nodeA'])
        result = rails.evaluate_rails(inv, rail_links(['nodeA']))
        deck = report.build_topology_deck({'inventory': inv, 'rails': result, 'hostnames': {'nodeA': 'node-a'}}, {})
        self.assertIn('nodeA', deck['groups']['rail_validation']['nodes'])

    def test_no_hostnames_collected_leaves_the_deck_unlabelled(self):
        inv = rail_inventory(['nodeA'])
        result = rails.evaluate_rails(inv, rail_links(['nodeA']))
        deck = report.build_topology_deck({'inventory': inv, 'rails': result}, {})
        self.assertEqual(deck['_meta']['node_labels'], {})
