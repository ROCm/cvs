"""Unit tests for the NIC bandwidth Run Deck records."""

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..', '..'))

from cvs.lib.report.render.heatmap_hover import normalize_cell_grid
from cvs.lib.topology import nic_matrix, nic_reporting


def _matrix(value=100.0):
    inventory = {node: [{'nic': f'nic{i}', 'index': i, 'gpu': 0} for i in range(2)] for node in ('nodeA', 'nodeB')}
    matrix = {}
    for pair in nic_matrix.build_pairs(inventory):
        matrix.setdefault((pair['src_node'], pair['src_nic']), {})[(pair['dst_node'], pair['dst_nic'])] = value
    return matrix


class TestBuildHeatmap(unittest.TestCase):
    def test_opts_into_the_graded_ramp_and_higher_is_better(self):
        heat = nic_reporting.build_heatmap('m', ['r'], ['c'], [[95.0]], threshold=90)
        self.assertEqual(heat['scale'], 'graded')
        self.assertEqual(heat['direction'], 'higher')
        self.assertEqual(heat['threshold'], 90)
        self.assertEqual(heat['unit'], nic_reporting.UNIT)

    def test_a_ragged_grid_is_an_error_not_a_silent_drop(self):
        with self.assertRaises(ValueError):
            nic_reporting.build_heatmap('m', ['r1', 'r2'], ['c'], [[1.0]], threshold=90)
        with self.assertRaises(ValueError):
            nic_reporting.build_heatmap('m', ['r'], ['c1', 'c2'], [[1.0]], threshold=90)

    def test_empty_axes_yield_no_heatmap(self):
        self.assertIsNone(nic_reporting.build_heatmap('m', [], ['c'], [], threshold=90))


class TestNodeHeatmap(unittest.TestCase):
    def test_rows_are_the_nodes_own_nics_and_columns_are_peers_only(self):
        heat = nic_reporting.node_heatmap('nodeA', _matrix(), median=100.0, threshold=90)
        self.assertEqual(heat['rows'], ['nic0', 'nic1'])
        self.assertEqual(heat['cols'], ['nodeB:nic0', 'nodeB:nic1'])
        self.assertNotIn('nodeA:nic0', heat['cols'], 'same-node pairs are never measured')

    def test_values_are_percentages_of_the_median(self):
        matrix = _matrix()
        matrix[('nodeA', 'nic0')][('nodeB', 'nic1')] = 50.0
        heat = nic_reporting.node_heatmap('nodeA', matrix, median=100.0, threshold=90)
        self.assertEqual(heat['values'][0], [100.0, 50.0])

    def test_node_with_no_measurements_has_no_heatmap(self):
        self.assertIsNone(nic_reporting.node_heatmap('nodeZ', _matrix(), median=100.0, threshold=90))


class TestClusterHeatmap(unittest.TestCase):
    def test_grid_covers_every_nic_and_leaves_same_node_cells_empty(self):
        heat = nic_reporting.cluster_heatmap(_matrix(), median=100.0, threshold=90)
        self.assertEqual(heat['rows'], ['nodeA:nic0', 'nodeA:nic1', 'nodeB:nic0', 'nodeB:nic1'])
        self.assertEqual(heat['cols'], heat['rows'])
        # nodeA:nic0 -> nodeA:nic1 was never measured.
        self.assertIsNone(heat['values'][0][1])
        self.assertEqual(heat['values'][0][2], 100.0)


class TestNodeRollup(unittest.TestCase):
    def test_reports_the_worst_nic_pair_between_each_node_pair(self):
        matrix = _matrix()
        matrix[('nodeA', 'nic0')][('nodeB', 'nic1')] = 40.0
        heat = nic_reporting.node_rollup(matrix, median=100.0, threshold=90)
        row = heat['rows'].index('nodeA')
        col = heat['cols'].index('nodeB')
        self.assertEqual(heat['values'][row][col], 40.0)


class TestRecordResults(unittest.TestCase):
    def _record(self, matrix, excluded_by_node=None):
        flags = nic_matrix.flag_outliers(matrix)
        store = {}
        nic_reporting.record_results(
            store, matrix, flags, meta={'suite': 'nic_bandwidth'}, excluded_by_node=excluded_by_node
        )
        return store

    def test_healthy_cluster_records_a_passing_group_for_every_node(self):
        store = self._record(_matrix())
        nodes = store['groups'][nic_reporting.GROUP]['nodes']
        self.assertEqual(sorted(nodes), ['nodeA', 'nodeB'])
        self.assertEqual({record['status'] for record in nodes.values()}, {'pass'})

    def test_a_node_record_carries_only_its_own_grid(self):
        # The node-to-node rollup is cluster-wide. Copying it into all N node
        # records would put N^3 cells in the deck on a large cluster.
        store = self._record(_matrix())
        heatmaps = store['groups'][nic_reporting.GROUP]['nodes']['nodeA']['heatmaps']
        self.assertEqual([heat['name'] for heat in heatmaps], ['NIC bandwidth'])

    def test_the_rollup_is_published_once_beside_the_cluster_grid(self):
        store = self._record(_matrix())
        names = [heat['name'] for heat in store['_meta'][nic_reporting.CLUSTER_GRID_META_KEY]['heatmaps']]
        self.assertEqual(names, ['NIC to NIC bandwidth', 'Node to node (worst NIC pair)'])

    def test_a_node_whose_nics_were_all_excluded_is_still_reported(self):
        # Otherwise the only record of why the node was left out disappears.
        store = self._record(_matrix(), excluded_by_node={'nodeZ': [{'nic': 'nic0', 'reason': 'link is not ACTIVE'}]})
        record = store['groups'][nic_reporting.GROUP]['nodes']['nodeZ']
        self.assertEqual(record['status'], 'na')
        self.assertEqual(record['items'][0]['message'], 'link is not ACTIVE')

    def test_cluster_wide_grid_is_published_through_meta(self):
        store = self._record(_matrix())
        grid = store['_meta'][nic_reporting.CLUSTER_GRID_META_KEY]
        self.assertEqual(grid['heatmaps'][0]['name'], 'NIC to NIC bandwidth')
        self.assertEqual(grid['heatmaps'][0]['scale'], 'graded')

    def test_a_flagged_pair_fails_both_of_its_nodes(self):
        matrix = _matrix()
        matrix[('nodeA', 'nic0')][('nodeB', 'nic1')] = 10.0
        nodes = self._record(matrix)['groups'][nic_reporting.GROUP]['nodes']
        self.assertEqual(nodes['nodeA']['status'], 'fail')
        self.assertEqual(nodes['nodeB']['status'], 'fail')

    def test_excluded_nics_are_listed_with_their_reason(self):
        excluded = {'nodeA': [{'nic': 'nic9', 'reason': 'link is not ACTIVE'}]}
        nodes = self._record(_matrix(), excluded_by_node=excluded)['groups'][nic_reporting.GROUP]['nodes']
        items = nodes['nodeA']['items']
        self.assertEqual(items[0]['message'], 'link is not ACTIVE')
        self.assertEqual(items[0]['status'], 'na')

    def test_empty_matrix_publishes_no_cluster_grid(self):
        store = self._record({})
        self.assertEqual(store['_meta'][nic_reporting.CLUSTER_GRID_META_KEY], {})


class TestExplanationsReachTheRenderedReport(unittest.TestCase):
    """Asserting on the dict is not enough: the deck reads a specific key.

    Rendered through build_topology_deck, which is the seam production uses,
    so a wiring mistake there fails here rather than at the first real run.
    """

    def _render(self, **bandwidth):
        from cvs.lib.report.profile import load_json_profile
        from cvs.lib.report.rundeck.payload import build_rundeck_payload
        from cvs.lib.topology import report as topo_report

        matrix = _matrix()
        bandwidth.setdefault('matrix', matrix)
        bandwidth.setdefault('flags', nic_matrix.flag_outliers(bandwidth['matrix']))
        deck = topo_report.build_topology_deck({'nic_bandwidth': bandwidth}, {'name': 'cluster'})
        # The payload builder reads the store's 'cvs_results_dict'; the
        # profile's sources.results only names the pytest fixture the runner
        # reads the deck out of. The topology deck test does the same.
        payload = build_rundeck_payload(
            profile=load_json_profile('topology_validation'),
            store={'cvs_results_dict': deck},
            provenance={},
            cvs_version='0.4.0',
        )
        return deck, payload['datasets']['status_matrix']['results_table']['rows']

    def test_an_excluded_nic_reason_reaches_the_rendered_results_row(self):
        # Asserting on the payload as a whole would pass even with the wrong
        # key, because the raw record is embedded in it; the builder reads one
        # specific field for the row a reader actually sees.
        _deck, rows = self._render(excluded_by_node={'nodeA': [{'nic': 'nic9', 'reason': 'link is not ACTIVE'}]})
        row = next(row for row in rows if 'nic9 excluded' in str(row))
        self.assertIn('link is not ACTIVE', str(row), f'the reason must render in the row, got {row}')

    def test_a_node_that_failed_discovery_reaches_the_rendered_report(self):
        # It never reached the inventory, so neither the matrix nor the
        # exclusions carry it. Without its own record the deck shows a
        # cluster of healthy nodes and no sign the node went untested.
        deck, rows = self._render(
            node_failures={'nodeZ': ['was not validated: the NIC probe could not run: host unreachable']}
        )
        nodes = deck['groups'][nic_reporting.GROUP]['nodes']
        self.assertIn('nodeZ', nodes, 'a node that failed discovery must still get a record')
        self.assertEqual(nodes['nodeZ']['status'], 'fail', "'na' would read as \"does not apply\"")
        found = [row for row in rows if 'nodeZ' in str(row)]
        self.assertTrue(found, 'the node must appear in the rendered report')
        self.assertIn('host unreachable', str(found), f'the reason must render, got {found}')

    def test_the_cluster_grids_reach_the_profile_binding(self):
        # The card binds datasets.status_matrix.meta.nic_grid; writing the
        # grids under any other key renders an empty card.
        deck, _rows = self._render()
        self.assertTrue(deck['_meta'][nic_reporting.CLUSTER_GRID_META_KEY]['heatmaps'])


class TestDestinationOnlyNodes(unittest.TestCase):
    def test_a_node_measured_only_as_a_destination_still_gets_a_heatmap(self):
        # Under quick coverage only the reference nodes are sources; the rest
        # have incoming measurements and would otherwise show no grid at all.
        inv = {n: [{'nic': 'nic0', 'index': 0, 'gpu': 0}] for n in ('nodeA', 'nodeB', 'nodeC')}
        pairs = nic_matrix.build_pairs(inv, coverage='quick')
        matrix = {}
        for pair in pairs:
            source = (pair['src_node'], pair['src_nic'])
            matrix.setdefault(source, {})[(pair['dst_node'], pair['dst_nic'])] = 100.0
        self.assertNotIn('nodeC', {s[0] for s in matrix}, 'nodeC must be destination-only for this test')

        heat = nic_reporting.node_heatmap('nodeC', matrix, 100.0, 90)
        self.assertIsNotNone(heat)
        self.assertEqual(heat['rows'], ['nic0'], "the node's own NICs stay on the rows")
        self.assertEqual(heat['row_label'], 'destination NIC')
        self.assertEqual(heat['col_label'], 'source NIC')
        self.assertTrue(all(cell is not None for row in heat['values'] for cell in row))


class TestAFlaggedPairIsNotRoundedIntoHealth(unittest.TestCase):
    """The renderer picks a colour by comparing the cell against the
    threshold. Rounding the percentage first lifts a pair that is below it
    onto the boundary, so the deck shows a healthier grade than the verdict."""

    def test_a_pair_just_below_threshold_keeps_its_grade(self):
        from cvs.lib.report.rundeck.runtime.cards import graded_heat_class

        # 41.399 of a 46 median is 89.998%: flagged by the suite, and shown
        # one grade better once rounded to 90.00.
        pct = nic_reporting._percent(41.399, 46.0)
        self.assertLess(pct, 90.0, f'the percentage must stay below the threshold, got {pct}')
        self.assertEqual(graded_heat_class(pct, 90), graded_heat_class(41.399 / 46.0 * 100, 90))

    def test_the_rendered_number_is_still_readable(self):
        from cvs.lib.report.rundeck.runtime.cards import fmt_num

        self.assertEqual(fmt_num(nic_reporting._percent(41.399, 46.0)), '90.0')

    def test_an_exact_median_is_one_hundred(self):
        self.assertEqual(nic_reporting._percent(46.0, 46.0), 100.0)


class TestHeatmapHoverSharesOneRule(unittest.TestCase):
    """build_heatmap refuses a bad hover, but by the same rule as the others."""

    def _heatmap(self, hover):
        return nic_reporting.build_heatmap('h', ['r'], ['c1', 'c2'], [[1.0, 2.0]], 90, hover=hover)

    def test_a_none_cell_matches_what_the_shared_rule_produces(self):
        shared, problem = normalize_cell_grid([[None, 'x']], 1, 2)
        self.assertEqual(problem, '')
        self.assertEqual(self._heatmap([[None, 'x']])['hover'], shared)

    def test_absent_hover_adds_no_key(self):
        self.assertNotIn('hover', self._heatmap(None))

    def test_a_bad_shape_is_refused_rather_than_dropped(self):
        # Deliberately a different policy from the builder and the renderer:
        # this function assembles the grid, so a wrong shape is an authoring
        # mistake rather than untrusted input.
        for bad in ([['a']], [['a', 'b'], ['c', 'd']], 'nope'):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self._heatmap(bad)


if __name__ == '__main__':
    unittest.main()


class TestBlockedCells(unittest.TestCase):
    """A same-node cell reads differently from a measurement that went missing."""

    def setUp(self):
        self.matrix = {
            ('n1', 'nic0'): {('n2', 'nic0'): 100.0, ('n2', 'nic1'): 90.0},
            ('n2', 'nic0'): {('n1', 'nic0'): 100.0},
        }

    def test_the_cluster_grid_marks_its_same_node_blocks(self):
        heat = nic_reporting.cluster_heatmap(self.matrix, 100.0, 90.0)
        by_cell = {}
        for row_index, row in enumerate(heat['rows']):
            for col_index, col in enumerate(heat['cols']):
                by_cell[(row, col)] = heat['cell_status'][row_index][col_index]
        self.assertEqual(by_cell[('n1:nic0', 'n1:nic0')], 'blocked')
        self.assertEqual(by_cell[('n1:nic0', 'n2:nic0')], '')

    def test_a_cross_node_pair_that_went_missing_is_not_marked_blocked(self):
        # ('n2','nic0') -> ('n2','nic1') is absent from the matrix, but it is
        # a same-node pair, so it is blocked. The missing cross-node cell
        # ('n2','nic0') -> ('n1','nic1') must stay unmarked so it reads as a
        # measurement that did not arrive.
        heat = nic_reporting.cluster_heatmap(self.matrix, 100.0, 90.0)
        row = heat['rows'].index('n2:nic0')
        col = heat['cols'].index('n2:nic1')
        self.assertEqual(heat['cell_status'][row][col], 'blocked')
        self.assertIsNone(heat['values'][row][col])

    def test_the_grid_explains_what_blocked_means(self):
        heat = nic_reporting.cluster_heatmap(self.matrix, 100.0, 90.0)
        self.assertIn('only cross-node pairs', heat['blocked_note'])

    def test_the_node_rollup_marks_its_diagonal(self):
        heat = nic_reporting.node_rollup(self.matrix, 100.0, 90.0)
        self.assertEqual(heat['cell_status'][0][0], 'blocked')
        self.assertEqual(heat['cell_status'][0][1], '')

    def test_node_names_reach_both_cluster_grids(self):
        names = {'n1': 'node-a'}
        self.assertIn('node-a:nic0', nic_reporting.cluster_heatmap(self.matrix, 100.0, 90.0, names)['rows'])
        self.assertIn('node-a', nic_reporting.node_rollup(self.matrix, 100.0, 90.0, names)['rows'])

    def test_a_per_node_heatmap_labels_its_peer_columns_by_name(self):
        heat = nic_reporting.node_heatmap('n1', self.matrix, 100.0, 90.0, {'n2': 'node-b'})
        self.assertIn('node-b:nic0', heat['cols'])

    def test_a_misshapen_verdict_grid_is_refused_rather_than_drawn_askew(self):
        with self.assertRaises(ValueError) as caught:
            nic_reporting.build_heatmap('x', ['a'], ['b', 'c'], [[1, 2]], 90.0, cell_status=[['pass']])
        self.assertIn('cell_status', str(caught.exception))
