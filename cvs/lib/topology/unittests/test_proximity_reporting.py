"""Unit tests for the proximity Run Deck records.

Where a test is about something a reader sees, it asserts on the rendered
HTML rather than on the record that fed it: a value recorded correctly and
dropped by the renderer passes every structure-level test there is.
"""

import unittest

from cvs.lib.report.rundeck.dataset_builders.status_matrix import build_status_matrix_datasets
from cvs.lib.report.rundeck.runtime.cards import DeckCardRenderer
from cvs.lib.topology import proximity, proximity_reporting
from cvs.lib.topology.unittests.test_proximity import _three_tier_cluster


def inferred():
    latencies, rails = _three_tier_cluster()
    return proximity.infer(latencies, rails)


class TestNodeGrid(unittest.TestCase):
    def test_the_grid_is_node_by_node_not_nic_by_nic(self):
        grid = proximity_reporting.node_grid(inferred())
        self.assertEqual(grid['rows'], ['n1', 'n2', 'n3', 'n4'])
        self.assertEqual(grid['cols'], ['n1', 'n2', 'n3', 'n4'])

    def test_cells_carry_the_switch_count_and_the_diagonal_is_blank(self):
        grid = proximity_reporting.node_grid(inferred())
        index = {node: position for position, node in enumerate(grid['rows'])}
        self.assertEqual(grid['values'][index['n1']][index['n2']], 1)
        self.assertEqual(grid['values'][index['n1']][index['n3']], 5)
        self.assertIsNone(grid['values'][index['n1']][index['n1']])

    def test_fewer_switches_is_better(self):
        # A grid graded the other way would colour a five-hop pair as healthy.
        grid = proximity_reporting.node_grid(inferred())
        self.assertEqual(grid['direction'], 'lower')
        self.assertEqual(grid['threshold'], proximity_reporting.BEST_SWITCHES)
        self.assertEqual(grid['unit'], proximity_reporting.UNIT)

    def test_the_hover_carries_the_latency_and_its_distance_from_baseline(self):
        grid = proximity_reporting.node_grid(inferred())
        index = {node: position for position, node in enumerate(grid['rows'])}
        self.assertIn('us', grid['hover'][index['n1']][index['n2']])
        self.assertIn('vs baseline', grid['hover'][index['n1']][index['n3']])
        self.assertEqual(grid['hover'][index['n1']][index['n1']], '')

    def test_a_run_that_measured_nothing_has_no_grid(self):
        self.assertIsNone(proximity_reporting.node_grid(proximity.infer({}, {})))

    def test_no_baseline_still_renders_the_latency_without_a_delta(self):
        latencies, _ = _three_tier_cluster()
        result = proximity.infer(latencies, {})
        result['node_hops'] = {('n1', 'n2'): {'switches': 1, 'max_switches': 1, 'median_switches': 1, 'nic_pairs': 1}}
        grid = proximity_reporting.node_grid(result)
        hover = grid['hover'][0][1]
        self.assertIn('us', hover)
        self.assertNotIn('vs baseline', hover)


class TestRendered(unittest.TestCase):
    """What the Run Deck actually shows, not what the record holds."""

    def _render(self, store):
        datasets = build_status_matrix_datasets({'results': store, 'cvs_results_dict': store}, {})
        grid = datasets['meta'][proximity_reporting.CLUSTER_GRID_META_KEY]
        return DeckCardRenderer().render_metric_charts({}, {}, grid)

    def test_the_hover_reaches_the_rendered_cell(self):
        store = proximity_reporting.record_results({}, inferred())
        html = self._render(store)
        self.assertIn('Estimated switches between nodes', html)
        self.assertIn('vs baseline', html)
        self.assertIn("title='n1 → n3:", html)

    def test_an_unmeasured_node_keeps_its_reason_in_the_deck_cell(self):
        store = proximity_reporting.record_results(
            {}, inferred(), skipped_by_node={'n9': 'ib_write_lat was not found; install perftest'}
        )
        datasets = build_status_matrix_datasets({'results': store, 'cvs_results_dict': store}, {})
        cell = datasets['grid']['n9'][proximity_reporting.GROUP]
        self.assertEqual(cell['status'], 'na')
        self.assertIn('install perftest', cell['items_summary'])
        self.assertIn('install perftest', cell['items'][0]['message'])


class TestRecords(unittest.TestCase):
    def test_a_measured_node_passes_and_names_its_group(self):
        store = proximity_reporting.record_results({}, inferred())
        record = store['groups'][proximity_reporting.GROUP]['nodes']['n1']
        self.assertEqual(record['status'], 'pass')
        self.assertIn('group of 2 node(s)', record['items_summary'])

    def test_a_failed_node_cannot_read_as_healthy(self):
        # The deck must not contradict the verdict pytest reported.
        store = proximity_reporting.record_results(
            {}, inferred(), node_failures={'n2': ['was not measured: the round did not run']}
        )
        record = store['groups'][proximity_reporting.GROUP]['nodes']['n2']
        self.assertEqual(record['status'], 'fail')
        self.assertIn('was not measured', record['items_summary'])

    def test_a_slow_pair_fails_the_node_it_touches(self):
        latencies, rails = _three_tier_cluster()
        latencies[proximity.pair_key(('n1', 'nic1'), ('n3', 'nic0'))] = 4.45
        store = proximity_reporting.record_results({}, proximity.infer(latencies, rails))
        nodes = store['groups'][proximity_reporting.GROUP]['nodes']
        self.assertEqual(nodes['n1']['status'], 'fail')
        self.assertEqual(nodes['n2']['status'], 'pass')

    def test_a_single_switch_cluster_records_one_hop_everywhere(self):
        store = proximity_reporting.record_results({}, proximity.single_switch_result(['n1', 'n2']))
        nodes = store['groups'][proximity_reporting.GROUP]['nodes']
        self.assertEqual(nodes['n1']['status'], 'pass')
        self.assertIn('1 switch(es)', nodes['n1']['items'][0]['message'])


class TestTables(unittest.TestCase):
    def test_groups_table_lists_the_members(self):
        table = proximity_reporting.group_table(inferred())
        self.assertEqual(table['rows'], [[0, 2, 'n1, n2'], [1, 2, 'n3, n4']])

    def test_the_summary_says_the_estimate_includes_cable_delay(self):
        rows = dict((row[0], row[1]) for row in proximity_reporting.summary_table(inferred())['rows'])
        self.assertIn('includes cable delay', rows['Per-switch estimate note'])
        self.assertIn('us', rows['Estimated delay per switch'])
        self.assertEqual(rows['Tiers found'], '3')

    def test_one_tier_leaves_the_per_switch_delay_blank(self):
        # Not "0.000 us", which would read as "switches are free", and not a
        # sentence of its own either: the reason has its own row, and a second
        # wording here is what made the table answer "nothing" three ways.
        result = proximity.infer(
            {proximity.pair_key(('n1', 'a'), ('n2', 'a')): 2.1},
            {('n1', 'a'): ('leaf-0', 'aa'), ('n2', 'a'): ('leaf-0', 'aa')},
        )
        rows = dict((row[0], row[1]) for row in proximity_reporting.summary_table(result)['rows'])
        self.assertEqual(rows['Estimated delay per switch'], proximity_reporting.NOTHING)

    def test_a_count_of_zero_stays_a_number(self):
        # A count that was taken and came back zero is a result, not an absent
        # quantity, so it does not borrow the blank marker.
        rows = dict((row[0], row[1]) for row in proximity_reporting.summary_table(proximity.infer({}, {}))['rows'])
        self.assertEqual(rows['NIC pairs measured'], '0')
        self.assertEqual(rows['Tiers found'], '0')
        self.assertEqual(rows['One-switch baseline'], proximity_reporting.NOTHING)

    def test_an_unanswered_run_leads_with_why(self):
        rows = proximity_reporting.summary_table(proximity.infer({}, {}))['rows']
        self.assertEqual(rows[0][0], 'Not fully answered')
        self.assertIn('no NIC pair returned a latency', rows[0][1])


if __name__ == '__main__':
    unittest.main()


class TestGridSuppression(unittest.TestCase):
    """A grid is drawn only when something was measured."""

    def test_a_single_switch_fabric_draws_no_grid(self):
        # Every pair is one hop by construction and no latency is taken. The
        # grid used to render all-1 cells coloured as passes with an empty
        # tooltip -- a clean verdict for a measurement that never ran.
        result = proximity.infer({}, {}, nodes=['n1', 'n2'])
        self.assertIsNone(proximity_reporting.node_grid(result))

    def test_the_summary_still_says_why(self):
        result = proximity.infer({}, {}, nodes=['n1', 'n2'])
        rows = dict((row[0], row[1]) for row in proximity_reporting.summary_table(result)['rows'])
        self.assertIn('Not fully answered', rows)

    def test_a_measured_fabric_still_draws_its_grid(self):
        result = proximity.infer(
            {proximity.pair_key(('n1', 'a'), ('n2', 'a')): 2.1},
            {('n1', 'a'): ('leaf-0', 'aa'), ('n2', 'a'): ('leaf-0', 'aa')},
        )
        grid = proximity_reporting.node_grid(result)
        self.assertIsNotNone(grid)
        self.assertEqual(grid['cell_status'][0][0], 'blocked')

    def test_the_deck_publishes_no_grid_when_there_is_none(self):
        store = {}
        proximity_reporting.record_results(store, proximity.infer({}, {}, nodes=['n1', 'n2']))
        self.assertEqual(store['_meta'][proximity_reporting.CLUSTER_GRID_META_KEY], {})

    def test_node_names_reach_the_grid_and_the_group_table(self):
        result = proximity.infer(
            {proximity.pair_key(('n1', 'a'), ('n2', 'a')): 2.1},
            {('n1', 'a'): ('leaf-0', 'aa'), ('n2', 'a'): ('leaf-0', 'aa')},
        )
        names = {'n1': 'node-a'}
        self.assertIn('node-a', proximity_reporting.node_grid(result, names)['rows'])
        self.assertIn('node-a', proximity_reporting.group_table(result, names)['rows'][0][2])
