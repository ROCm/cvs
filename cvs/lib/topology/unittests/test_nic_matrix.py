"""Unit tests for the cross-node NIC bandwidth matrix.

Node names, NIC names and bandwidth values are synthetic.
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..', '..'))

from cvs.lib.topology import nic_matrix


def _inventory(nodes, nics_per_node=2):
    # TransferBench's index is deliberately not the list position here:
    # a regression to enumerate() ordering must fail these tests.
    return {
        node: [
            {'nic': f'nic{index}', 'index': nics_per_node - 1 - index, 'gpu': index // 2}
            for index in range(nics_per_node)
        ]
        for node in nodes
    }


def _uniform_matrix(value=100.0):
    """Two nodes, two NICs each: every cross-node ordered pair measured."""
    pairs = nic_matrix.build_pairs(_inventory(['nodeA', 'nodeB']))
    matrix = {}
    for pair in pairs:
        source = (pair['src_node'], pair['src_nic'])
        matrix.setdefault(source, {})[(pair['dst_node'], pair['dst_nic'])] = value
    return matrix


class TestResolveCoverage(unittest.TestCase):
    def test_explicit_values_pass_through_without_a_reason(self):
        self.assertEqual(nic_matrix.resolve_coverage('full', 4), ('full', ''))
        self.assertEqual(nic_matrix.resolve_coverage('quick', 4), ('quick', ''))

    def test_auto_switches_at_the_node_cutoff(self):
        cutoff = nic_matrix.DEFAULT_AUTO_FULL_MAX_NODES
        self.assertEqual(nic_matrix.resolve_coverage('auto', cutoff)[0], 'full')
        self.assertEqual(nic_matrix.resolve_coverage('auto', cutoff + 1)[0], 'quick')

    def test_the_node_cutoff_says_why_it_downgraded(self):
        _effective, reason = nic_matrix.resolve_coverage('auto', nic_matrix.DEFAULT_AUTO_FULL_MAX_NODES + 1)
        self.assertIn(str(nic_matrix.DEFAULT_AUTO_FULL_MAX_NODES), reason)
        self.assertIn('reference nodes', reason)

    def test_an_explicit_full_is_never_downgraded_however_dense_the_cluster(self):
        # One Helios rack is 18 blades x 12 Vulcano NICs, which a full matrix
        # measures as 44,064 ordered pairs. An operator who asks for that must
        # get it: how long it may take is the timeout's business, and a quiet
        # downgrade would report less than was asked for without saying so.
        rack = nic_matrix.build_pairs(_inventory([f'blade{i:02d}' for i in range(18)], nics_per_node=12), 'full')
        self.assertEqual(len(rack), 44064)
        self.assertEqual(nic_matrix.resolve_coverage('full', 18), ('full', ''))

    def test_a_cluster_at_the_node_cutoff_runs_full_whatever_its_nic_count(self):
        cutoff = nic_matrix.DEFAULT_AUTO_FULL_MAX_NODES
        for nics in (1, 8, 12):
            self.assertEqual(nic_matrix.resolve_coverage('auto', cutoff)[0], 'full', f'{nics} NICs per node')

    def test_unknown_coverage_is_rejected(self):
        with self.assertRaises(ValueError):
            nic_matrix.resolve_coverage('sample', 4)


class TestResolveTrafficClass(unittest.TestCase):
    def test_auto_follows_the_cluster_nccl_traffic_class(self):
        self.assertEqual(nic_matrix.resolve_traffic_class('auto', {'NCCL_IB_TC': '128'}), 128)

    def test_auto_without_cluster_setting_is_zero(self):
        self.assertEqual(nic_matrix.resolve_traffic_class('auto', {}), 0)
        self.assertEqual(nic_matrix.resolve_traffic_class('auto', None), 0)
        self.assertEqual(nic_matrix.resolve_traffic_class('auto', {'NCCL_IB_TC': '  '}), 0)

    def test_explicit_integer_is_used(self):
        self.assertEqual(nic_matrix.resolve_traffic_class(96, {'NCCL_IB_TC': '128'}), 96)
        self.assertEqual(nic_matrix.resolve_traffic_class('96', None), 96)

    def test_out_of_range_and_wrong_types_are_rejected(self):
        for bad in [-1, 256, 'tc', True, None, [0], {}]:
            with self.assertRaises(ValueError):
                nic_matrix.resolve_traffic_class(bad, None)

    def test_unusable_cluster_value_is_rejected_not_silently_defaulted(self):
        with self.assertRaises(ValueError):
            nic_matrix.resolve_traffic_class('auto', {'NCCL_IB_TC': 'high'})


class TestSelectReferenceNodes(unittest.TestCase):
    def test_prefers_nodes_on_different_switches(self):
        switches = {'nodeA': 'sw1', 'nodeB': 'sw1', 'nodeC': 'sw2'}
        self.assertEqual(nic_matrix.select_reference_nodes(switches, switches), ['nodeA', 'nodeC'])

    def test_without_switch_data_the_choice_is_deterministic(self):
        self.assertEqual(nic_matrix.select_reference_nodes(['nodeC', 'nodeA', 'nodeB']), ['nodeA', 'nodeB'])

    def test_falls_back_when_every_node_shares_a_switch(self):
        switches = {'nodeA': 'sw1', 'nodeB': 'sw1'}
        self.assertEqual(nic_matrix.select_reference_nodes(switches, switches), ['nodeA', 'nodeB'])

    def test_accepts_the_switch_identity_rails_actually_returns(self):
        # rails.rail_key returns (sysname, chassis_id), not a string. A map
        # keyed that way must separate switches just as well, or quick
        # coverage would measure twice inside one rail on every real cluster.
        switches = {
            'nodeA': ('leaf-1', 'aa:bb:cc:00:00:01'),
            'nodeB': ('leaf-1', 'aa:bb:cc:00:00:01'),
            'nodeC': ('leaf-2', 'aa:bb:cc:00:00:02'),
        }
        self.assertEqual(nic_matrix.select_reference_nodes(switches, switches), ['nodeA', 'nodeC'])

    def test_a_node_whose_neighbour_is_unknown_is_still_eligible(self):
        # LLDP may be absent on a node, or its neighbour unreadable. Treating
        # that as "same switch as everything" would drop it from selection.
        switches = {'nodeA': ('leaf-1', 'id1'), 'nodeB': ('leaf-1', 'id1')}
        self.assertEqual(nic_matrix.select_reference_nodes(['nodeA', 'nodeB', 'nodeC'], switches), ['nodeA', 'nodeC'])


class TestBuildPairs(unittest.TestCase):
    def test_never_pairs_a_node_with_itself(self):
        pairs = nic_matrix.build_pairs(_inventory(['nodeA', 'nodeB', 'nodeC'], nics_per_node=4))
        self.assertTrue(pairs)
        for pair in pairs:
            self.assertNotEqual(pair['src_node'], pair['dst_node'])
            self.assertNotEqual(pair['src_rank'], pair['dst_rank'])

    def test_full_coverage_measures_every_ordered_cross_node_pair(self):
        pairs = nic_matrix.build_pairs(_inventory(['nodeA', 'nodeB'], nics_per_node=2))
        # 2 source NICs per node x 2 destination NICs x 2 directions.
        self.assertEqual(len(pairs), 8)
        self.assertEqual(len({(p['src_node'], p['src_nic'], p['dst_node'], p['dst_nic']) for p in pairs}), 8)

    def test_quick_coverage_sources_only_reference_nodes(self):
        inventory = _inventory(['nodeA', 'nodeB', 'nodeC'], nics_per_node=1)
        pairs = nic_matrix.build_pairs(inventory, coverage='quick')
        self.assertEqual({p['src_node'] for p in pairs}, {'nodeA', 'nodeB'})
        self.assertEqual({p['dst_node'] for p in pairs}, {'nodeA', 'nodeB', 'nodeC'})

    def test_rank_zero_is_the_first_node_in_sorted_order(self):
        pairs = nic_matrix.build_pairs(_inventory(['nodeB', 'nodeA'], nics_per_node=1))
        ranks = {p['src_node']: p['src_rank'] for p in pairs}
        self.assertEqual(ranks['nodeA'], 0)
        self.assertEqual(ranks['nodeB'], 1)

    def test_nodes_without_usable_nics_are_left_out(self):
        inventory = _inventory(['nodeA', 'nodeB'], nics_per_node=1)
        inventory['nodeC'] = []
        pairs = nic_matrix.build_pairs(inventory)
        self.assertNotIn('nodeC', {p['src_node'] for p in pairs} | {p['dst_node'] for p in pairs})

    def test_single_node_cluster_yields_nothing_to_measure(self):
        self.assertEqual(nic_matrix.build_pairs(_inventory(['nodeA'])), [])

    def test_nic_and_gpu_indices_come_from_the_entry_not_its_list_position(self):
        # TransferBench numbers NICs and GPUs positionally in its own table,
        # which matches neither device-name order nor amd-smi's GPU order.
        # Here every entry's index is the opposite of its list position, so
        # deriving either from enumerate() produces the wrong device.
        inventory = {
            'nodeA': [{'nic': 'first', 'index': 5, 'gpu': 7}, {'nic': 'second', 'index': 2, 'gpu': 3}],
            'nodeB': [{'nic': 'only', 'index': 4, 'gpu': 6}],
        }
        pairs = nic_matrix.build_pairs(inventory)
        by_nic = {p['src_nic']: (p['src_nic_index'], p['src_gpu']) for p in pairs}
        self.assertEqual(by_nic['first'], (5, 7))
        self.assertEqual(by_nic['second'], (2, 3))
        self.assertEqual(by_nic['only'], (4, 6))

    def test_an_entry_without_a_transferbench_index_is_refused(self):
        # Silently falling back to list position is the defect this guards.
        with self.assertRaises(ValueError):
            nic_matrix.build_pairs({'a': [{'nic': 'n0', 'gpu': 0}], 'b': [{'nic': 'n0', 'gpu': 0}]})

    def test_a_node_missing_from_the_rank_map_is_refused(self):
        inventory = _inventory(['nodeA', 'nodeB'], nics_per_node=1)
        with self.assertRaises(ValueError):
            nic_matrix.build_pairs(inventory, rank_by_node={'nodeA': 0})


class TestRenderTransferFile(unittest.TestCase):
    def test_line_format_matches_the_transferbench_grammar(self):
        inventory = {
            'nodeA': [{'nic': 'nic0', 'index': 0, 'gpu': 0}],
            'nodeB': [{'nic': 'nic0', 'index': 0, 'gpu': 0}],
        }
        rendered = nic_matrix.render_transfer_file(nic_matrix.build_pairs(inventory), queue_pairs=4)
        self.assertEqual(
            rendered.splitlines(),
            ['1 4 (R0G0->R0I0.0->R1G0)', '1 4 (R1G0->R1I0.0->R0G0)'],
        )

    def test_no_generated_line_is_a_same_node_transfer(self):
        pairs = nic_matrix.build_pairs(_inventory(['nodeA', 'nodeB', 'nodeC'], nics_per_node=4))
        for line in nic_matrix.render_transfer_file(pairs, queue_pairs=4).splitlines():
            source_rank = line.split('(R')[1].split('G')[0]
            dest_rank = line.rsplit('->R', 1)[1].split('G')[0]
            self.assertNotEqual(source_rank, dest_rank, line)

    def test_a_same_rank_pair_is_refused(self):
        bad = [
            {
                'src_node': 'nodeA',
                'src_rank': 0,
                'src_nic': 'nic0',
                'src_nic_index': 0,
                'src_gpu': 0,
                'dst_node': 'nodeA',
                'dst_rank': 0,
                'dst_nic': 'nic1',
                'dst_nic_index': 1,
                'dst_gpu': 0,
            }
        ]
        with self.assertRaises(ValueError):
            nic_matrix.render_transfer_file(bad, queue_pairs=4)

    def test_queue_pairs_must_be_a_positive_integer(self):
        pairs = nic_matrix.build_pairs(_inventory(['nodeA', 'nodeB'], nics_per_node=1))
        for bad in [0, -1, '4', 1.5, True, None]:
            with self.assertRaises(ValueError):
                nic_matrix.render_transfer_file(pairs, queue_pairs=bad)

    def test_no_pairs_renders_nothing(self):
        self.assertEqual(nic_matrix.render_transfer_file([], queue_pairs=4), '')


class TestParseResults(unittest.TestCase):
    def setUp(self):
        self.inventory = {
            'nodeA': [{'nic': 'nic0', 'index': 0, 'gpu': 0}],
            'nodeB': [{'nic': 'nic0', 'index': 0, 'gpu': 0}],
        }
        self.pairs = nic_matrix.build_pairs(self.inventory)

    def test_results_map_onto_the_pairs_that_produced_them(self):
        output = 'Executor: Rank 0 NIC 0 | 94.36 GB/s\nExecutor: Rank 1 NIC 0 | 93.69 GB/s\n'
        matrix = nic_matrix.parse_results(output, self.pairs)
        self.assertEqual(matrix[('nodeA', 'nic0')][('nodeB', 'nic0')], 94.36)
        self.assertEqual(matrix[('nodeB', 'nic0')][('nodeA', 'nic0')], 93.69)

    def test_surrounding_output_is_tolerated(self):
        output = 'banner\nwarmup done\nExecutor: Rank 0 NIC 0 | 94.36 GB/s\ntrailing\nExecutor: Rank 1 NIC 0 | 93.69 GB/s\nbye\n'
        self.assertEqual(len(nic_matrix.parse_results(output, self.pairs)), 2)

    def test_a_count_mismatch_names_the_first_pair_that_went_missing(self):
        # On a rack-sized matrix the counts alone do not say which pair dropped.
        pairs = nic_matrix.build_pairs(_inventory(['nodeA', 'nodeB'], nics_per_node=2))
        output = '\n'.join(f'Executor: Rank {p["src_rank"]} NIC {p["src_nic_index"]} | 94.0 GB/s' for p in pairs[:-1])
        with self.assertRaises(ValueError) as caught:
            nic_matrix.parse_results(output, pairs)
        message = str(caught.exception)
        self.assertIn(f'{len(pairs) - 1} results for {len(pairs)} transfers', message)
        self.assertIn('first mismatch at transfer', message)

    def test_a_short_read_is_an_error_not_a_partial_matrix(self):
        with self.assertRaises(ValueError):
            nic_matrix.parse_results('Executor: Rank 0 NIC 0 | 94.36 GB/s\n', self.pairs)

    def test_results_out_of_order_are_rejected(self):
        output = 'Executor: Rank 1 NIC 0 | 93.69 GB/s\nExecutor: Rank 0 NIC 0 | 94.36 GB/s\n'
        with self.assertRaises(ValueError):
            nic_matrix.parse_results(output, self.pairs)

    def test_empty_output_with_expected_pairs_is_an_error(self):
        with self.assertRaises(ValueError):
            nic_matrix.parse_results('', self.pairs)

    def test_matches_the_box_drawing_separator_real_transferbench_prints(self):
        # Real TransferBench (confirmed on hardware, v1.69.01) renders its result
        # table with U+2502, not an ASCII pipe; a parser built only against
        # hand-written ASCII fixtures never matches a single real result line.
        output = (
            '  Executor: Rank 0 NIC 00 │  47.531 GB/s │   5.648 ms │   268435456 bytes │  '
            '47.549 GB/s (sum) [tus1-p3-g40] \n'
            '  Executor: Rank 1 NIC 00 │  44.825 GB/s │   5.988 ms │   268435456 bytes │  '
            '44.839 GB/s (sum) [tus1-p3-g42] \n'
        )
        matrix = nic_matrix.parse_results(output, self.pairs)
        self.assertEqual(matrix[('nodeA', 'nic0')][('nodeB', 'nic0')], 47.531)
        self.assertEqual(matrix[('nodeB', 'nic0')][('nodeA', 'nic0')], 44.825)


class TestFlagOutliers(unittest.TestCase):
    def test_healthy_matrix_flags_nothing(self):
        flags = nic_matrix.flag_outliers(_uniform_matrix())
        self.assertEqual((flags['nodes'], flags['nics'], flags['pairs']), ([], [], []))
        self.assertEqual(flags['median'], 100.0)

    def test_single_weak_link_is_reported_as_one_pair(self):
        matrix = _uniform_matrix()
        matrix[('nodeA', 'nic0')][('nodeB', 'nic1')] = 50.0
        flags = nic_matrix.flag_outliers(matrix)

        self.assertEqual(flags['pairs'], [(('nodeA', 'nic0'), ('nodeB', 'nic1'))])
        self.assertEqual(flags['nics'], [])
        self.assertEqual(flags['nodes'], [])
        self.assertIn('NIC pair nodeA:nic0 -> nodeB:nic1', nic_matrix.describe_flags(flags)[0])

    def test_a_nic_low_on_every_pair_is_reported_once_as_a_nic(self):
        matrix = _uniform_matrix()
        for destination in matrix[('nodeA', 'nic0')]:
            matrix[('nodeA', 'nic0')][destination] = 50.0
        flags = nic_matrix.flag_outliers(matrix)

        self.assertEqual(flags['nics'], [('nodeA', 'nic0', 'outgoing')])
        self.assertEqual(flags['pairs'], [])
        message = nic_matrix.describe_flags(flags)[0]
        self.assertIn('NIC nic0 on nodeA', message)
        # Sending and receiving are separate faults; the message must say which.
        self.assertIn('outgoing', message)

    def test_a_destination_nic_low_on_every_pair_is_reported_as_that_nic(self):
        matrix = _uniform_matrix()
        for source in matrix:
            if ('nodeB', 'nic1') in matrix[source]:
                matrix[source][('nodeB', 'nic1')] = 50.0
        flags = nic_matrix.flag_outliers(matrix)

        self.assertEqual(flags['nics'], [('nodeB', 'nic1', 'incoming')])
        self.assertEqual(flags['pairs'], [])
        self.assertIn('incoming', nic_matrix.describe_flags(flags)[0])

    def test_a_node_pair_low_on_every_nic_is_reported_as_the_node_pair(self):
        matrix = _uniform_matrix()
        for source, row in matrix.items():
            if source[0] != 'nodeA':
                continue
            for destination in row:
                row[destination] = 50.0
        flags = nic_matrix.flag_outliers(matrix)

        self.assertEqual(flags['nodes'], [('nodeA', 'nodeB')])
        self.assertEqual(flags['pairs'], [])
        self.assertEqual(flags['nics'], [], 'the node pair already explains these NICs')
        self.assertIn('node pair nodeA -> nodeB', nic_matrix.describe_flags(flags)[0])

    def test_threshold_follows_the_configured_percentage(self):
        matrix = _uniform_matrix()
        matrix[('nodeA', 'nic0')][('nodeB', 'nic1')] = 95.0
        self.assertEqual(nic_matrix.flag_outliers(matrix, 90)['pairs'], [])
        self.assertEqual(nic_matrix.flag_outliers(matrix, 99)['pairs'], [(('nodeA', 'nic0'), ('nodeB', 'nic1'))])

    def test_empty_matrix_is_not_an_error(self):
        flags = nic_matrix.flag_outliers({})
        self.assertIsNone(flags['median'])
        self.assertEqual(flags['pairs'], [])


class TestToTopologyJson(unittest.TestCase):
    def test_carries_the_full_matrix_and_the_flags(self):
        matrix = _uniform_matrix()
        matrix[('nodeA', 'nic0')][('nodeB', 'nic1')] = 50.0
        flags = nic_matrix.flag_outliers(matrix)
        document = nic_matrix.to_topology_json(matrix, flags, meta={'traffic_class': 0})

        self.assertEqual(len(document['matrix']), 8)
        self.assertEqual(document['meta']['traffic_class'], 0)
        self.assertEqual(document['median_gbps'], 100.0)
        self.assertEqual(
            document['flagged']['pairs'],
            [{'src_node': 'nodeA', 'src_nic': 'nic0', 'dst_node': 'nodeB', 'dst_nic': 'nic1'}],
        )


class TestNicDirectionIsNotCollapsed(unittest.TestCase):
    """Sending and receiving are separate faults. Flagging a NIC for one
    direction must not absorb a genuine fault in the other."""

    @staticmethod
    def _healthy():
        matrix = {}
        for src_node in ('A', 'B', 'C'):
            for src in ('x', 'y'):
                for dst_node in ('A', 'B', 'C'):
                    if dst_node == src_node:
                        continue
                    for dst in ('x', 'y'):
                        matrix.setdefault((src_node, src), {})[(dst_node, dst)] = 100.0
        return matrix

    def test_an_outgoing_fault_does_not_hide_a_low_incoming_pair(self):
        matrix = self._healthy()
        for dst_node in ('B', 'C'):
            for dst in ('x', 'y'):
                matrix[('A', 'x')][(dst_node, dst)] = 10.0
        matrix[('B', 'y')][('A', 'x')] = 10.0

        flags = nic_matrix.flag_outliers(matrix)
        self.assertEqual(flags['nics'], [('A', 'x', 'outgoing')])
        self.assertIn((('B', 'y'), ('A', 'x')), flags['pairs'], 'the incoming fault must still be reported')

    def test_a_nic_bad_both_ways_is_reported_once(self):
        matrix = self._healthy()
        for dst_node in ('B', 'C'):
            for dst in ('x', 'y'):
                matrix[('A', 'x')][(dst_node, dst)] = 10.0
        for src_node in ('B', 'C'):
            for src in ('x', 'y'):
                matrix[(src_node, src)][('A', 'x')] = 10.0

        flags = nic_matrix.flag_outliers(matrix)
        self.assertEqual(flags['nics'], [('A', 'x', 'both')])
        self.assertEqual(flags['pairs'], [])

    def test_topology_json_records_the_direction(self):
        matrix = self._healthy()
        for dst_node in ('B', 'C'):
            for dst in ('x', 'y'):
                matrix[('A', 'x')][(dst_node, dst)] = 10.0
        doc = nic_matrix.to_topology_json(matrix, nic_matrix.flag_outliers(matrix))
        self.assertEqual(doc['flagged']['nics'], [{'node': 'A', 'nic': 'x', 'direction': 'outgoing'}])


class TestAggregateShapesNeedMoreThanOneCell(unittest.TestCase):
    """A broader shape is a claim about a pattern. Backed by one measurement
    it is indistinguishable from a single bad link, and names the wrong part."""

    @staticmethod
    def _matrix(nics_per_node):
        inv = {node: [{'nic': f'n{i}', 'index': i, 'gpu': i} for i in range(nics_per_node)] for node in ('A', 'B')}
        matrix = {}
        for pair in nic_matrix.build_pairs(inv):
            src = (pair['src_node'], pair['src_nic'])
            matrix.setdefault(src, {})[(pair['dst_node'], pair['dst_nic'])] = 100.0
        return matrix

    def test_one_bad_link_on_a_single_nic_cluster_is_a_pair_not_an_uplink(self):
        matrix = self._matrix(1)
        matrix[('A', 'n0')][('B', 'n0')] = 10.0
        flags = nic_matrix.flag_outliers(matrix)

        self.assertEqual(flags['nodes'], [], 'one cell is not evidence of an uplink problem')
        self.assertEqual(flags['nics'], [], 'one cell is not evidence of a bad NIC')
        self.assertEqual(flags['pairs'], [(('A', 'n0'), ('B', 'n0'))])
        self.assertIn('NIC pair', nic_matrix.describe_flags(flags)[0])

    def test_a_real_node_pair_fault_still_escalates(self):
        matrix = self._matrix(2)
        for source in matrix:
            if source[0] == 'A':
                for dest in list(matrix[source]):
                    if dest[0] == 'B':
                        matrix[source][dest] = 10.0
        flags = nic_matrix.flag_outliers(matrix)

        self.assertEqual(flags['nodes'], [('A', 'B')])
        self.assertIn('uplink or placement', nic_matrix.describe_flags(flags)[0])


class TestTopologyJsonNamesWhatWentUntested(unittest.TestCase):
    """The file is written even when nothing was measured, so a reader has to
    be able to tell a healthy cluster from one that was never tested."""

    def test_a_run_that_measured_nothing_still_names_the_failed_nodes(self):
        doc = nic_matrix.to_topology_json(
            {}, {}, meta={'coverage': 'full'}, node_failures={'C': ['was not validated: host unreachable']}
        )
        self.assertEqual(doc['matrix'], [])
        self.assertEqual(doc['unvalidated'], [{'node': 'C', 'reasons': ['was not validated: host unreachable']}])

    def test_filtered_nodes_are_listed_apart_from_failures(self):
        doc = nic_matrix.to_topology_json({}, {}, out_of_scope={'D', 'E'})
        self.assertEqual(doc['out_of_scope'], ['D', 'E'])
        self.assertEqual(doc['unvalidated'], [])

    def test_a_healthy_run_lists_neither(self):
        matrix = {('A', 'n0'): {('B', 'n0'): 100.0}}
        doc = nic_matrix.to_topology_json(matrix, nic_matrix.flag_outliers(matrix))
        self.assertEqual((doc['unvalidated'], doc['out_of_scope']), ([], []))


if __name__ == '__main__':
    unittest.main()
