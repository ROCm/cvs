"""Unit tests for switch-hop inference from RDMA latency.

The fixtures here are synthetic by necessity: the only multi-leaf fabric the
suite targets was not available when this was written, so every number below
is constructed to exercise one step of the inference rather than copied from
hardware. Each test names the step it covers.
"""

import unittest

from cvs.lib.topology import proximity

LEAF_0 = ('leaf-0', 'aa:bb:cc:00')
LEAF_1 = ('leaf-1', 'aa:bb:cc:01')
POD2_LEAF_0 = ('leaf-2', 'aa:bb:cc:02')


def pairs_from(latencies):
    """Build the pair-keyed latency map from readable tuples."""
    return {proximity.pair_key(src, dst): value for src, dst, value in latencies}


class TestPairKey(unittest.TestCase):
    """Step 1: one measurement per unordered pair, not two per ordered pair."""

    def test_both_directions_name_the_same_measurement(self):
        forward = proximity.pair_key(('n1', 'nic0'), ('n2', 'nic1'))
        reverse = proximity.pair_key(('n2', 'nic1'), ('n1', 'nic0'))
        self.assertEqual(forward, reverse)


class TestAnchorLabelling(unittest.TestCase):
    """Step 2: LLDP decides which pairs are known to cross one switch."""

    def setUp(self):
        self.rails = {
            ('n1', 'nic0'): LEAF_0,
            ('n2', 'nic0'): LEAF_0,
            ('n1', 'nic1'): LEAF_1,
            ('n3', 'nic0'): POD2_LEAF_0,
            ('n4', 'nic0'): None,
        }

    def test_same_rail_in_one_pod_is_an_anchor(self):
        self.assertTrue(proximity.is_same_leaf(('n1', 'nic0'), ('n2', 'nic0'), self.rails))

    def test_same_rail_across_pods_is_not_an_anchor(self):
        # The case that makes pod splitting work: NIC 0 on both nodes, but a
        # different physical leaf, so the chassis IDs differ.
        self.assertFalse(proximity.is_same_leaf(('n1', 'nic0'), ('n3', 'nic0'), self.rails))

    def test_cross_rail_is_not_an_anchor(self):
        self.assertFalse(proximity.is_same_leaf(('n1', 'nic0'), ('n1', 'nic1'), self.rails))

    def test_a_nic_without_an_lldp_neighbour_is_not_an_anchor(self):
        self.assertFalse(proximity.is_same_leaf(('n4', 'nic0'), ('n4', 'nic0'), self.rails))


class TestTierSplitting(unittest.TestCase):
    """Step 4: gap clustering finds the bands and nothing else."""

    def test_the_worked_one_three_five_example(self):
        # The example documented in the module: three bands about 1 us apart,
        # intra-band spread well under the threshold.
        values = [2.02, 2.05, 2.10, 2.14, 2.18, 3.05, 3.09, 3.12, 3.20, 4.05, 4.11, 4.18]
        tiers = proximity.split_into_tiers(values, baseline=2.10)
        self.assertEqual(len(tiers), 3)
        self.assertEqual(tiers[0], [2.02, 2.05, 2.10, 2.14, 2.18])
        self.assertEqual(tiers[1], [3.05, 3.09, 3.12, 3.20])
        self.assertEqual(tiers[2], [4.05, 4.11, 4.18])

    def test_a_flat_fabric_yields_exactly_one_tier(self):
        # The guard must be silent on a healthy single-tier cluster, not only
        # loud on a separated one.
        tiers = proximity.split_into_tiers([2.02, 2.05, 2.10, 2.14, 2.18], baseline=2.10)
        self.assertEqual(len(tiers), 1)

    def test_the_threshold_scales_with_the_baseline(self):
        # Same structure at ten times the latency: a relative threshold still
        # finds three tiers, where an absolute one would find twelve.
        values = [v * 10 for v in (2.02, 2.05, 2.10, 2.14, 2.18, 3.05, 3.09, 3.12, 3.20, 4.05, 4.11, 4.18)]
        self.assertEqual(len(proximity.split_into_tiers(values, baseline=21.0)), 3)

    def test_an_implausibly_small_baseline_still_uses_the_floor(self):
        # Without the floor the threshold would be near zero and every gap
        # would split.
        tiers = proximity.split_into_tiers([0.01, 0.02, 0.03], baseline=0.001)
        self.assertEqual(len(tiers), 1)

    def test_no_latencies_yield_no_tiers(self):
        self.assertEqual(proximity.split_into_tiers([], baseline=2.0), [])


class TestSwitchCounts(unittest.TestCase):
    """Steps 6 and 7: tier index to switches, and the per-switch estimate."""

    def test_tier_index_maps_to_odd_switch_counts(self):
        self.assertEqual([proximity.switches_for_tier(i) for i in range(4)], [1, 3, 5, 7])

    def test_per_switch_is_half_the_mean_tier_step(self):
        tiers = [[2.10], [3.105], [4.11]]
        self.assertAlmostEqual(proximity.per_switch_estimate(tiers), 0.5025, places=4)

    def test_a_single_tier_has_no_step_to_measure(self):
        # Must be unknown, not zero: zero would read as "switches are free".
        self.assertIsNone(proximity.per_switch_estimate([[2.1, 2.2]]))
        self.assertIsNone(proximity.per_switch_estimate([]))


class TestNodeHops(unittest.TestCase):
    """Step 8: NIC pairs collapse to one number per node pair."""

    def test_the_best_path_sets_the_node_pair_hop_count(self):
        switches = {
            proximity.pair_key(('n1', 'nic0'), ('n2', 'nic0')): 1,
            proximity.pair_key(('n1', 'nic1'), ('n2', 'nic1')): 3,
            proximity.pair_key(('n1', 'nic0'), ('n2', 'nic1')): 3,
        }
        hops = proximity.node_hops(switches)[('n1', 'n2')]
        self.assertEqual(hops['switches'], 1)
        # The disagreement stays visible rather than hidden behind the min.
        self.assertEqual(hops['max_switches'], 3)
        self.assertEqual(hops['nic_pairs'], 3)

    def test_same_node_pairs_are_not_node_hops(self):
        switches = {proximity.pair_key(('n1', 'nic0'), ('n1', 'nic1')): 3}
        self.assertEqual(proximity.node_hops(switches), {})


class TestGrouping(unittest.TestCase):
    """Step 9: connected components at the lowest hop count."""

    def test_one_pod_rail_optimised_fabric_is_a_single_group(self):
        # Every node pair has a one-hop same-rail path, so one group holding
        # the whole cluster is the correct answer, not a degenerate one.
        hops = {
            ('n1', 'n2'): {'switches': 1},
            ('n1', 'n3'): {'switches': 1},
            ('n2', 'n3'): {'switches': 1},
        }
        self.assertEqual(proximity.group_nodes(hops), [['n1', 'n2', 'n3']])

    def test_two_pods_split_into_two_groups(self):
        hops = {
            ('n1', 'n2'): {'switches': 1},
            ('n3', 'n4'): {'switches': 1},
            ('n1', 'n3'): {'switches': 5},
            ('n1', 'n4'): {'switches': 5},
            ('n2', 'n3'): {'switches': 5},
            ('n2', 'n4'): {'switches': 5},
        }
        self.assertEqual(proximity.group_nodes(hops), [['n1', 'n2'], ['n3', 'n4']])

    def test_largest_group_leads_the_hostfile_order(self):
        hops = {
            ('n1', 'n2'): {'switches': 1},
            ('n2', 'n3'): {'switches': 1},
            ('n4', 'n5'): {'switches': 1},
            ('n1', 'n4'): {'switches': 3},
        }
        groups = proximity.group_nodes(hops)
        self.assertEqual(groups, [['n1', 'n2', 'n3'], ['n4', 'n5']])
        self.assertEqual(proximity.hostfile_order(groups), ['n1', 'n2', 'n3', 'n4', 'n5'])

    def test_a_node_that_reached_nobody_is_still_its_own_group(self):
        groups = proximity.group_nodes({('n1', 'n2'): {'switches': 1}}, nodes=['n1', 'n2', 'n9'])
        self.assertEqual(groups, [['n1', 'n2'], ['n9']])


class TestScheduling(unittest.TestCase):
    """Rounds: no NIC ever carries two measurements at once."""

    @staticmethod
    def _uniform(nodes, nics):
        found = []
        names = [f'nic{index}' for index in range(nics)]
        hosts = [f'n{index}' for index in range(nodes)]
        for left in range(nodes):
            for right in range(left + 1, nodes):
                for src in names:
                    for dst in names:
                        found.append({'src': (hosts[left], src), 'dst': (hosts[right], dst)})
        return found

    def _assert_valid(self, rounds):
        for index, group in enumerate(rounds):
            seen = set()
            for pair in group:
                for endpoint in proximity.pair_key(pair['src'], pair['dst']):
                    self.assertNotIn(endpoint, seen, f'{endpoint} appears twice in round {index}')
                    seen.add(endpoint)

    def test_every_round_is_a_matching(self):
        rounds = proximity.schedule_rounds(proximity.ordered_pairs(self._uniform(4, 3)))
        self._assert_valid(rounds)

    def test_a_uniform_cluster_reaches_the_minimum_round_count(self):
        for nodes, nics in ((4, 2), (4, 4), (6, 3), (8, 2)):
            with self.subTest(nodes=nodes, nics=nics):
                pairs = self._uniform(nodes, nics)
                rounds = proximity.schedule_rounds(proximity.ordered_pairs(pairs))
                self._assert_valid(rounds)
                self.assertEqual(sum(len(group) for group in rounds), len(pairs))
                # Each NIC takes part in (nodes - 1) x nics measurements and
                # can only be in one per round, so that is the floor.
                self.assertEqual(len(rounds), (nodes - 1) * nics)

    def test_an_asymmetric_cluster_still_schedules_validly(self):
        pairs = [
            {'src': ('n1', 'nic0'), 'dst': ('n2', 'nic0')},
            {'src': ('n1', 'nic0'), 'dst': ('n2', 'nic1')},
            {'src': ('n1', 'nic0'), 'dst': ('n3', 'nic0')},
            {'src': ('n2', 'nic1'), 'dst': ('n3', 'nic0')},
        ]
        rounds = proximity.schedule_rounds(proximity.ordered_pairs(pairs))
        self._assert_valid(rounds)
        self.assertEqual(sum(len(group) for group in rounds), len(pairs))

    def test_the_order_does_not_move_between_runs(self):
        pairs = self._uniform(4, 3)
        first = proximity.ordered_pairs(pairs)
        second = proximity.ordered_pairs(list(reversed(pairs)))
        self.assertEqual(first, second)

    def test_no_pairs_schedule_to_no_rounds(self):
        self.assertEqual(proximity.schedule_rounds([]), [])
        self.assertEqual(proximity.ordered_pairs([]), [])

    def test_node_rounds_never_repeat_a_node(self):
        for count in (2, 3, 4, 5, 8):
            with self.subTest(count=count):
                nodes = [f'n{index}' for index in range(count)]
                rounds = proximity.node_round_index(nodes)
                self.assertEqual(len(rounds), count * (count - 1) // 2)
                by_round = {}
                for (left, right), index in rounds.items():
                    by_round.setdefault(index, []).append((left, right))
                for index, meeting in by_round.items():
                    flat = [node for pair in meeting for node in pair]
                    self.assertEqual(len(flat), len(set(flat)), f'round {index} repeats a node')


def _three_tier_cluster():
    """Two pods of two nodes, two rails each: 1, 3 and 5 switch paths."""
    rails = {
        ('n1', 'nic0'): LEAF_0,
        ('n2', 'nic0'): LEAF_0,
        ('n1', 'nic1'): LEAF_1,
        ('n2', 'nic1'): LEAF_1,
        ('n3', 'nic0'): POD2_LEAF_0,
        ('n4', 'nic0'): POD2_LEAF_0,
    }
    latencies = pairs_from(
        [
            # same leaf, one switch
            (('n1', 'nic0'), ('n2', 'nic0'), 2.05),
            (('n1', 'nic1'), ('n2', 'nic1'), 2.10),
            (('n3', 'nic0'), ('n4', 'nic0'), 2.14),
            # cross rail inside a pod, three switches
            (('n1', 'nic0'), ('n2', 'nic1'), 3.09),
            (('n1', 'nic1'), ('n2', 'nic0'), 3.12),
            # across pods, five switches
            (('n1', 'nic0'), ('n3', 'nic0'), 4.05),
            (('n2', 'nic0'), ('n4', 'nic0'), 4.11),
        ]
    )
    return latencies, rails


class TestInfer(unittest.TestCase):
    """The whole inference, end to end on synthetic fabrics."""

    def test_three_tiers_produce_groups_and_a_per_switch_estimate(self):
        latencies, rails = _three_tier_cluster()
        result = proximity.infer(latencies, rails)
        self.assertEqual(result['reason'], '')
        self.assertEqual(len(result['tiers']), 3)
        self.assertAlmostEqual(result['baseline_us'], 2.10)
        self.assertEqual(result['switches_by_pair'][proximity.pair_key(('n1', 'nic0'), ('n2', 'nic0'))], 1)
        self.assertEqual(result['switches_by_pair'][proximity.pair_key(('n1', 'nic0'), ('n2', 'nic1'))], 3)
        self.assertEqual(result['switches_by_pair'][proximity.pair_key(('n1', 'nic0'), ('n3', 'nic0'))], 5)
        self.assertEqual(result['node_hops'][('n1', 'n2')]['switches'], 1)
        self.assertEqual(result['node_hops'][('n1', 'n3')]['switches'], 5)
        self.assertEqual(result['groups'], [['n1', 'n2'], ['n3', 'n4']])
        # Tier medians 2.10, 3.105 and 4.08: steps of 1.005 and 0.975, so
        # 0.99 per tier step and half that per switch.
        self.assertAlmostEqual(result['per_switch_us'], 0.495, places=3)

    def test_a_congested_anchor_does_not_move_the_baseline(self):
        # Step 3: the median is what makes one bad one-switch link harmless.
        latencies, rails = _three_tier_cluster()
        latencies[proximity.pair_key(('n3', 'nic0'), ('n4', 'nic0'))] = 2.14
        result = proximity.infer(latencies, rails)
        self.assertAlmostEqual(result['baseline_us'], 2.10)

    def test_an_anchor_above_tier_zero_is_an_anomaly_not_a_new_tier(self):
        # Step 5: LLDP says that pair crosses one switch, so a high latency
        # on it is a bad link, not evidence of another band.
        latencies, rails = _three_tier_cluster()
        latencies[proximity.pair_key(('n3', 'nic0'), ('n4', 'nic0'))] = 3.10
        result = proximity.infer(latencies, rails)
        self.assertIn(proximity.pair_key(('n3', 'nic0'), ('n4', 'nic0')), result['anchor_anomalies'])
        self.assertAlmostEqual(result['baseline_us'], 2.075)
        self.assertIn('shares a switch but is slower', ' '.join(proximity.describe_findings(result)))

    def test_every_anchor_anomalous_warns_instead_of_claiming_a_clean_baseline(self):
        # Step 5, the case where there is no healthy anchor left to re-anchor
        # on. The tiers are still worth reporting, but a switch count resting
        # on a baseline we distrust must not read as calibrated.
        # Only the nic0 pairs share a leaf, so they are the only anchors.
        # nic1 endpoints sit on distinct leaves, so their pairs anchor nothing.
        rails = {(node, 'nic0'): LEAF_0 for node in ('n1', 'n2', 'n3', 'n4')}
        rails[('n1', 'nic1')] = LEAF_1
        rails[('n2', 'nic1')] = POD2_LEAF_0
        latencies = pairs_from(
            [
                # The only same-leaf pairs, and both are slow.
                (('n1', 'nic0'), ('n2', 'nic0'), 4.10),
                (('n3', 'nic0'), ('n4', 'nic0'), 4.14),
                # Faster pairs that share no leaf, so they form tier 0.
                (('n1', 'nic1'), ('n2', 'nic1'), 2.05),
                (('n1', 'nic1'), ('n2', 'nic0'), 2.10),
            ]
        )
        result = proximity.infer(latencies, rails)
        self.assertEqual(len(result['anchor_anomalies']), 2, 'both anchors are above tier 0')
        self.assertIn('may not reflect a healthy one-switch path', result['reason'])
        # Still reported, but the reason says not to trust it blindly.
        self.assertTrue(result['switches_by_pair'])

    def test_no_anchor_reports_tiers_without_claiming_switch_counts(self):
        # Step 3: distinct from "nothing measured". Guessing a switch count
        # here would put a number behind an assumption the data lacks.
        latencies, _ = _three_tier_cluster()
        result = proximity.infer(latencies, {})
        self.assertIn('one-switch baseline could not be established', result['reason'])
        self.assertEqual(result['switches_by_pair'], {})
        self.assertIsNone(result['baseline_us'])
        self.assertTrue(result['tiers'])

    def test_nothing_measured_is_its_own_reason(self):
        result = proximity.infer({}, {}, nodes=['n1', 'n2'])
        self.assertIn('no NIC pair returned a latency', result['reason'])
        self.assertEqual(result['groups'], [['n1'], ['n2']])

    def test_too_many_tiers_withholds_switch_counts(self):
        # Step 5: a wrong hop count is worse than an absent one.
        rails = {('n1', 'nic0'): LEAF_0, ('n2', 'nic0'): LEAF_0}
        spread = [(('n1', 'nic0'), ('n2', 'nic0'), 2.0)]
        spread += [((f'n{i}', 'nic0'), (f'n{i + 1}', 'nic0'), 2.0 + i) for i in range(2, 9)]
        result = proximity.infer(pairs_from(spread), rails)
        self.assertIn('more than the', result['reason'])
        self.assertEqual(result['switches_by_pair'], {})

    def test_a_slow_pair_inside_a_tier_is_flagged(self):
        # Step 10. A cross-pod, cross-rail pair, which the pair generator
        # produces on any two-pod cluster. Baseline 2.10 makes the slow margin
        # 0.21 and the tier gap 0.525, so 4.45 sits above tier 2's median of
        # 4.11 by more than the first and inside the second -- the band the
        # flag exists for, and the only band it can fire in.
        latencies, rails = _three_tier_cluster()
        latencies[proximity.pair_key(('n1', 'nic1'), ('n3', 'nic0'))] = 4.45
        result = proximity.infer(latencies, rails)
        self.assertIn(proximity.pair_key(('n1', 'nic1'), ('n3', 'nic0')), result['slow_pairs'])
        self.assertEqual(len(result['tiers']), 3, 'the slow pair must stay inside its tier, not become one')
        self.assertEqual(result['switches_by_pair'][proximity.pair_key(('n1', 'nic1'), ('n3', 'nic0'))], 5)
        self.assertIn('congested or a longer path', ' '.join(proximity.describe_findings(result)))

    def test_the_slow_margin_stays_inside_the_tier_gap(self):
        # The two constants are each defensible alone and would be jointly
        # broken if the slow margin reached the tier gap: a pair that far
        # above its tier is split into a tier of its own before anything asks
        # whether it is slow, leaving the flag unreachable. Pinned as a
        # relationship, not as values, so either may still be retuned.
        self.assertLess(proximity.FLAG_ABOVE_PCT_OF_BASELINE, proximity.TIER_GAP_PCT_OF_BASELINE)

    def test_a_healthy_cluster_flags_nothing(self):
        latencies, rails = _three_tier_cluster()
        result = proximity.infer(latencies, rails)
        self.assertEqual(result['slow_pairs'], [])
        self.assertEqual(result['anchor_anomalies'], [])
        self.assertEqual(proximity.describe_findings(result), [])


class TestSingleSwitch(unittest.TestCase):
    """Step 0: one switch means one hop everywhere, measured by nobody."""

    def test_every_node_pair_is_one_hop_and_one_group(self):
        result = proximity.single_switch_result(['n2', 'n1', 'n3'])
        self.assertIn('LLDP found one switch', result['reason'])
        self.assertEqual(result['groups'], [['n1', 'n2', 'n3']])
        self.assertEqual(result['hostfile_order'], ['n1', 'n2', 'n3'])
        self.assertEqual(len(result['node_hops']), 3)
        for entry in result['node_hops'].values():
            self.assertEqual(entry['switches'], 1)
        self.assertEqual(result['latency_by_pair'], {})

    def test_a_lone_node_has_no_node_pair(self):
        result = proximity.single_switch_result(['n1'])
        self.assertEqual(result['node_hops'], {})
        self.assertEqual(result['groups'], [['n1']])


class TestTopologyJson(unittest.TestCase):
    def test_document_carries_tiers_groups_and_unmeasured_nodes(self):
        latencies, rails = _three_tier_cluster()
        result = proximity.infer(latencies, rails)
        doc = proximity.to_topology_json(
            result, meta={'coverage': 'full'}, node_failures={'n9': ['the measurement did not complete']}
        )
        self.assertEqual(doc['meta'], {'coverage': 'full'})
        self.assertEqual([tier['switches'] for tier in doc['tiers']], [1, 3, 5])
        self.assertEqual(doc['unvalidated'], [{'node': 'n9', 'reasons': ['the measurement did not complete']}])
        self.assertEqual(doc['groups'], [{'group': 0, 'nodes': ['n1', 'n2']}, {'group': 1, 'nodes': ['n3', 'n4']}])
        self.assertEqual(len(doc['pairs']), len(latencies))
        self.assertIn('includes cable delay', doc['per_switch_note'])
        same_leaf = [row for row in doc['pairs'] if row['same_leaf']]
        self.assertEqual(len(same_leaf), 3)

    def test_an_unmeasured_run_still_writes_a_readable_document(self):
        doc = proximity.to_topology_json(proximity.infer({}, {}, nodes=['n1']))
        self.assertIn('no NIC pair returned a latency', doc['reason'])
        self.assertEqual(doc['pairs'], [])
        self.assertIsNone(doc['per_switch_us'])


if __name__ == '__main__':
    unittest.main()
