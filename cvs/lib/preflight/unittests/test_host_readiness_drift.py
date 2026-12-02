'''Unit tests for the node-to-node drift comparison.'''

import unittest

from cvs.lib.preflight.host_readiness_drift import format_value, group_drift


def _nodes(count, **fields):
    return {f'n{index:02d}': dict(fields) for index in range(1, count + 1)}


class TestGroupDrift(unittest.TestCase):
    def test_majority_value_is_the_reference(self):
        signatures = _nodes(16, **{'DIMM count': 24})
        signatures['n07'] = {'DIMM count': 22}
        messages, note = group_drift(signatures, 'in profile gpu-a')
        self.assertEqual(note, '')
        self.assertEqual(list(messages), ['n07'])
        self.assertEqual(messages['n07'], ['DIMM count 22 differs from 15/16 nodes in profile gpu-a (24)'])

    def test_no_majority_lists_the_values_on_every_node(self):
        signatures = {'a': {'CPU cores': 128}, 'b': {'CPU cores': 96}}
        messages, _ = group_drift(signatures, 'in the cluster')
        expected = 'CPU cores differs across the nodes in the cluster: 128 on 1 node(s), 96 on 1 node(s)'
        self.assertEqual(messages, {'a': [expected], 'b': [expected]})

    def test_exactly_half_is_not_a_majority(self):
        signatures = {'a': {'x': 1}, 'b': {'x': 1}, 'c': {'x': 2}, 'd': {'x': 2}}
        messages, _ = group_drift(signatures, 'in the cluster')
        self.assertEqual(sorted(messages), ['a', 'b', 'c', 'd'])

    def test_single_node_group_is_skipped_with_a_note(self):
        messages, note = group_drift({'solo': {'x': 1}}, 'in profile storage')
        self.assertEqual(messages, {})
        self.assertEqual(note, 'Drift not checked: solo is the only node in profile storage')

    def test_a_field_set_on_some_nodes_and_absent_on_others_counts(self):
        signatures = {'a': {}, 'b': {}, 'c': {'Environment variable HIP_VISIBLE_DEVICES': '0'}}
        messages, _ = group_drift(signatures, 'in the cluster')
        self.assertEqual(list(messages), ['c'])
        self.assertEqual(
            messages['c'],
            ['Environment variable HIP_VISIBLE_DEVICES 0 differs from 2/3 nodes in the cluster (absent)'],
        )

    def test_equal_signatures_report_nothing(self):
        messages, note = group_drift(_nodes(4, **{'x': [1, 2]}), 'in the cluster')
        self.assertEqual((messages, note), ({}, ''))

    def test_tolerance_treats_a_small_relative_difference_as_equal(self):
        signatures = {'a': {'MemTotal': 1000.0}, 'b': {'MemTotal': 995.0}, 'c': {'MemTotal': 1003.0}}
        messages, _ = group_drift(signatures, 'in the cluster', {'MemTotal': 0.01})
        self.assertEqual(messages, {})

    def test_tolerance_still_flags_a_large_difference(self):
        signatures = {'a': {'MemTotal': 1000.0}, 'b': {'MemTotal': 1000.0}, 'c': {'MemTotal': 900.0}}
        messages, _ = group_drift(signatures, 'in the cluster', {'MemTotal': 0.01})
        self.assertEqual(list(messages), ['c'])

    def test_one_node_can_differ_on_several_fields(self):
        signatures = _nodes(3, **{'CPU sockets': 2, 'CPU cores': 128})
        signatures['n03'] = {'CPU sockets': 1, 'CPU cores': 64}
        messages, _ = group_drift(signatures, 'in the cluster')
        self.assertEqual(len(messages['n03']), 2)


class TestFormatValue(unittest.TestCase):
    def test_none_is_absent(self):
        self.assertEqual(format_value(None), 'absent')

    def test_lists_are_comma_joined_and_empty_is_none(self):
        self.assertEqual(format_value([64, 96]), '64,96')
        self.assertEqual(format_value([]), 'none')

    def test_sets_are_sorted(self):
        self.assertEqual(format_value({'b', 'a'}), 'a,b')


if __name__ == '__main__':
    unittest.main()
