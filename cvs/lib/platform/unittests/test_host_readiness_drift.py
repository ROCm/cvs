'''Unit tests for the node-to-node drift comparison.'''

import unittest

from cvs.lib.platform.host_readiness_drift import format_value, group_drift


def _nodes(count, **fields):
    return {f'n{index:02d}': dict(fields) for index in range(1, count + 1)}


class TestGroupDrift(unittest.TestCase):
    def test_majority_value_is_the_reference(self):
        signatures = _nodes(16, **{'DIMM count': 24})
        signatures['n07'] = {'DIMM count': 22}
        messages, note = group_drift(signatures, 'in the cluster')
        self.assertEqual(note, '')
        self.assertEqual(list(messages), ['n07'])
        self.assertEqual(messages['n07'], ['DIMM count 22 differs from 15/16 nodes in the cluster (24)'])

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
        messages, note = group_drift({'solo': {'x': 1}}, 'in the cluster')
        self.assertEqual(messages, {})
        self.assertEqual(note, 'Drift not checked: solo is the only node in the cluster')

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

    def test_one_node_can_differ_on_several_fields(self):
        signatures = _nodes(3, **{'CPU sockets': 2, 'CPU cores': 128})
        signatures['n03'] = {'CPU sockets': 1, 'CPU cores': 64}
        messages, _ = group_drift(signatures, 'in the cluster')
        self.assertEqual(len(messages['n03']), 2)

    def test_scope_names_the_group_in_the_message(self):
        signatures = _nodes(3, x=1)
        signatures['n03'] = {'x': 2}
        messages, _ = group_drift(signatures, 'in profile gpu-a')
        self.assertEqual(messages['n03'], ['x 2 differs from 2/3 nodes in profile gpu-a (1)'])


class TestTolerance(unittest.TestCase):
    def _drift(self, values, tolerance):
        signatures = {f'n{index}': {'MemTotal': value} for index, value in enumerate(values, start=1)}
        return group_drift(signatures, 'in the cluster', {'MemTotal': tolerance})[0]

    def test_numbers_within_the_tolerance_are_equal(self):
        self.assertEqual(self._drift([1000, 1009, 991, 1000], 0.01), {})

    def test_a_number_beyond_the_tolerance_drifts(self):
        messages = self._drift([1000, 1000, 1000, 1020], 0.01)
        self.assertEqual(messages, {'n4': ['MemTotal 1020 differs from 3/4 nodes in the cluster (1000)']})

    def test_a_tolerance_applies_only_to_its_field(self):
        signatures = {'a': {'x': 100, 'y': 100}, 'b': {'x': 100, 'y': 100}, 'c': {'x': 101, 'y': 101}}
        messages, _ = group_drift(signatures, 'in the cluster', {'x': 0.05})
        self.assertEqual(messages, {'c': ['y 101 differs from 2/3 nodes in the cluster (100)']})

    def test_zero_booleans_and_text_are_compared_exactly(self):
        self.assertEqual(len(self._drift([0, 0, 0, 1], 0.5)), 1)
        self.assertEqual(len(self._drift([True, True, True, False], 0.5)), 1)
        self.assertEqual(len(self._drift(['a', 'a', 'a', 'b'], 0.5)), 1)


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
