"""Unit tests for the single node display-name resolution."""

import unittest

from cvs.lib.topology import naming


class TestProbe(unittest.TestCase):
    def test_the_probe_asks_for_both_answers_at_once(self):
        # One round trip, because every node is already being asked whether it
        # is reachable and the name costs nothing extra.
        cmd = naming.build_probe_cmd()
        self.assertIn(naming.REACHABLE_TAG, cmd)
        self.assertIn('hostname', cmd)

    def test_a_reachable_node_reports_its_name(self):
        self.assertEqual(naming.parse_probe_output('SSH_OK Cairo'), (True, 'Cairo'))

    def test_a_reachable_node_with_no_name_is_still_reachable(self):
        # ``hostname -s`` can come back empty; that costs the label, not the
        # reachability verdict the rest of the suite gates on.
        self.assertEqual(naming.parse_probe_output('SSH_OK'), (True, ''))

    def test_output_from_an_unreachable_node_is_not_a_false_pass(self):
        self.assertEqual(naming.parse_probe_output('ABORT: Host Unreachable Error'), (False, ''))
        self.assertEqual(naming.parse_probe_output(''), (False, ''))
        self.assertEqual(naming.parse_probe_output(None), (False, ''))

    def test_the_tag_is_matched_as_a_word_not_anywhere_in_the_line(self):
        # A banner mentioning the tag must not be read as a node name.
        self.assertEqual(naming.parse_probe_output('note: SSH_OK means reachable'), (False, ''))

    def test_a_banner_before_the_answer_does_not_hide_it(self):
        self.assertEqual(naming.parse_probe_output('Welcome\nSSH_OK Miami'), (True, 'Miami'))


class TestResolve(unittest.TestCase):
    def test_names_map_to_their_nodes(self):
        self.assertEqual(
            naming.resolve({'192.168.1.218': 'Cairo', '192.168.1.215': 'Miami'}),
            {'192.168.1.218': 'Cairo', '192.168.1.215': 'Miami'},
        )

    def test_a_name_two_nodes_share_is_refused(self):
        # Two rows labelled "node" tell a reader less than two addresses do.
        self.assertEqual(naming.resolve({'10.0.0.1': 'node', '10.0.0.2': 'node'}), {})

    def test_a_blank_name_is_left_out(self):
        self.assertEqual(naming.resolve({'10.0.0.1': '', '10.0.0.2': '  '}), {})

    def test_one_unnamed_node_does_not_cost_the_others_their_names(self):
        self.assertEqual(naming.resolve({'10.0.0.1': 'Cairo', '10.0.0.2': ''}), {'10.0.0.1': 'Cairo'})

    def test_nothing_collected_resolves_to_nothing(self):
        self.assertEqual(naming.resolve(None), {})
        self.assertEqual(naming.resolve({}), {})


class TestLabels(unittest.TestCase):
    def test_a_known_node_shows_its_name(self):
        self.assertEqual(naming.node_label({'10.0.0.1': 'Cairo'}, '10.0.0.1'), 'Cairo')

    def test_an_unknown_node_shows_its_key(self):
        self.assertEqual(naming.node_label({'10.0.0.1': 'Cairo'}, '10.0.0.2'), '10.0.0.2')

    def test_no_map_at_all_shows_the_key(self):
        self.assertEqual(naming.node_label(None, '10.0.0.1'), '10.0.0.1')

    def test_a_nic_label_uses_the_node_name(self):
        self.assertEqual(naming.nic_label({'10.0.0.1': 'Cairo'}, '10.0.0.1', 'ionic_0'), 'Cairo:ionic_0')

    def test_a_nic_label_falls_back_to_the_address(self):
        self.assertEqual(naming.nic_label({}, '10.0.0.1', 'ionic_0'), '10.0.0.1:ionic_0')


if __name__ == '__main__':
    unittest.main()
