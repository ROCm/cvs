"""Unit tests for the IB port a TransferBench run addresses.

The NIC layout used here mirrors a real 8-NIC accelerator node. Node names are
synthetic.
"""

import os
import sys
import unittest
from unittest.mock import MagicMock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..', '..'))

from cvs.lib.topology import nic_ports

# nic name -> bdf, in the layout the hardware reports.
NIC_LAYOUT = [
    ('ionic_0', '0000:04:00.0'),
    ('ionic_1', '0001:44:00.0'),
    ('ionic_2', '0001:48:00.0'),
    ('ionic_3', '0002:44:00.0'),
    ('ionic_4', '0003:44:00.0'),
    ('ionic_5', '0003:48:00.0'),
    ('ionic_6', '0004:44:00.0'),
    ('ionic_7', '0004:48:00.0'),
]


def _port_line(name, bdf, port, active):
    state, rate = ('4: ACTIVE', '400 Gb/sec (4X NDR)') if active else ('1: DOWN', '2.5 Gb/sec (1X SDR)')
    return f'{nic_ports.PROBE_MARKER}|{name}|{bdf}|{port}|{state}|{rate}'


def _probe_output(active_nics=None, banner=True):
    active_names = {name for name, _ in NIC_LAYOUT} if active_nics is None else set(active_nics)
    lines = []
    if banner:
        # A login shell prints a banner before the command's own output.
        lines += ['', '  ###  WELCOME BANNER  ###', 'Last login: never']
    for name, bdf in NIC_LAYOUT:
        lines.append(_port_line(name, bdf, '1', name in active_names))
    return '\n'.join(lines)


def _done(output):
    return {'output': output, 'exit_code': 0}


def _failed(output, exit_code=1):
    return {'output': output, 'exit_code': exit_code}


class TestParseNicProbe(unittest.TestCase):
    def test_banner_and_other_output_is_ignored(self):
        nics = nic_ports.parse_nic_probe(_probe_output())
        self.assertEqual([nic['nic'] for nic in nics], [name for name, _ in NIC_LAYOUT])

    def test_link_state_is_interpreted(self):
        nics = nic_ports.parse_nic_probe(_probe_output(active_nics={'ionic_0'}))
        by_name = {nic['nic']: nic for nic in nics}
        self.assertTrue(by_name['ionic_0']['active'])
        self.assertFalse(by_name['ionic_1']['active'])

    def test_malformed_and_empty_lines_are_skipped(self):
        text = '\n'.join(
            [
                f'{nic_ports.PROBE_MARKER}|ionic_0',
                f'{nic_ports.PROBE_MARKER}||0000:04:00.0|1|4: ACTIVE|400',
                _port_line('ionic_1', '0001:44:00.0', '1', True),
                'unrelated|line|with|pipes|here|now',
            ]
        )
        nics = nic_ports.parse_nic_probe(text)
        self.assertEqual([nic['nic'] for nic in nics], ['ionic_1'])

    def test_non_string_output_yields_nothing(self):
        self.assertEqual(nic_ports.parse_nic_probe(None), [])


class TestMultiPortDevices(unittest.TestCase):
    """A dual-port adapter may carry the backend link on its second port."""

    def test_device_is_active_on_its_second_port(self):
        text = '\n'.join(
            [
                _port_line('mlx5_0', '0001:44:00.0', '1', False),
                _port_line('mlx5_0', '0001:44:00.0', '2', True),
            ]
        )
        nics = nic_ports.parse_nic_probe(text)

        self.assertEqual(len(nics), 1, 'one record per device, not per port')
        self.assertTrue(nics[0]['active'], 'port 2 is up, so the device is usable')
        self.assertEqual(nics[0]['port'], '2', 'the record must name the port that is up')
        self.assertEqual(nics[0]['ports'], ['1', '2'])

    def test_device_with_every_port_down_is_excluded(self):
        text = '\n'.join(
            [
                _port_line('mlx5_0', '0001:44:00.0', '1', False),
                _port_line('mlx5_0', '0001:44:00.0', '2', False),
            ]
        )
        nics = nic_ports.parse_nic_probe(text)
        self.assertFalse(nics[0]['active'])
        self.assertEqual(nics[0]['port'], '1', 'falls back to the lowest port for reporting')

    def test_ports_are_ordered_numerically_not_lexically(self):
        text = '\n'.join(
            [
                _port_line('mlx5_0', '0001:44:00.0', '10', False),
                _port_line('mlx5_0', '0001:44:00.0', '2', False),
            ]
        )
        self.assertEqual(nic_ports.parse_nic_probe(text)[0]['ports'], ['2', '10'])

    def test_probe_enumerates_every_port(self):
        self.assertIn('"$d"/ports/*', nic_ports.PROBE_CMD)
        self.assertNotIn('ports/1/state', nic_ports.PROBE_CMD)


class TestCollectNicPorts(unittest.TestCase):
    def _orch(self, exec_result):
        """orch.exec is what collect_nic_ports must call; orch.all is the
        legacy phdl path, kept distinct so a test can assert it is never touched."""
        orch = MagicMock()
        orch.exec.return_value = exec_result
        orch.all = MagicMock()
        return orch

    def test_collects_per_node_and_reports_a_node_with_no_devices(self):
        orch = self._orch({'nodeA': _done(_probe_output()), 'nodeB': _done('no infiniband here')})
        nics_by_node, failures = nic_ports.collect_nic_ports(orch)

        self.assertEqual(len(nics_by_node['nodeA']), len(NIC_LAYOUT))
        self.assertNotIn('nodeB', nics_by_node)
        self.assertEqual(failures['nodeB'], 'the NIC probe found no RDMA devices')

    def test_uses_detailed_results_so_the_exit_code_is_available(self):
        orch = self._orch({'nodeA': _done(_probe_output())})
        nic_ports.collect_nic_ports(orch)
        self.assertTrue(orch.exec.call_args.kwargs.get('detailed'))

    def test_runs_through_the_orchestrators_public_exec_not_the_legacy_handle(self):
        # orch.all.exec bypasses the container under the container orchestrator
        # (it is the bare-host phdl, inherited unmodified by ContainerOrchestrator).
        orch = self._orch({'nodeA': _done(_probe_output())})
        nic_ports.collect_nic_ports(orch)
        orch.exec.assert_called_once()
        orch.all.exec.assert_not_called()

    def test_unreachable_node_is_distinguished_from_a_node_with_no_nics(self):
        # The two causes call for different follow-up and must not read alike.
        orch = self._orch({'nodeA': _failed('\nABORT: Host Unreachable Error', exit_code=-1)})
        _, failures = nic_ports.collect_nic_ports(orch)
        self.assertEqual(failures['nodeA'], 'the NIC probe could not run: host unreachable')

    def test_partial_output_from_a_dropped_connection_is_not_accepted_as_the_full_inventory(self):
        # The node really has 8 NICs; only 2 lines were ever printed before the
        # connection died, and no exit code was recovered for the attempt.
        partial = '\n'.join(_port_line(name, bdf, '1', True) for name, bdf in NIC_LAYOUT[:2])
        orch = self._orch({'nodeA': _failed(partial, exit_code=-1)})
        nics_by_node, failures = nic_ports.collect_nic_ports(orch)

        self.assertNotIn('nodeA', nics_by_node, 'a truncated probe must not be reported as a complete inventory')
        self.assertIn('nodeA', failures)

    def test_nonzero_exit_with_full_looking_output_is_still_rejected(self):
        # A completed-looking probe that nonetheless exited non-zero (for
        # example killed partway by a timeout after flushing its buffer) must
        # not be trusted either; only exit_code == 0 is accepted.
        orch = self._orch({'nodeA': _failed(_probe_output(), exit_code=137)})
        nics_by_node, failures = nic_ports.collect_nic_ports(orch)
        self.assertNotIn('nodeA', nics_by_node)
        self.assertIn('nodeA', failures)

    def test_probe_lines_are_marked_so_banners_cannot_be_mistaken_for_devices(self):
        orch = self._orch({'nodeA': _probe_output()})
        nic_ports.collect_nic_ports(orch)
        cmd = orch.exec.call_args[0][0]
        self.assertIn(nic_ports.PROBE_MARKER, cmd)


class TestSelectCommonPort(unittest.TestCase):
    """TransferBench takes one global IB_PORT_NUMBER for the whole run."""

    @staticmethod
    def _nic(name, *ports):
        """A record shaped like the one parse_nic_probe really produces."""
        active = {port: {'state': '4: ACTIVE', 'rate': '400 Gb/sec', 'active': True} for port in ports}
        first = ports[0]
        return {
            'nic': name,
            'bdf': '0001:44:00.0',
            'port': first,
            'state': '4: ACTIVE',
            'rate': '400 Gb/sec',
            'active': True,
            'ports': list(ports),
            'port_state': active,
        }

    def test_a_cluster_all_up_on_port_two_is_addressed_on_port_two(self):
        nics = {'n1': [self._nic('a', '2'), self._nic('b', '2')]}
        port, kept, dropped = nic_ports.select_common_port(nics)
        self.assertEqual(port, 2)
        self.assertEqual([n['nic'] for n in kept['n1']], ['a', 'b'])
        self.assertEqual(dropped, {})

    def test_a_nic_on_another_port_is_excluded_with_a_reason(self):
        nics = {'n1': [self._nic('a', '1'), self._nic('b', '1'), self._nic('c', '2')]}
        port, kept, dropped = nic_ports.select_common_port(nics)
        self.assertEqual(port, 1)
        self.assertEqual([n['nic'] for n in kept['n1']], ['a', 'b'])
        self.assertEqual(dropped['n1'][0]['nic'], 'c')
        self.assertEqual(dropped['n1'][0]['reason'], nic_ports.EXCLUDED_OTHER_PORT)

    def test_a_tie_is_broken_by_the_lower_port_so_the_choice_is_stable(self):
        nics = {'n1': [self._nic('a', '2')], 'n2': [self._nic('b', '1')]}
        self.assertEqual(nic_ports.select_common_port(nics)[0], 1)

    def test_an_empty_inventory_falls_back_to_the_transferbench_default(self):
        self.assertEqual(nic_ports.select_common_port({})[0], nic_ports.DEFAULT_IB_PORT)


class TestCommonPortUsesEveryActivePort(unittest.TestCase):
    """The port a run addresses must be chosen over all ports each NIC has up."""

    @staticmethod
    def _probe(*rows):
        return '\n'.join(f'CVSNIC|{n}|{b}|{p}|{s}|400 Gb/sec' for n, b, p, s in rows)

    def test_a_port_up_everywhere_is_preferred_over_a_lower_one(self):
        # nodeA is up on 1 and 2; nodeB only on 2. Port 2 is common, so both
        # nodes stay measurable. Choosing 1 would drop nodeB and skip the run.
        a = nic_ports.parse_nic_probe(
            self._probe(('mlx5_0', '0001:44:00.0', '1', '4: ACTIVE'), ('mlx5_0', '0001:44:00.0', '2', '4: ACTIVE'))
        )
        b = nic_ports.parse_nic_probe(self._probe(('mlx5_0', '0002:44:00.0', '2', '4: ACTIVE')))
        port, kept, dropped = nic_ports.select_common_port({'nodeA': a, 'nodeB': b})

        self.assertEqual(port, 2)
        self.assertEqual(sorted(kept), ['nodeA', 'nodeB'])
        self.assertEqual(dropped, {})

    def test_a_retained_nic_reports_the_chosen_ports_own_state(self):
        nics = nic_ports.parse_nic_probe(
            self._probe(('mlx5_0', '0001:44:00.0', '1', '1: DOWN'), ('mlx5_0', '0001:44:00.0', '2', '4: ACTIVE'))
        )
        _, kept, _ = nic_ports.select_common_port({'n': nics})
        self.assertEqual(kept['n'][0]['port'], 2, 'the record must carry the same port the caller is handed')
        self.assertIn('ACTIVE', kept['n'][0]['state'])

    def test_a_down_port_is_never_chosen(self):
        nics = nic_ports.parse_nic_probe(
            self._probe(('a', '0001:44:00.0', '1', '1: DOWN'), ('a', '0001:44:00.0', '2', '4: ACTIVE'))
        )
        self.assertEqual(nic_ports.select_common_port({'n': nics})[0], 2)

    def test_a_nic_with_no_port_in_common_is_excluded_with_a_reason(self):
        a = nic_ports.parse_nic_probe(self._probe(('m', '0001:44:00.0', '1', '4: ACTIVE')))
        b = nic_ports.parse_nic_probe(self._probe(('m', '0002:44:00.0', '2', '4: ACTIVE')))
        _, kept, dropped = nic_ports.select_common_port({'nA': a, 'nB': b})
        self.assertEqual(sorted(kept) + sorted(dropped), ['nA', 'nB'])
        self.assertEqual(next(iter(dropped.values()))[0]['reason'], nic_ports.EXCLUDED_OTHER_PORT)


class TestNoActivePortAnywhere(unittest.TestCase):
    def test_every_nic_down_is_dropped_with_a_reason_not_silently(self):
        # Returning an empty result would read to the caller like a node that
        # had no NICs at all, which is a different problem to investigate.
        nics = nic_ports.parse_nic_probe('CVSNIC|m0|0001:44:00.0|1|1: DOWN|2.5 Gb/sec')
        port, kept, dropped = nic_ports.select_common_port({'n': nics})
        self.assertEqual(port, nic_ports.DEFAULT_IB_PORT)
        self.assertEqual(kept, {})
        self.assertEqual(dropped['n'][0]['reason'], nic_ports.EXCLUDED_LINK_DOWN)

    def test_an_empty_inventory_reports_nothing_dropped(self):
        self.assertEqual(nic_ports.select_common_port({'n': []}), (nic_ports.DEFAULT_IB_PORT, {}, {}))


class TestThePortChoiceKeepsNodesNotNics(unittest.TestCase):
    """A matrix needs nodes to pair. A port up on one NIC-dense node must not
    beat one up on many smaller nodes and drop them all to keep the one."""

    @staticmethod
    def _nic(name, port):
        return {'nic': name, 'port': port, 'active': True, 'port_state': {port: {'active': True}}}

    def test_one_dense_node_does_not_outvote_many_smaller_ones(self):
        nics_by_node = {'dense': [self._nic(f'd{i}', '1') for i in range(16)]}
        for node in range(7):
            nics_by_node[f'n{node}'] = [self._nic(f'a{node}', '2'), self._nic(f'b{node}', '2')]
        port, kept, _dropped = nic_ports.select_common_port(nics_by_node)
        self.assertEqual(port, 2, 'port 2 keeps seven nodes; port 1 keeps one')
        self.assertEqual(len(kept), 7, 'the seven measurable nodes must survive')

    def test_nic_count_still_breaks_a_node_count_tie(self):
        nics_by_node = {
            'a': [self._nic('a0', '1'), self._nic('a1', '2'), self._nic('a2', '2')],
            'b': [self._nic('b0', '1'), self._nic('b1', '2'), self._nic('b2', '2')],
        }
        port, _kept, _dropped = nic_ports.select_common_port(nics_by_node)
        self.assertEqual(port, 2, 'both ports reach both nodes, so the NIC count decides')

    def test_a_symmetric_cluster_picks_the_same_port_every_run(self):
        nics_by_node = {n: [self._nic('x', '1'), self._nic('y', '2')] for n in ('a', 'b')}
        self.assertEqual(nic_ports.select_common_port(nics_by_node)[0], 1)


class TestThePortReturnedMatchesTheNicsKept(unittest.TestCase):
    """The NICs are filtered on the chosen label and the caller measures on
    the returned integer. If those two can disagree, every kept NIC is
    measured on a link the selection never checked."""

    @staticmethod
    def _nic(name, port):
        return {'nic': name, 'port': port, 'active': True, 'port_state': {port: {'active': True}}}

    def test_a_port_label_that_is_not_a_number_is_never_selected(self):
        port, kept, dropped = nic_ports.select_common_port({'A': [self._nic('n0', '1a')]})
        self.assertEqual(kept, {}, 'a port the run cannot address must keep no NIC')
        self.assertEqual(dropped['A'][0]['nic'], 'n0')
        self.assertEqual(port, nic_ports.DEFAULT_IB_PORT)

    def test_an_unaddressable_label_is_not_reported_as_a_down_link(self):
        # Every NIC reaching this function already has an active port, so
        # "no ACTIVE port" would send the user to check cabling that is fine.
        _port, _kept, dropped = nic_ports.select_common_port({'A': [self._nic('n0', '1a')]})
        self.assertEqual(dropped['A'][0]['reason'], nic_ports.EXCLUDED_UNADDRESSABLE_PORT)

    def test_a_genuinely_down_link_still_says_so(self):
        down = {'nic': 'n0', 'port': '1', 'active': False, 'port_state': {'1': {'active': False}}}
        _port, _kept, dropped = nic_ports.select_common_port({'A': [down]})
        self.assertEqual(dropped['A'][0]['reason'], nic_ports.EXCLUDED_LINK_DOWN)

    def test_port_zero_is_a_number_not_a_missing_value(self):
        # The helper's contract is "None if it is not one"; 0 is one.
        self.assertEqual(nic_ports._port_number('0'), 0)
        self.assertIsNone(nic_ports._port_number('1a'))

    def test_a_numeric_port_wins_over_an_unaddressable_one(self):
        nics = [self._nic('bad', '1a'), self._nic('bad2', '1a'), self._nic('good', '2')]
        port, kept, _dropped = nic_ports.select_common_port({'A': nics})
        self.assertEqual(port, 2, 'the majority label is unaddressable, so it cannot win')
        self.assertEqual([nic['nic'] for nic in kept['A']], ['good'])

    def test_every_kept_nic_reports_the_port_the_caller_is_given(self):
        nics = {'A': [self._nic('n0', '2')], 'B': [self._nic('n1', '2')]}
        port, kept, _dropped = nic_ports.select_common_port(nics)
        for node, items in kept.items():
            for nic in items:
                self.assertEqual(nic['port'], port, f'{node}/{nic["nic"]} disagrees with the run port')


class TestAnOffPortNicSaysWhichKindOfProblemItIs(unittest.TestCase):
    """Why a NIC is off the chosen port decides what the user checks. One up
    on another numbered port is a port-choice matter; one whose only active
    ports are unnumbered cannot be addressed at all."""

    @staticmethod
    def _nic(name, port, active=True):
        return {'nic': name, 'port': port, 'active': active, 'port_state': {port: {'active': active}}}

    def _reasons(self):
        nics = [self._nic('ok', '1'), self._nic('other', '2'), self._nic('odd', '1a'), self._nic('down', '3', False)]
        _port, _kept, dropped = nic_ports.select_common_port({'A': nics})
        return {item['nic']: item['reason'] for item in dropped['A']}

    def test_a_numbered_port_elsewhere_is_a_port_choice_matter(self):
        self.assertEqual(self._reasons()['other'], nic_ports.EXCLUDED_OTHER_PORT)

    def test_an_unnumbered_port_says_it_cannot_be_addressed(self):
        self.assertEqual(self._reasons()['odd'], nic_ports.EXCLUDED_UNADDRESSABLE_PORT)

    def test_a_down_link_still_says_so(self):
        self.assertEqual(self._reasons()['down'], nic_ports.EXCLUDED_LINK_DOWN)


if __name__ == '__main__':
    unittest.main()
