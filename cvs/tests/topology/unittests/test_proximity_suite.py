"""Proximity stage behaviour with a mocked orchestrator.

Node names, NIC names and addresses are synthetic; no cluster is used. The
stage is driven end to end -- discovery, pair selection, dispatch, parsing,
deck and topology.json -- rather than by patching each step's return, so the
fixtures are produced by the real code instead of being imagined.
"""

import re
import unittest
from unittest.mock import MagicMock

import pytest

from cvs.lib import globals
from cvs.lib.topology import proximity, proximity_reporting
from cvs.lib.topology import proximity_runner as runner
from cvs.lib.topology.settings import load_topology_config
from cvs.tests.topology import topology_validation as suite

NODES = ('nodeA', 'nodeB')
LEAF_0 = ('leaf-0', 'aa:bb:cc:00')
LEAF_1 = ('leaf-1', 'aa:bb:cc:01')


def _nic_probe(nics=('nic0', 'nic1')):
    lines = []
    for index, name in enumerate(nics):
        lines.append(f'CVSNIC|{name}|000{index}:44:00.0|1|4: ACTIVE|400 Gb/sec (4X NDR)')
    return '\n'.join(lines)


def _inventory(nodes=NODES, nics=('nic0', 'nic1')):
    pairing = [{'name': name, 'index': i, 'closest_gpus': [i], 'active': True} for i, name in enumerate(nics)]
    return {
        'rocm_path': '/opt/rocm',
        'nodes': {
            node: {'topology_error': '', 'pairing_nics': [dict(n) for n in pairing], 'excluded_nics': []}
            for node in nodes
        },
    }


def _rails(nodes=NODES, nics=('nic0', 'nic1'), mode='multi_switch'):
    rails = {'mode': mode, 'rails': [], 'legend': [], 'skipped': '', 'nodes': {}}
    for node in nodes:
        wiring = {}
        for index, nic in enumerate(nics):
            wiring[nic] = {'netdev': f'eth{index}', 'rail': LEAF_0 if index == 0 else LEAF_1}
        rails['nodes'][node] = {'status': 'pass', 'reason': '', 'wiring': wiring, 'gpus': [], 'findings': []}
    return rails


def _nic_ipv4(nodes=NODES, nics=('nic0', 'nic1')):
    return {
        node: {nic: {'netdev': f'eth{i}', 'ipv4': f'10.0.{i}.{n + 1}', 'cidr': ''} for i, nic in enumerate(nics)}
        for n, node in enumerate(nodes)
    }


def _gid_table(nics=('nic0', 'nic1')):
    return '\n'.join(
        f'GIDENT|{nic}|3|0000:0000:0000:0000:0000:ffff:c000:020{i}|RoCE v2|Ethernet' for i, nic in enumerate(nics)
    )


def _lat_row(value):
    return f' 8  2000  1.95  12.30  {value}  2.20  0.31  3.10  4.00'


def _orch(latency_for=None, hosts=NODES, binary=True, nics=('nic0', 'nic1')):
    """An orchestrator that answers each probe the stage makes, then measures.

    ``latency_for(src, dst)`` returns the microseconds a NIC pair reports.
    Defaults to a same-rail pair being faster, which is the shape the
    inference is meant to find.
    """
    if latency_for is None:

        def latency_for(own_nic, peer_nic):
            # Same rail crosses one switch; a different rail goes via a
            # spine, which is the two-tier shape the inference must find.
            return 2.10 if own_nic == peer_nic else 3.10

    orch = MagicMock()
    orch.all = MagicMock()
    orch.all.reachable_hosts = list(hosts)

    def exec_(cmd, hosts=None, timeout=None, detailed=False, print_console=True):
        targets = list(hosts or orch.all.reachable_hosts)
        if 'CVSNIC' in cmd:
            return {node: {'output': _nic_probe(nics), 'exit_code': 0} for node in targets}
        if 'command -v ib_write_lat' in cmd:
            text = f'{runner.LOG_BEGIN}|/usr/bin/ib_write_lat' if binary else ''
            return {node: text for node in targets}
        if '--tclass' in cmd:
            return {node: 'tclass=supported' for node in targets}
        if 'GIDENT' in cmd:
            return {node: _gid_table(nics) for node in targets}
        if 'pgrep' in cmd:
            return {node: 'pgrep_rc=1' for node in targets}
        return {node: '' for node in targets}

    def exec_cmd_list(cmd_list, timeout=None, print_console=True):
        # Reply as the round really would: pair each client slot with the
        # server slot of the same index to learn which two NICs it measures,
        # then emit one tagged log per client.
        slots = _slots(cmd_list)
        out = {}
        for node, command in zip(orch.all.reachable_hosts, cmd_list):
            out[node] = _reply(command, slots, latency_for)
        return out

    orch.exec.side_effect = exec_
    orch.exec_cmd_list.side_effect = exec_cmd_list
    return orch


# Every invocation names its device and writes to a tag that encodes its role
# (s = server, c = client) and its slot number within the round.
_INVOCATION_RE = re.compile(r'-d (?P<nic>\S+)[^\n]*?"\$LATDIR"/(?P<role>[sc])(?P<slot>p\d+)')


def _slots(cmd_list):
    """Map each round slot to the server NIC and client NIC it measures."""
    found = {}
    for command in cmd_list:
        for match in _INVOCATION_RE.finditer(command):
            found.setdefault(match.group('slot'), {})[match.group('role')] = match.group('nic')
    return found


def _reply(command, slots, latency_for):
    """Build the output the given round command would have produced."""
    text = ''
    for match in _INVOCATION_RE.finditer(command):
        if match.group('role') != 'c':
            continue
        slot = match.group('slot')
        pair = slots.get(slot, {})
        value = latency_for(pair.get('s', ''), pair.get('c', ''))
        tag = f'c{slot}'
        text += f'{runner.LOG_BEGIN}|{tag}\n{_lat_row(value)}\n{runner.RC_MARKER}|{tag}|0\n{runner.LOG_END}|{tag}\n'
    return text


def _state(**overrides):
    state = {
        'inventory': _inventory(),
        'rails': _rails(),
        'nic_ipv4': _nic_ipv4(),
    }
    state.update(overrides)
    return state


def _run(orch, state, config=None, env=None, cluster=None):
    globals.error_list = []
    suite.test_proximity(
        orch,
        state,
        config or load_topology_config({}),
        cluster or {'username': 'bob'},
        env or {},
        None,
    )


class TestProximityStage(unittest.TestCase):
    def test_a_multi_switch_cluster_is_measured_and_grouped(self):
        # Asserted on the tiers, not just on "something came back": a fixture
        # that collapsed to one tier would satisfy a looser check while
        # proving nothing about the inference the stage exists to run.
        state = _state()
        _run(_orch(), state)
        result = state['proximity']['result']
        self.assertEqual(result['reason'], '')
        self.assertEqual(len(result['tiers']), 2, 'same-rail and cross-rail must separate')
        self.assertEqual(result['baseline_us'], 2.10)
        self.assertEqual(result['per_switch_us'], 0.5)
        same_rail = proximity.pair_key(('nodeA', 'nic0'), ('nodeB', 'nic0'))
        cross_rail = proximity.pair_key(('nodeA', 'nic0'), ('nodeB', 'nic1'))
        self.assertEqual(result['switches_by_pair'][same_rail], 1)
        self.assertEqual(result['switches_by_pair'][cross_rail], 3)
        # The best path decides the node pair, with the disagreement kept.
        self.assertEqual(result['node_hops'][('nodeA', 'nodeB')]['switches'], 1)
        self.assertEqual(result['node_hops'][('nodeA', 'nodeB')]['max_switches'], 3)
        self.assertEqual(result['groups'], [['nodeA', 'nodeB']])
        self.assertEqual(globals.error_list, [])

    def test_a_single_switch_cluster_skips_and_reports_one_hop(self):
        # The ticket's second acceptance criterion, and the state the 10E
        # cluster is in.
        state = _state(rails=_rails(mode='single_switch'))
        with self.assertRaises(pytest.skip.Exception):
            _run(_orch(), state)
        result = state['proximity']['result']
        self.assertIn('1 hop', result['reason'])
        for entry in result['node_hops'].values():
            self.assertEqual(entry['switches'], 1)

    def test_the_record_is_written_even_when_the_stage_skips(self):
        # The deck and topology.json are the only record of what went
        # untested, so they must survive an early exit.
        state = _state(rails=_rails(mode='single_switch'))
        with self.assertRaises(pytest.skip.Exception):
            _run(_orch(), state)
        self.assertIn('proximity', state)
        self.assertIn('proximity_json', state)
        self.assertEqual(state['proximity_json']['meta']['coverage'], 'auto')

    def test_a_cluster_without_the_binary_skips_and_says_where_it_looked(self):
        # Missing on every node is an unmet prerequisite CVS does not install,
        # which is the same way rail validation treats a missing lldpd.
        state = _state()
        with self.assertRaises(pytest.skip.Exception):
            _run(_orch(binary=False), state)
        skipped = state['proximity']['skipped_by_node']
        self.assertEqual(sorted(skipped), list(NODES))
        for reason in skipped.values():
            self.assertIn('install perftest', reason)

    def test_the_binary_missing_on_only_some_nodes_fails_those_nodes(self):
        # The rest are measured, so passing would certify a cluster one node
        # of which was never tested. This is the partial case, which is a
        # different verdict from the cluster-wide one above.
        three = ('nodeA', 'nodeB', 'nodeC')
        orch = _orch(hosts=three, nics=('nic0', 'nic1'))
        base = orch.exec.side_effect

        def without_nodec(cmd, hosts=None, **kw):
            out = base(cmd, hosts=hosts, **kw)
            if 'command -v ib_write_lat' in cmd:
                out['nodeC'] = ''
            return out

        orch.exec.side_effect = without_nodec
        state = _state(inventory=_inventory(three), rails=_rails(three), nic_ipv4=_nic_ipv4(three))
        with self.assertRaises(pytest.fail.Exception):
            _run(orch, state)
        self.assertIn('nodeC', state['proximity']['node_failures'])
        self.assertNotIn('nodeC', state['proximity']['skipped_by_node'])
        self.assertTrue(any('nodeC' in error and 'not found' in error for error in globals.error_list))

    def test_a_node_whose_topology_could_not_be_read_fails(self):
        # The same rule test_nic_bandwidth applies to the same input.
        three = ('nodeA', 'nodeB', 'nodeC')
        inventory = _inventory(three)
        inventory['nodes']['nodeC']['topology_error'] = 'TransferBench not found on nodeC'
        state = _state(inventory=inventory, rails=_rails(three), nic_ipv4=_nic_ipv4(three))
        with self.assertRaises(pytest.fail.Exception):
            _run(_orch(hosts=three), state)
        self.assertIn('nodeC', state['proximity']['node_failures'])
        self.assertTrue(any('was not validated' in error for error in globals.error_list))

    def test_without_rail_validation_the_skip_says_so(self):
        # Not "LLDP found no switch", which would send the user to check
        # cabling that was never looked at.
        state = _state(rails={})
        with self.assertRaises(pytest.skip.Exception) as raised:
            _run(_orch(), state)
        self.assertIn('test_rail_validation did not run', str(raised.exception))

    def test_no_lldp_anywhere_does_not_claim_one_hop(self):
        # Found on 10E: lldpd was running but its socket was unreadable, so
        # rail validation failed and every node had empty wiring. Saying
        # "LLDP found no switch, so every node pair is 1 hop" stated a hop
        # count nothing had established.
        rails = _rails(mode='none')
        for record in rails['nodes'].values():
            record['wiring'] = {}
        state = _state(rails=rails)
        with self.assertRaises(pytest.skip.Exception) as raised:
            _run(_orch(), state)
        self.assertIn('no LLDP neighbour could be read', str(raised.exception))
        self.assertNotIn('1 hop', str(raised.exception))
        self.assertEqual(state['proximity']['result']['node_hops'], {})

    def test_a_node_without_an_lldp_neighbour_is_not_claimed_as_one_hop(self):
        rails = _rails(mode='single_switch')
        rails['nodes']['nodeB']['wiring'] = {}
        state = _state(rails=rails)
        with self.assertRaises(pytest.skip.Exception):
            _run(_orch(), state)
        self.assertEqual(state['proximity']['result']['node_hops'], {})
        self.assertIn('no LLDP neighbour', state['proximity']['skipped_by_node']['nodeB'])

    def test_an_unmeasured_node_fails_rather_than_being_dropped(self):
        # Good latency between the remaining nodes must not certify a node
        # that was never tested.
        orch = _orch()
        orch.exec_cmd_list.side_effect = lambda cmd_list, **kw: {node: '' for node in NODES}
        state = _state()
        with self.assertRaises(pytest.fail.Exception):
            _run(orch, state)
        self.assertTrue(state['proximity']['node_failures'])
        self.assertTrue(any('was not measured' in error for error in globals.error_list))

    def test_a_leftover_process_fails_the_run(self):
        orch = _orch()
        base = orch.exec.side_effect

        def with_survivor(cmd, **kw):
            if 'pgrep' in cmd:
                return {node: 'pgrep_rc=0' for node in NODES}
            return base(cmd, **kw)

        orch.exec.side_effect = with_survivor
        with self.assertRaises(pytest.fail.Exception):
            _run(orch, _state())
        self.assertTrue(any('outlived the run' in error for error in globals.error_list))

    def test_traceroute_is_off_unless_asked_for(self):
        state = _state()
        _run(_orch(), state)
        self.assertNotIn('proximity_traceroutes', state)

    def test_traceroute_runs_when_enabled(self):
        state = _state()
        _run(_orch(), state, config=load_topology_config({'traceroute': True}))
        self.assertIn('proximity_traceroutes', state)


class TestEndToEndReport(unittest.TestCase):
    def test_the_deck_and_json_agree_with_the_verdict(self):
        state = _state()
        _run(_orch(), state)
        deck = suite.topo_report.build_topology_deck(state, {'cluster_name': 'c1'})
        self.assertIn(proximity_reporting.GROUP, deck['groups'])
        self.assertIn(proximity_reporting.CLUSTER_GRID_META_KEY, deck['_meta'])
        self.assertIn('proximity_groups', deck['tables'])
        doc = suite.topo_report.build_topology_json(None, state['inventory'], {}, {}, proximity=state['proximity_json'])
        self.assertEqual(doc['proximity']['reason'], '')
        self.assertTrue(doc['proximity']['node_hops'])

    def test_a_skipped_run_still_names_the_untested_nodes_in_the_deck(self):
        state = _state()
        with self.assertRaises(pytest.skip.Exception):
            _run(_orch(binary=False), state)
        deck = suite.topo_report.build_topology_deck(state, {'cluster_name': 'c1'})
        cells = deck['groups'][proximity_reporting.GROUP]['nodes']
        self.assertEqual(sorted(cells), list(NODES))
        for cell in cells.values():
            self.assertEqual(cell['status'], 'na')
            self.assertIn('install perftest', cell['items_summary'])


class TestPairSelection(unittest.TestCase):
    def test_both_directions_of_a_pair_are_measured_once(self):
        by_node = {
            node: [{'nic': 'nic0', 'index': 0, 'gpu': 0}, {'nic': 'nic1', 'index': 1, 'gpu': 1}] for node in NODES
        }
        pairs = suite._proximity_pairs(by_node, {}, 'full', {})
        keys = {proximity.pair_key(pair['src'], pair['dst']) for pair in pairs}
        self.assertEqual(len(keys), len(pairs))
        # 2 nodes x 2 NICs each, cross-node only, unordered: 4 pairs.
        self.assertEqual(len(pairs), 4)

    def test_quick_coverage_keeps_every_anchor_and_samples_the_rest(self):
        nics = [f'nic{index}' for index in range(4)]
        by_node = {
            node: [{'nic': nic, 'index': i, 'gpu': i} for i, nic in enumerate(nics)] for node in ('n1', 'n2', 'n3')
        }
        rails = {(node, nic): (f'leaf-{i}', f'aa:0{i}') for node in by_node for i, nic in enumerate(nics)}
        full = suite._proximity_pairs(by_node, rails, 'full', {})
        quick = suite._sample_pairs(full, rails)
        self.assertLess(len(quick), len(full))
        anchors = [p for p in full if proximity.is_same_leaf(p['src'], p['dst'], rails)]
        kept = [p for p in quick if proximity.is_same_leaf(p['src'], p['dst'], rails)]
        self.assertEqual(len(kept), len(anchors), 'every anchor must survive sampling')


if __name__ == '__main__':
    unittest.main()
