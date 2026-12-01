"""Unit tests for the NIC bandwidth suite's collection helpers.

Node names and PCI addresses are synthetic; no orchestrator or cluster is used.
"""

import os
import sys
import unittest

import pytest
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..', '..'))

from cvs.lib.parallel import phandle
from cvs.lib.unittests.mce_dmesg_fixtures import CE_LINES
from cvs.lib.topology import nic_inventory, nic_reporting
from cvs.tests.topology import nic_bandwidth

# Shape of rocm_plib.get_gpu_pcie_bus_dict: {node: {card: {'PCI Bus': bdf}}}.
MAPPING = {
    'nodeA': {
        'card0': {'PCI Bus': '0001:01:00.0'},
        'card10': {'PCI Bus': '0002:01:00.0'},
        'card2': {'PCI Bus': '0003:01:00.0'},
    }
}

PROBE = '\n'.join(
    [
        'CVSNIC|nic0|0001:44:00.0|1|4: ACTIVE|400 Gb/sec (4X NDR)',
        'CVSNIC|nic1|0002:44:00.0|1|4: ACTIVE|400 Gb/sec (4X NDR)',
        'CVSNIC|nic9|0000:04:00.0|1|4: ACTIVE|400 Gb/sec (4X NDR)',
    ]
)


def _orch(exec_result):
    orch = MagicMock()
    orch.exec.return_value = {host: {'output': output, 'exit_code': 0} for host, output in exec_result.items()}
    return orch


class TestGpuBdfsByNode(unittest.TestCase):
    def test_gpu_order_follows_the_card_number_not_the_string(self):
        with patch.object(nic_bandwidth.rocm_plib, 'get_gpu_pcie_bus_dict', return_value=MAPPING):
            bdfs = nic_bandwidth._gpu_bdfs_by_node(MagicMock())
        self.assertEqual(bdfs['nodeA'], ['0001:01:00.0', '0003:01:00.0', '0002:01:00.0'])

    def test_unmapped_card_without_a_bdf_is_skipped(self):
        mapping = {'nodeA': {'card0': {}}}
        with patch.object(nic_bandwidth.rocm_plib, 'get_gpu_pcie_bus_dict', return_value=mapping):
            self.assertEqual(nic_bandwidth._gpu_bdfs_by_node(MagicMock())['nodeA'], [])

    def test_no_mapping_is_not_an_error(self):
        with patch.object(nic_bandwidth.rocm_plib, 'get_gpu_pcie_bus_dict', return_value=None):
            self.assertEqual(nic_bandwidth._gpu_bdfs_by_node(MagicMock()), {})


SETTINGS = {'tb_binary': 'TransferBench', 'use_sudo': False, 'nic_filter': None, 'transferbench_env': {}}

# TransferBench's own numbering, deliberately not the device-name order.
TB_TABLE = {
    'nodeA': [{'nic': 'nic1', 'index': 0, 'closest_gpus': [7]}, {'nic': 'nic0', 'index': 1, 'closest_gpus': [4]}]
}


class TestTheFilterNarrowsCandidatesBeforeThePortIsChosen(unittest.TestCase):
    """The port is picked by majority over the candidates. If the filter is
    applied only afterwards, the NICs it ruled out still get to choose, and
    the one NIC the user asked for is dropped as being on the wrong port."""

    # Two NICs up on port 1, one up only on port 2 -- the bot's scenario.
    PROBE = '\n'.join(
        [
            'CVSNIC|rdma0|0001:44:00.0|1|1: ACTIVE|400 Gb/sec (4X NDR)',
            'CVSNIC|rdma1|0002:44:00.0|1|1: ACTIVE|400 Gb/sec (4X NDR)',
            'CVSNIC|rdma5|0003:44:00.0|2|2: ACTIVE|400 Gb/sec (4X NDR)',
        ]
    )
    MAPPING = {
        'nodeA': {
            'card0': {'PCI Bus': '0001:01:00.0'},
            'card1': {'PCI Bus': '0002:01:00.0'},
            'card2': {'PCI Bus': '0003:01:00.0'},
        }
    }

    def _collect(self, nic_filter):
        settings = {**SETTINGS, 'nic_filter': nic_filter}
        table = {'nodeA': [{'nic': 'rdma5', 'index': 0, 'closest_gpus': [2]}]}
        with (
            patch.object(nic_bandwidth.rocm_plib, 'get_gpu_pcie_bus_dict', return_value=self.MAPPING),
            patch.object(nic_bandwidth.nic_table, 'query_nic_table', return_value=(table, {}, {})),
        ):
            result = nic_bandwidth._collect_inventory(_orch({'nodeA': self.PROBE}), settings)
        return result.nics, result.ib_port

    def test_a_filtered_nic_on_a_minority_port_survives(self):
        inventory, ib_port = self._collect('^(rdma5)$')
        self.assertEqual(ib_port, 2, 'the port must be chosen over the filtered candidates')
        self.assertEqual([nic['nic'] for nic in inventory.get('nodeA', [])], ['rdma5'])

    def test_without_a_filter_the_majority_port_still_wins(self):
        _inventory, ib_port = self._collect(None)
        self.assertEqual(ib_port, 1, 'unfiltered, the port up on the most NICs must still win')


class TestTheSelectedPortReachesDiscovery(unittest.TestCase):
    """The port is chosen from the probe, then used for both TransferBench
    calls. If the table were queried on a different port from the one the
    measurement uses, the indices CVS addresses NICs by would come from a
    different enumeration than the run."""

    PROBE_PORT_2 = '\n'.join(
        [
            'CVSNIC|nic0|0001:44:00.0|1|1: DOWN|400 Gb/sec (4X NDR)',
            'CVSNIC|nic0|0001:44:00.0|2|2: ACTIVE|400 Gb/sec (4X NDR)',
        ]
    )

    def test_the_table_is_queried_on_the_port_the_run_will_use(self):
        mapping = {'nodeA': {'card0': {'PCI Bus': '0001:01:00.0'}}}
        table = {'nodeA': [{'nic': 'nic0', 'index': 0, 'closest_gpus': [0]}]}
        with (
            patch.object(nic_bandwidth.rocm_plib, 'get_gpu_pcie_bus_dict', return_value=mapping),
            patch.object(nic_bandwidth.nic_table, 'query_nic_table', return_value=(table, {}, {})) as query,
        ):
            result = nic_bandwidth._collect_inventory(_orch({'nodeA': self.PROBE_PORT_2}), SETTINGS)
        ib_port = result.ib_port
        self.assertEqual(ib_port, 2, 'port 1 is down, so port 2 must be selected')
        self.assertEqual(query.call_args.kwargs['extra_env']['IB_PORT_NUMBER'], str(ib_port))

    def test_a_configured_port_does_not_override_the_selected_one(self):
        # The selection already ruled out the down port; honouring a stale
        # configured value here would query the table on a link that is down.
        mapping = {'nodeA': {'card0': {'PCI Bus': '0001:01:00.0'}}}
        table = {'nodeA': [{'nic': 'nic0', 'index': 0, 'closest_gpus': [0]}]}
        settings = {**SETTINGS, 'transferbench_env': {'IB_PORT_NUMBER': '1'}}
        with (
            patch.object(nic_bandwidth.rocm_plib, 'get_gpu_pcie_bus_dict', return_value=mapping),
            patch.object(nic_bandwidth.nic_table, 'query_nic_table', return_value=(table, {}, {})) as query,
        ):
            nic_bandwidth._collect_inventory(_orch({'nodeA': self.PROBE_PORT_2}), settings)
        self.assertEqual(query.call_args.kwargs['extra_env']['IB_PORT_NUMBER'], '2')


class TestCollectInventory(unittest.TestCase):
    def _collect(self, mapping, table=None, failures=None):
        with (
            patch.object(nic_bandwidth.rocm_plib, 'get_gpu_pcie_bus_dict', return_value=mapping),
            patch.object(
                nic_bandwidth.nic_table, 'query_nic_table', return_value=(table or TB_TABLE, {}, failures or {})
            ),
        ):
            return nic_bandwidth._collect_inventory(_orch({'nodeA': PROBE}), SETTINGS)[:2]

    def test_selects_backend_nics_and_records_why_others_were_left_out(self):
        mapping = {'nodeA': {'card0': {'PCI Bus': '0001:01:00.0'}, 'card1': {'PCI Bus': '0002:01:00.0'}}}
        inventory, excluded = self._collect(mapping)

        self.assertEqual(sorted(nic['nic'] for nic in inventory['nodeA']), ['nic0', 'nic1'])
        self.assertIn('nic9', [nic['nic'] for nic in excluded['nodeA']])

    def test_addressing_indices_come_from_transferbench_not_from_pci_order(self):
        # PCI affinity decides which NICs are backend NICs; TransferBench's
        # table decides how the transfer file addresses them. nic0 is first by
        # name but index 1 to TransferBench, and its GPU is 4, not 0.
        mapping = {'nodeA': {'card0': {'PCI Bus': '0001:01:00.0'}, 'card1': {'PCI Bus': '0002:01:00.0'}}}
        inventory, _ = self._collect(mapping)

        got = {nic['nic']: (nic['index'], nic['gpu']) for nic in inventory['nodeA']}
        self.assertEqual(got, {'nic1': (0, 7), 'nic0': (1, 4)})

    def test_a_nic_transferbench_cannot_address_is_excluded_with_a_reason(self):
        mapping = {'nodeA': {'card0': {'PCI Bus': '0001:01:00.0'}, 'card1': {'PCI Bus': '0002:01:00.0'}}}
        table = {'nodeA': [{'nic': 'nic0', 'index': 0, 'closest_gpus': [0]}]}
        inventory, excluded = self._collect(mapping, table=table)

        self.assertEqual([nic['nic'] for nic in inventory['nodeA']], ['nic0'])
        reasons = {nic['nic']: nic.get('reason') for nic in excluded['nodeA']}
        self.assertEqual(reasons.get('nic1'), nic_bandwidth.nic_inventory.EXCLUDED_NOT_IN_TB_TABLE)

    def test_node_with_no_usable_nics_is_absent_from_the_inventory(self):
        inventory, excluded = self._collect({'nodeA': {}})

        self.assertNotIn('nodeA', inventory)
        self.assertEqual(len(excluded['nodeA']), 3)

    def test_an_unavailable_nic_table_is_reported_separately_from_having_no_nics(self):
        # A node with eight healthy NICs whose TransferBench will not run must
        # not read as a node with nothing to measure: the first is a config
        # error to fix, the second is a cluster with no backend fabric.
        mapping = {'nodeA': {'card0': {'PCI Bus': '0001:01:00.0'}, 'card1': {'PCI Bus': '0002:01:00.0'}}}
        with (
            patch.object(nic_bandwidth.rocm_plib, 'get_gpu_pcie_bus_dict', return_value=mapping),
            patch.object(
                nic_bandwidth.nic_table,
                'query_nic_table',
                return_value=({}, {}, {'nodeA': 'TransferBench exited 127'}),
            ),
        ):
            result = nic_bandwidth._collect_inventory(_orch({'nodeA': PROBE}), SETTINGS)
        inventory, failures = result.nics, result.failures
        self.assertEqual(inventory, {})
        self.assertEqual(list(failures), ['nodeA'])
        self.assertIn('NIC table', failures['nodeA'])


class TestGpuDiscoveryDoesNotRequireSudo(unittest.TestCase):
    def test_gpu_addresses_are_read_without_sudo(self):
        # The shipped config sets use_sudo: false, so discovery must not
        # depend on passwordless sudo being available on every node.
        with patch.object(nic_bandwidth.rocm_plib, 'get_gpu_pcie_bus_dict', return_value={}) as probe:
            nic_bandwidth._gpu_bdfs_by_node(MagicMock())
        self.assertIs(probe.call_args.kwargs.get('use_sudo'), False)


def _dmesg_probe_orch(hosts, readable):
    """An orch whose hosts answer the dmesg probe only if they can read it."""
    orch = MagicMock()
    orch.hosts = list(hosts)
    orch.all.reachable_hosts = list(hosts)

    def exec_on_host(cmd, hosts=None, **_kwargs):
        if nic_bandwidth.DMESG_PROBE_MARKER not in cmd:
            return {host: '' for host in (hosts or [])}
        return {host: f'{nic_bandwidth.DMESG_PROBE_MARKER}={0 if host in readable else 1}' for host in (hosts or [])}

    orch.exec_on_host.side_effect = exec_on_host
    return orch


class TestDmesgWindow(unittest.TestCase):
    def test_the_kernel_log_is_scanned_on_the_host_handle(self):
        # A GPU reset is a host kernel event; the container's view is not it.
        orch = _dmesg_probe_orch(['n1'], {'n1'})
        window, scanned, unscanned = nic_bandwidth._dmesg_window(orch, orch.all.reachable_hosts)
        self.assertIsNotNone(window)
        self.assertEqual((scanned, unscanned), (['n1'], {}))
        window.handle.exec('dmesg')
        # exec_on_host reaches the host OS under either backend, which is
        # where a GPU reset or PCIe error is logged.
        self.assertEqual(orch.exec_on_host.call_args.kwargs['hosts'], ['n1'])

    def test_one_unreadable_host_does_not_disable_the_scan_everywhere(self):
        # Otherwise a single sudo-less node lets the whole cluster pass with
        # no kernel-error check at all.
        orch = _dmesg_probe_orch(['n1', 'n2'], {'n1'})
        window, _scanned, unscanned = nic_bandwidth._dmesg_window(orch, orch.all.reachable_hosts)
        self.assertIsNotNone(window, 'the readable host must still be scanned')
        self.assertEqual(window.handle.hosts, ['n1'])
        self.assertEqual(
            unscanned, {'n2': nic_bandwidth.KERNEL_LOG_NEEDS_SUDO}, 'the unreadable host must be reported, not ignored'
        )

    def test_no_window_when_nothing_is_readable_and_every_host_is_reported(self):
        # A probe that answered for nobody leaves every reachable host
        # unverified; reporting none of them would be a silent gap.
        orch = _dmesg_probe_orch(['n1', 'n2'], set())
        window, scanned, unscanned = nic_bandwidth._dmesg_window(orch, orch.all.reachable_hosts)
        self.assertIsNone(window)
        self.assertEqual(scanned, [])
        self.assertEqual(sorted(unscanned), ['n1', 'n2'])

    def test_sudo_allowed_for_true_but_not_dmesg_counts_as_unreadable(self):
        # A sudoers rule can permit `sudo -n true` and still deny dmesg, and
        # the collector pipes dmesg into grep, so a denial arrives as empty
        # output that scans clean. Only the real command settles it.
        orch = MagicMock()
        orch.hosts = ['n1']
        orch.all.reachable_hosts = ['n1']
        orch.exec_on_host.return_value = {'n1': f'sudo: a password is required\n{nic_bandwidth.DMESG_PROBE_MARKER}=1'}
        window, scanned, unscanned = nic_bandwidth._dmesg_window(orch, orch.all.reachable_hosts)
        self.assertIsNone(window)
        self.assertEqual(scanned, [])
        self.assertEqual(unscanned, {'n1': nic_bandwidth.KERNEL_LOG_NEEDS_SUDO})
        self.assertIn('dmesg', orch.exec_on_host.call_args.args[0], 'the probe must run dmesg itself')

    def test_a_banner_before_the_probe_result_is_still_read(self):
        orch = MagicMock()
        orch.hosts = ['n1']
        orch.all.reachable_hosts = ['n1']
        orch.exec_on_host.return_value = {'n1': f'Welcome to Ubuntu\n{nic_bandwidth.DMESG_PROBE_MARKER}=0'}
        _window, scanned, unscanned = nic_bandwidth._dmesg_window(orch, orch.all.reachable_hosts)
        self.assertEqual((scanned, unscanned), (['n1'], {}))


class TestErrorListIsolation(unittest.TestCase):
    def test_a_previous_tests_failures_do_not_fail_this_one(self):
        # globals.error_list is a session-wide singleton; update_test_result's
        # own contract is that each test starts it empty.
        from cvs.lib import globals as cvs_globals

        cvs_globals.error_list = ['a failure left behind by an earlier test']
        orch = MagicMock()
        orch.hosts = ['only-one']
        try:
            # One host is the shortest path through to the end of the suite.
            nic_bandwidth.test_nic_bandwidth(orch, {}, {}, {})
        except pytest.skip.Exception:
            pass
        self.assertEqual(cvs_globals.error_list, [], 'the suite must clear the shared error list')


class TestDiscoveryFailuresAreNotCollapsed(unittest.TestCase):
    def test_a_node_failing_two_ways_reports_both(self):
        # GPU discovery and the NIC table failing call for different
        # follow-up; keeping only the last would send the user after one.
        mapping = {'nodeA': {}}
        with (
            patch.object(nic_bandwidth.rocm_plib, 'get_gpu_pcie_bus_dict', return_value=mapping),
            patch.object(
                nic_bandwidth.nic_table,
                'query_nic_table',
                return_value=({}, {}, {'nodeA': 'TransferBench exited 127'}),
            ),
        ):
            failures = nic_bandwidth._collect_inventory(_orch({'nodeA': PROBE}), SETTINGS).failures
        self.assertIn('GPU PCI addresses', failures['nodeA'])
        self.assertIn('NIC table', failures['nodeA'])


class TestUnreachableHostsAreNotBlamedOnSudo(unittest.TestCase):
    def test_an_unreachable_host_is_not_reported_as_missing_sudo(self):
        orch = _dmesg_probe_orch(['n1', 'n2'], {'n1', 'n2'})
        orch.hosts = ['n1', 'n2', 'gone']
        window, _scanned, unscanned = nic_bandwidth._dmesg_window(orch, orch.all.reachable_hosts)
        self.assertIsNotNone(window)
        self.assertEqual(unscanned, {}, 'an unreachable host has a different problem')


class _NodeAccountingCase(unittest.TestCase):
    """Shared harness; holds no tests of its own so a subclass does not
    re-run the whole parent suite under its own name."""

    def _run(self, hosts, inventory, matrix, excluded=None):
        from cvs.lib import globals as cvs_globals

        cvs_globals.error_list = []
        orch = MagicMock()
        orch.hosts = list(hosts)
        settings = {
            'flag_below_pct_of_median': 90,
            'coverage': 'full',
            'traffic_class': 0,
            'message_size': '64M',
            'queue_pairs': 4,
        }
        with (
            patch.object(
                nic_bandwidth,
                '_collect_inventory',
                return_value=(inventory, excluded or {}, {}, 1, set(inventory) | set(excluded or {}), set(), False),
            ),
            patch.object(nic_bandwidth, '_dmesg_window', return_value=(None, [], {})),
            patch.object(nic_bandwidth.nic_runner, 'run_matrix', return_value=(matrix, [1, 2], [])),
            patch.object(nic_bandwidth, '_write_topology_json'),
            patch.object(nic_bandwidth.nic_reporting, 'record_results'),
            patch.object(nic_bandwidth.nic_reporting, 'make_meta', return_value={}),
        ):
            try:
                nic_bandwidth.test_nic_bandwidth(orch, settings, {}, {})
            except pytest.fail.Exception as exc:
                # pytest's Failed derives from BaseException, so a bare
                # `except Exception` would let it escape the harness.
                return str(exc)
        return ''

    @staticmethod
    def _matrix(nodes):
        m = {}
        for src in nodes:
            for dst in nodes:
                if src != dst:
                    m.setdefault((src, 'n0'), {})[(dst, 'n0')] = 100.0
        return m


class TestEveryNodeIsAccountedFor(_NodeAccountingCase):
    """A validation suite must never certify a cluster a node of which was
    never measured."""

    def test_a_node_that_vanished_before_the_run_is_reported(self):
        # In inventory at discovery, gone from the matrix by the time it ran.
        inv = {n: [{'nic': 'n0', 'index': 0, 'gpu': 0}] for n in ('A', 'B', 'C')}
        failure = self._run(['A', 'B', 'C'], inv, self._matrix(['A', 'B']))
        self.assertIn('C was not measured', failure, 'a dropped node must not pass silently')

    def test_a_node_whose_links_are_all_down_is_reported_with_that_reason(self):
        # Probes fine, has GPUs, answers the table query -- but nothing is up.
        # Not a discovery failure, so it is caught as having nothing
        # addressable, which must fail rather than read as "not applicable".
        inv = {n: [{'nic': 'n0', 'index': 0, 'gpu': 0}] for n in ('A', 'B')}
        excluded = {'C': [{'nic': 'n0', 'reason': nic_bandwidth.nic_inventory.EXCLUDED_LINK_DOWN}]}
        failure = self._run(['A', 'B', 'C'], inv, self._matrix(['A', 'B']), excluded=excluded)
        self.assertIn('C has no addressable backend NIC', failure)
        self.assertIn(nic_bandwidth.nic_inventory.EXCLUDED_LINK_DOWN, failure, 'the real reason must be named')

    def test_a_fully_measured_cluster_still_passes(self):
        inv = {n: [{'nic': 'n0', 'index': 0, 'gpu': 0}] for n in ('A', 'B')}
        self.assertEqual(self._run(['A', 'B'], inv, self._matrix(['A', 'B'])), '')


class TestAnEmptyRunStillNamesTheNodes(_NodeAccountingCase):
    """A run that measured nothing must still say which nodes went untested
    and why, not just that it failed."""

    def _run_empty(self, hosts, problems, pairs):
        from cvs.lib import globals as cvs_globals

        cvs_globals.error_list = []
        orch = MagicMock()
        orch.hosts = list(hosts)
        inv = {h: [{'nic': 'n0', 'index': 0, 'gpu': 0}] for h in hosts}
        settings = {
            'flag_below_pct_of_median': 90,
            'coverage': 'full',
            'traffic_class': 0,
            'message_size': '64M',
            'queue_pairs': 4,
        }
        with (
            patch.object(nic_bandwidth, '_collect_inventory', return_value=(inv, {}, {}, 1, set(inv), set(), False)),
            patch.object(nic_bandwidth, '_dmesg_window', return_value=(None, [], {})),
            patch.object(nic_bandwidth.nic_runner, 'run_matrix', return_value=({}, pairs, problems)),
            patch.object(nic_bandwidth, '_write_topology_json'),
        ):
            try:
                nic_bandwidth.test_nic_bandwidth(orch, settings, {}, {})
            except pytest.fail.Exception as exc:
                return str(exc)
        return ''

    def test_every_node_is_named_even_when_nothing_was_measured(self):
        failure = self._run_empty(['A', 'B'], [], [1, 2])
        self.assertIn('A was not measured', failure)
        self.assertIn('B was not measured', failure)

    def test_the_reason_the_run_produced_nothing_reaches_the_verdict(self):
        # problems is otherwise only logged, so the staging reason would be
        # invisible to anyone reading the failure.
        failure = self._run_empty(['A', 'B'], ['staging incomplete, no measurement attempted'], [1, 2])
        self.assertIn('staging incomplete', failure)

    def test_no_planned_pairs_says_so_rather_than_blaming_transferbench(self):
        failure = self._run_empty(['A', 'B'], [], [])
        self.assertIn('no cross-node NIC pair could be planned', failure)


class TestADeadFabricFailsRatherThanSkips(unittest.TestCase):
    """ "Every backend link is down" is the fault this suite exists to find.
    Reporting it as "not applicable" would hide a dead cluster."""

    def _run(self, probed, inventory, excluded):
        from cvs.lib import globals as cvs_globals

        cvs_globals.error_list = []
        orch = MagicMock()
        orch.hosts = sorted(probed)
        settings = {
            'flag_below_pct_of_median': 90,
            'coverage': 'full',
            'traffic_class': 0,
            'message_size': '64M',
            'queue_pairs': 4,
        }
        with (
            patch.object(
                nic_bandwidth,
                '_collect_inventory',
                return_value=(inventory, excluded, {}, 1, set(probed), set(), False),
            ),
            patch.object(nic_bandwidth, '_dmesg_window', return_value=(None, [], {})),
            patch.object(nic_bandwidth, '_write_topology_json'),
        ):
            try:
                nic_bandwidth.test_nic_bandwidth(orch, settings, {}, {})
            except pytest.fail.Exception as exc:
                return 'FAIL', str(exc)
            except pytest.skip.Exception as exc:
                return 'SKIP', str(exc)
        return 'PASS', ''

    def test_every_link_down_cluster_wide_fails(self):
        down = [{'nic': 'n0', 'reason': nic_bandwidth.nic_inventory.EXCLUDED_LINK_DOWN}]
        verdict, detail = self._run({'A', 'B'}, {}, {'A': down, 'B': down})
        self.assertEqual(verdict, 'FAIL', 'a dead fabric must not read as "not applicable"')
        self.assertIn('no addressable backend NIC', detail)

    def test_a_node_with_no_addressable_nic_is_named_once_not_twice(self):
        # It must not also be reported by the later "was not measured" check:
        # one fault, one line.
        down = [{'nic': 'n0', 'reason': nic_bandwidth.nic_inventory.EXCLUDED_LINK_DOWN}]
        _, detail = self._run({'A', 'B'}, {}, {'A': down, 'B': down})
        self.assertNotIn('was not measured', detail)


class TestDiscoveryReasonsReadCorrectly(unittest.TestCase):
    """The reason is quoted verbatim into the failure, so each one has to be a
    true sentence on its own -- a wrapper saying the probe did not complete
    contradicts "found no RDMA devices" and doubles up on the timeout case."""

    def _reason_for(self, probe_result):
        orch = MagicMock()
        orch.exec.return_value = {'nodeA': probe_result}
        _, failures = nic_bandwidth.nic_inventory.collect_nic_inventory(orch)
        return failures['nodeA']

    def test_each_probe_outcome_reads_as_one_true_statement(self):
        cases = [
            {'output': 'ABORT: Host Unreachable Error', 'exit_code': 0},
            {'output': 'partial', 'exit_code': 255},
            {'output': '', 'exit_code': 0},
        ]
        for case in cases:
            reason = self._reason_for(case)
            with self.subTest(reason=reason):
                self.assertNotIn('did not complete (', reason, 'reason must not be double-wrapped')
                self.assertEqual(reason.count('probe'), 1, 'the probe must be mentioned exactly once')

    def test_a_node_with_no_rdma_device_does_not_claim_the_probe_failed(self):
        reason = self._reason_for({'output': '', 'exit_code': 0})
        self.assertIn('no RDMA devices', reason)
        self.assertNotIn('did not complete', reason, 'the probe completed; it found nothing')


class TestTheReportIsPublishedBeforeTheVerdict(unittest.TestCase):
    """update_test_result raises. Anything published after it is lost, so a
    failed run would leave the user a pytest message and no record of which
    nodes went untested or why."""

    SETTINGS = {
        'flag_below_pct_of_median': 90,
        'coverage': 'full',
        'traffic_class': 0,
        'message_size': '64M',
        'queue_pairs': 4,
    }

    def _run(self, hosts, inventory, matrix, excluded=None, failures=None, problems=None, unscanned=None):
        from cvs.lib import globals as cvs_globals

        cvs_globals.error_list = []
        orch = MagicMock()
        orch.hosts = list(hosts)
        store = {}
        probed = set(inventory) | set(excluded or {})
        window = MagicMock() if unscanned else None
        with (
            patch.object(
                nic_bandwidth,
                '_collect_inventory',
                return_value=(inventory, excluded or {}, failures or {}, 1, probed, set(), False),
            ),
            patch.object(
                nic_bandwidth,
                '_dmesg_window',
                return_value=(window, [], {host: nic_bandwidth.KERNEL_LOG_NEEDS_SUDO for host in (unscanned or [])}),
            ),
            patch.object(nic_bandwidth, '_dmesg_probe', return_value=([], [], [])),
            patch.object(nic_bandwidth.nic_runner, 'run_matrix', return_value=(matrix, [1, 2], problems or [])),
            patch.object(nic_bandwidth, '_write_topology_json') as topology,
        ):
            try:
                nic_bandwidth.test_nic_bandwidth(orch, self.SETTINGS, {}, store)
            except pytest.fail.Exception:
                pass
        return store, topology

    @staticmethod
    def _records(store):
        return store.get('groups', {}).get(nic_reporting.GROUP, {}).get('nodes', {})

    @staticmethod
    def _matrix(nodes):
        m = {}
        for src in nodes:
            for dst in nodes:
                if src != dst:
                    m.setdefault((src, 'n0'), {})[(dst, 'n0')] = 100.0
        return m

    def test_a_discovery_failure_is_published_even_though_nothing_was_measured(self):
        store, topology = self._run(['A', 'B'], {}, {}, failures={'A': 'host unreachable', 'B': 'host unreachable'})
        records = self._records(store)
        self.assertEqual(sorted(records), ['A', 'B'], 'the deck must carry both nodes')
        self.assertEqual(records['A']['status'], 'fail')
        topology.assert_called_once()

    def test_an_empty_matrix_is_published_before_the_verdict(self):
        inv = {n: [{'nic': 'n0', 'index': 0, 'gpu': 0}] for n in ('A', 'B')}
        store, topology = self._run(['A', 'B'], inv, {}, problems=['staging incomplete'])
        self.assertEqual(sorted(self._records(store)), ['A', 'B'])
        topology.assert_called_once()

    def test_a_kernel_check_failure_does_not_leave_a_measured_node_passing(self):
        # Bandwidth was fine, so the node would otherwise be recorded 'pass'
        # while the suite's own verdict is FAIL -- the deck must not disagree.
        inv = {n: [{'nic': 'n0', 'index': 0, 'gpu': 0}] for n in ('A', 'B')}
        store, _ = self._run(['A', 'B'], inv, self._matrix(['A', 'B']), unscanned=['A'])
        records = self._records(store)
        self.assertEqual(records['A']['status'], 'fail', 'an unscanned kernel log is not a pass')
        self.assertEqual(records['B']['status'], 'pass')
        self.assertIn('kernel errors', str(records['A']['items']))
        self.assertTrue(records['A']['heatmaps'], 'the measured bandwidth must still be shown')

    def test_a_node_lost_after_discovery_is_failed_not_marked_na(self):
        inv = {n: [{'nic': 'n0', 'index': 0, 'gpu': 0}] for n in ('A', 'B', 'C')}
        store, _ = self._run(['A', 'B', 'C'], inv, self._matrix(['A', 'B']))
        records = self._records(store)
        self.assertEqual(records['C']['status'], 'fail', "'na' reads as \"does not apply\"")


class TestAFilterIsIntentNotAFault(unittest.TestCase):
    """nic_filter is the user narrowing the run. A node it leaves out is out
    of scope, not broken -- on a cluster whose nodes name NICs differently,
    failing it would be a verdict no change to that node can clear.

    Every fixture here carries a management NIC alongside the filtered one,
    because every real node does: a node's exclusion reasons are never the
    filter alone, so scope cannot be inferred from them downstream.
    """

    SETTINGS = {
        'flag_below_pct_of_median': 90,
        'coverage': 'full',
        'traffic_class': 0,
        'message_size': '64M',
        'queue_pairs': 4,
        'nic_filter': '^rdma',
    }
    MGMT = {'nic': 'mgmt0', 'reason': nic_inventory.EXCLUDED_NO_LOCAL_GPU}
    FILTERED = {'nic': 'mlx0', 'reason': nic_inventory.EXCLUDED_BY_FILTER}

    def _run(self, inventory, excluded, matrix, out_of_scope=(), filter_kept_nothing=False):
        from cvs.lib import globals as cvs_globals

        cvs_globals.error_list = []
        store = {}
        orch = MagicMock()
        orch.hosts = sorted(set(inventory) | set(excluded))
        probed = set(inventory) | set(excluded)
        with (
            patch.object(
                nic_bandwidth,
                '_collect_inventory',
                return_value=(inventory, excluded, {}, 1, probed, set(out_of_scope), filter_kept_nothing),
            ),
            patch.object(nic_bandwidth, '_dmesg_window', return_value=(None, [], {})),
            patch.object(nic_bandwidth, '_dmesg_probe', return_value=([], [], [])),
            patch.object(nic_bandwidth.nic_runner, 'run_matrix', return_value=(matrix, [1, 2], [])),
            patch.object(nic_bandwidth, '_write_topology_json'),
        ):
            try:
                nic_bandwidth.test_nic_bandwidth(orch, self.SETTINGS, {}, store)
            except pytest.fail.Exception as exc:
                return str(exc), store
        return '', store

    @staticmethod
    def _matrix(nodes):
        m = {}
        for src in nodes:
            for dst in nodes:
                if src != dst:
                    m.setdefault((src, 'n0'), {})[(dst, 'n0')] = 100.0
        return m

    def test_a_node_the_filter_excludes_does_not_fail_the_run(self):
        inv = {n: [{'nic': 'rdma0', 'index': 0, 'gpu': 0}] for n in ('A', 'B')}
        failure, _ = self._run(inv, {'C': [self.MGMT, self.FILTERED]}, self._matrix(['A', 'B']), out_of_scope=['C'])
        self.assertEqual(failure, '', 'the management NIC must not turn a filtered node into a failure')

    def test_the_filtered_node_is_recorded_as_out_of_scope_not_as_having_no_nics(self):
        inv = {n: [{'nic': 'rdma0', 'index': 0, 'gpu': 0}] for n in ('A', 'B')}
        _, store = self._run(inv, {'C': [self.MGMT, self.FILTERED]}, self._matrix(['A', 'B']), out_of_scope=['C'])
        record = store['groups'][nic_reporting.GROUP]['nodes']['C']
        self.assertEqual(record['status'], 'na')
        self.assertIn('nic_filter', record['items_summary'])
        self.assertNotIn('no addressable backend NIC', record['items_summary'], 'node C does have backend NICs')

    def test_a_node_excluded_for_a_real_fault_still_fails(self):
        inv = {n: [{'nic': 'rdma0', 'index': 0, 'gpu': 0}] for n in ('A', 'B')}
        excluded = {'C': [self.MGMT, {'nic': 'rdma0', 'reason': nic_inventory.EXCLUDED_LINK_DOWN}]}
        failure, _ = self._run(inv, excluded, self._matrix(['A', 'B']))
        self.assertIn('C has no addressable backend NIC', failure)

    def test_a_filter_that_matches_nothing_anywhere_is_a_config_error(self):
        # Narrowing to nothing is a typo, not a narrower run.
        excluded = {n: [self.MGMT, self.FILTERED] for n in ('A', 'B')}
        failure, _ = self._run({}, excluded, {}, out_of_scope=['A', 'B'], filter_kept_nothing=True)
        self.assertIn('matched no NIC on any node', failure)


class TestADeadHostIsNotBlamedOnSudo(unittest.TestCase):
    """The probe after the measurement is where a node that died during the
    run shows up. Reporting it as needing passwordless sudo sends the user to
    configure a host that is not answering."""

    def test_an_unreachable_host_is_classified_apart_from_a_refusal(self):
        orch = MagicMock()
        orch.exec_on_host.return_value = {
            'alive': f'{nic_bandwidth.DMESG_PROBE_MARKER}=0',
            'denied': f'sudo: a password is required\n{nic_bandwidth.DMESG_PROBE_MARKER}=1',
            'gone': phandle.UNREACHABLE_MARKER,
        }
        readable, denied, unreachable = nic_bandwidth._dmesg_probe(orch, ['alive', 'denied', 'gone'])
        self.assertEqual((readable, denied, unreachable), (['alive'], ['denied'], ['gone']))

    def test_a_host_that_answers_nothing_at_all_is_treated_as_gone(self):
        orch = MagicMock()
        orch.exec_on_host.return_value = {'alive': f'{nic_bandwidth.DMESG_PROBE_MARKER}=0'}
        _readable, denied, unreachable = nic_bandwidth._dmesg_probe(orch, ['alive', 'vanished'])
        self.assertEqual((denied, unreachable), ([], ['vanished']))

    def test_a_host_that_printed_no_status_line_is_not_called_a_sudo_problem(self):
        # The probe always echoes its status, so silence means it never
        # finished -- a reset connection or a timeout on a large ring buffer.
        orch = MagicMock()
        orch.exec_on_host.return_value = {'quiet': '', 'noise': 'Welcome to Ubuntu\nlast login: today'}
        _readable, denied, unreachable = nic_bandwidth._dmesg_probe(orch, ['quiet', 'noise'])
        self.assertEqual(denied, [], 'no status line is not a refusal')
        self.assertEqual(unreachable, ['noise', 'quiet'])

    def test_a_nonzero_status_line_is_a_refusal(self):
        orch = MagicMock()
        orch.exec_on_host.return_value = {'denied': f'{nic_bandwidth.DMESG_PROBE_MARKER}=1'}
        _readable, denied, unreachable = nic_bandwidth._dmesg_probe(orch, ['denied'])
        self.assertEqual((denied, unreachable), (['denied'], []))

    def test_the_window_reports_each_host_with_its_own_reason(self):
        orch = MagicMock()
        orch.hosts = ['denied', 'gone']
        orch.exec_on_host.return_value = {
            'denied': f'{nic_bandwidth.DMESG_PROBE_MARKER}=1',
            'gone': phandle.UNREACHABLE_MARKER,
        }
        _window, _scanned, unscanned = nic_bandwidth._dmesg_window(orch, {'denied', 'gone'})
        self.assertEqual(unscanned['denied'], nic_bandwidth.KERNEL_LOG_NEEDS_SUDO)
        self.assertEqual(unscanned['gone'], nic_bandwidth.KERNEL_LOG_HOST_GONE)
        self.assertNotIn('sudo', unscanned['gone'], 'a dead host must not be reported as a sudo problem')


class TestScopeIsDecidedWhereTheFilterIsApplied(unittest.TestCase):
    """Driving the real _collect_inventory, because the bug this guards was
    invisible to a mocked one: a node's reasons always include its management
    NIC, so 'the filter was the only reason' is never true on real hardware."""

    PROBE = '\n'.join(
        [
            'CVSNIC|rdma0|0001:44:00.0|1|1: ACTIVE|400 Gb/sec (4X NDR)',
            'CVSNIC|mgmt0|0000:04:00.0|1|1: ACTIVE|25 Gb/sec (1X EDR)',
        ]
    )
    MAPPING = {'nodeA': {'card0': {'PCI Bus': '0001:01:00.0'}}}

    def test_a_node_filtered_out_is_named_out_of_scope_despite_its_mgmt_nic(self):
        settings = {**SETTINGS, 'nic_filter': '^(nothing-matches)$'}
        with (
            patch.object(nic_bandwidth.rocm_plib, 'get_gpu_pcie_bus_dict', return_value=self.MAPPING),
            patch.object(nic_bandwidth.nic_table, 'query_nic_table', return_value=({}, {}, {})),
        ):
            result = nic_bandwidth._collect_inventory(_orch({'nodeA': self.PROBE}), settings)
        self.assertEqual(result.out_of_scope, {'nodeA'})
        reasons = sorted({nic['reason'] for nic in result.excluded['nodeA']})
        self.assertIn(nic_inventory.EXCLUDED_NO_LOCAL_GPU, reasons, 'the fixture must look like real hardware')
        self.assertNotEqual(reasons, [nic_inventory.EXCLUDED_BY_FILTER], 'scope is not inferable from the reasons')

    def test_a_node_the_filter_keeps_is_not_out_of_scope(self):
        settings = {**SETTINGS, 'nic_filter': '^rdma'}
        table = {'nodeA': [{'nic': 'rdma0', 'index': 0, 'closest_gpus': [0]}]}
        with (
            patch.object(nic_bandwidth.rocm_plib, 'get_gpu_pcie_bus_dict', return_value=self.MAPPING),
            patch.object(nic_bandwidth.nic_table, 'query_nic_table', return_value=(table, {}, {})),
        ):
            result = nic_bandwidth._collect_inventory(_orch({'nodeA': self.PROBE}), settings)
        self.assertEqual(result.out_of_scope, set())
        self.assertEqual([nic['nic'] for nic in result.nics['nodeA']], ['rdma0'])


class TestTheKernelScanCoversTheNodesUnderTest(unittest.TestCase):
    def test_the_window_is_asked_for_the_measured_nodes_not_every_host(self):
        # A node that already failed discovery has its verdict; failing it
        # again for an unread kernel log reports one fault as two.
        from cvs.lib import globals as cvs_globals

        cvs_globals.error_list = []
        orch = MagicMock()
        orch.hosts = ['A', 'B', 'gone']
        orch.all.reachable_hosts = ['A', 'B', 'gone']
        inv = {n: [{'nic': 'n0', 'index': 0, 'gpu': 0}] for n in ('A', 'B')}
        matrix = {('A', 'n0'): {('B', 'n0'): 100.0}, ('B', 'n0'): {('A', 'n0'): 100.0}}
        with (
            patch.object(
                nic_bandwidth,
                '_collect_inventory',
                return_value=(inv, {}, {'gone': 'host unreachable'}, 1, {'A', 'B', 'gone'}, set(), False),
            ),
            patch.object(nic_bandwidth, '_dmesg_window', return_value=(None, [], {})) as window,
            patch.object(nic_bandwidth.nic_runner, 'run_matrix', return_value=(matrix, [1], [])),
            patch.object(nic_bandwidth, '_write_topology_json'),
        ):
            try:
                nic_bandwidth.test_nic_bandwidth(orch, TestAFilterIsIntentNotAFault.SETTINGS, {}, {})
            except pytest.fail.Exception:
                pass
        self.assertEqual(window.call_args.args[1], {'A', 'B'}, 'the unreachable node must not be scanned too')


class TestKernelErrorsReachTheRecord(unittest.TestCase):
    """The scan fails the test on its own, so the verdict was never the gap:
    the node it happened on has to reach the record too, or a node with
    healthy bandwidth and a PCIe error is written to the deck as a pass."""

    SETTINGS = TestAFilterIsIntentNotAFault.SETTINGS

    def _run(self, matrix, scan_result):
        from cvs.lib import globals as cvs_globals

        cvs_globals.error_list = []
        store = {}
        inv = {n: [{'nic': 'n0', 'index': 0, 'gpu': 0}] for n in ('A', 'B')}
        orch = MagicMock()
        orch.hosts = ['A', 'B']
        window = MagicMock()
        window.close_and_scan.return_value = scan_result
        with (
            patch.object(nic_bandwidth, '_collect_inventory', return_value=(inv, {}, {}, 1, {'A', 'B'}, set(), False)),
            patch.object(nic_bandwidth, '_dmesg_window', return_value=(window, ['A', 'B'], {})),
            patch.object(nic_bandwidth, '_dmesg_probe', return_value=(['A', 'B'], [], [])),
            patch.object(nic_bandwidth.nic_runner, 'run_matrix', return_value=(matrix, [1, 2], [])),
            patch.object(nic_bandwidth, '_write_topology_json'),
        ):
            try:
                nic_bandwidth.test_nic_bandwidth(orch, self.SETTINGS, {}, store)
            except pytest.fail.Exception:
                pass
        return store['groups'][nic_reporting.GROUP]['nodes']

    @staticmethod
    def _matrix():
        return {('A', 'n0'): {('B', 'n0'): 100.0}, ('B', 'n0'): {('A', 'n0'): 100.0}}

    def test_a_node_with_kernel_errors_is_not_recorded_as_passing(self):
        records = self._run(self._matrix(), {'A': ['pcieport 0000:00:01.0: AER: Corrected error']})
        self.assertEqual(records['A']['status'], 'fail', 'bandwidth was fine, the kernel log was not')
        self.assertEqual(records['B']['status'], 'pass')
        self.assertIn('kernel errors', str(records['A']['items']))

    def test_a_clean_scan_leaves_every_node_passing(self):
        records = self._run(self._matrix(), {'A': [], 'B': []})
        self.assertEqual({r['status'] for r in records.values()}, {'pass'})

    def test_a_scan_returning_nothing_is_not_an_error(self):
        records = self._run(self._matrix(), None)
        self.assertEqual({r['status'] for r in records.values()}, {'pass'})


class TestTheFilterVerdictNamesTheRightFault(unittest.TestCase):
    """ "No node ended up addressable" is not "the filter matched nothing".
    Nodes the filter kept can still lose every NIC to the port choice or to
    TransferBench's table, and blaming the filter sends the user to edit one
    that worked instead of reading the reasons already recorded."""

    PROBE = '\n'.join(
        [
            'CVSNIC|rdma0|0001:44:00.0|1|1: ACTIVE|400 Gb/sec (4X NDR)',
            'CVSNIC|mgmt0|0000:04:00.0|1|1: ACTIVE|25 Gb/sec (1X EDR)',
        ]
    )
    OTHER_PROBE = '\n'.join(
        [
            'CVSNIC|mlx0|0001:44:00.0|1|1: ACTIVE|400 Gb/sec (4X NDR)',
            'CVSNIC|mgmt0|0000:04:00.0|1|1: ACTIVE|25 Gb/sec (1X EDR)',
        ]
    )
    MAPPING = {node: {'card0': {'PCI Bus': '0001:01:00.0'}} for node in ('A', 'B')}

    def _collect(self, nic_filter, table):
        settings = {**SETTINGS, 'nic_filter': nic_filter}
        with (
            patch.object(nic_bandwidth.rocm_plib, 'get_gpu_pcie_bus_dict', return_value=self.MAPPING),
            patch.object(nic_bandwidth.nic_table, 'query_nic_table', return_value=(table, {}, {})),
        ):
            return nic_bandwidth._collect_inventory(_orch({'A': self.PROBE, 'B': self.PROBE}), settings)

    def test_a_filter_that_kept_nics_is_not_blamed_when_the_table_drops_them(self):
        # The filter matched rdma0 on both nodes; TransferBench then lists
        # neither, so nothing is addressable -- but not because of the filter.
        result = self._collect('^rdma', {})
        self.assertEqual(result.nics, {})
        self.assertFalse(result.filter_kept_nothing, 'the filter did match; the table is what dropped them')

    def test_a_filter_that_kept_nothing_anywhere_is_reported(self):
        result = self._collect('^(no-such-nic)$', {})
        self.assertTrue(result.filter_kept_nothing)

    def test_no_filter_is_never_blamed(self):
        self.assertFalse(self._collect(None, {}).filter_kept_nothing)

    def test_the_suite_does_not_blame_a_working_filter_when_the_table_empties_it(self):
        # Four nodes: the filter keeps rdma0 on A and B and matches nothing on
        # C and D. TransferBench then lists none of them, so no node is
        # addressable -- the condition that used to read as "the filter
        # matched no NIC on any node".
        from cvs.lib import globals as cvs_globals

        cvs_globals.error_list = []
        hosts = ['A', 'B', 'C', 'D']
        probes = {'A': self.PROBE, 'B': self.PROBE, 'C': self.OTHER_PROBE, 'D': self.OTHER_PROBE}
        mapping = {node: {'card0': {'PCI Bus': '0001:01:00.0'}} for node in hosts}
        orch = _orch(probes)
        orch.hosts = hosts
        settings = {**SETTINGS, **TestAFilterIsIntentNotAFault.SETTINGS, 'nic_filter': '^rdma'}
        with (
            patch.object(nic_bandwidth.rocm_plib, 'get_gpu_pcie_bus_dict', return_value=mapping),
            patch.object(nic_bandwidth.nic_table, 'query_nic_table', return_value=({}, {}, {})),
            patch.object(nic_bandwidth, '_dmesg_window', return_value=(None, [], {})),
            patch.object(nic_bandwidth, '_write_topology_json'),
        ):
            try:
                nic_bandwidth.test_nic_bandwidth(orch, settings, {}, {})
                failure = ''
            except pytest.fail.Exception as exc:
                failure = str(exc)
        self.assertNotIn('matched no NIC on any node', failure, 'the filter did match on A and B')
        self.assertIn(nic_inventory.EXCLUDED_NOT_IN_TB_TABLE, failure, 'the real reason must be named instead')


class TestACleanlyReadLogIsNotCalledUnread(unittest.TestCase):
    """What the collection saw decides, not a probe run afterwards. A second
    probe could only speak for hosts the collection already covers, and it
    read a timeout or a transient reset as "the host is gone" -- failing
    nodes whose logs had in fact been collected and scanned clean."""

    def _run(self, incomplete, scan_result=None):
        from types import SimpleNamespace

        from cvs.lib import globals as cvs_globals

        cvs_globals.error_list = []
        inv = {n: [{'nic': 'n0', 'index': 0, 'gpu': 0}] for n in ('A', 'B')}
        orch = MagicMock()
        orch.hosts = ['A', 'B']
        window = MagicMock()
        window.close_and_scan.return_value = scan_result or {}
        window.handle = SimpleNamespace(incomplete=dict(incomplete))
        matrix = {('A', 'n0'): {('B', 'n0'): 100.0}, ('B', 'n0'): {('A', 'n0'): 100.0}}
        with (
            patch.object(nic_bandwidth, '_collect_inventory', return_value=(inv, {}, {}, 1, {'A', 'B'}, set(), False)),
            patch.object(nic_bandwidth, '_dmesg_window', return_value=(window, ['A', 'B'], {})),
            patch.object(nic_bandwidth.nic_runner, 'run_matrix', return_value=(matrix, [1], [])),
            patch.object(nic_bandwidth, '_write_topology_json'),
        ):
            try:
                nic_bandwidth.test_nic_bandwidth(orch, TestAFilterIsIntentNotAFault.SETTINGS, {}, {})
                return ''
            except pytest.fail.Exception as exc:
                return str(exc)

    def test_a_host_whose_log_was_read_is_not_failed(self):
        self.assertEqual(self._run({}), '', 'both logs were read and were clean')

    def test_a_host_whose_read_was_cut_short_is_failed_with_that_reason(self):
        failure = self._run({'A': 'reading the kernel log timed out, so only part of it was scanned'})
        self.assertIn('A was not checked for kernel errors', failure)
        self.assertIn('timed out', failure)
        self.assertNotIn('B was not checked', failure)

    def test_no_second_probe_is_run_after_the_measurement(self):
        # It could only speak for hosts the collection already covers.
        with patch.object(nic_bandwidth, '_dmesg_probe') as probe:
            self._run({})
        self.assertEqual(probe.call_count, 0, 'the window is opened via _dmesg_window, which is patched here')


class TestAHeterogeneousClusterScopedByFilter(unittest.TestCase):
    """The whole point of nic_filter on a cluster whose nodes name NICs
    differently. The table is queried under the same filter, so an excluded
    node lists nothing -- which must not be read as a failed discovery."""

    MLX = '\n'.join(
        [
            'CVSNIC|mlx5_0|0001:44:00.0|1|1: ACTIVE|400 Gb/sec (4X NDR)',
            'CVSNIC|mgmt0|0000:04:00.0|1|1: ACTIVE|25 Gb/sec (1X EDR)',
        ]
    )
    IONIC = '\n'.join(
        [
            'CVSNIC|ionic_0|0001:44:00.0|1|1: ACTIVE|400 Gb/sec (4X NDR)',
            'CVSNIC|mgmt0|0000:04:00.0|1|1: ACTIVE|25 Gb/sec (1X EDR)',
        ]
    )
    SETTINGS = {
        'tb_binary': 'tb',
        'use_sudo': False,
        'transferbench_env': {},
        'nic_filter': '^mlx5_',
        'flag_below_pct_of_median': 90,
        'coverage': 'full',
        'traffic_class': 0,
        'message_size': '64M',
        'queue_pairs': 4,
    }

    def _table(self, _orch_arg, _binary, nic_filter=None, **_kwargs):
        # TransferBench under TB_NIC_FILTER='^mlx5_' lists rows on A and B and
        # nothing on C, which it reports as a missing table.
        rows = {host: [{'nic': 'mlx5_0', 'index': 0, 'closest_gpus': [0]}] for host in ('A', 'B')}
        return rows, {}, {'C': 'TransferBench reported no NIC table'}

    def _collect(self):
        probes = {'A': self.MLX, 'B': self.MLX, 'C': self.IONIC}
        mapping = {host: {'card0': {'PCI Bus': '0001:01:00.0'}} for host in probes}
        orch = _orch(probes)
        orch.hosts = sorted(probes)
        with (
            patch.object(nic_bandwidth.rocm_plib, 'get_gpu_pcie_bus_dict', return_value=mapping),
            patch.object(nic_bandwidth.nic_table, 'query_nic_table', side_effect=self._table),
        ):
            return orch, nic_bandwidth._collect_inventory(orch, self.SETTINGS)

    def test_the_excluded_node_is_not_recorded_as_a_discovery_failure(self):
        _orch_obj, result = self._collect()
        self.assertEqual(result.out_of_scope, {'C'})
        self.assertNotIn('C', result.failures, 'an empty table is expected for a node the filter excludes')

    def test_the_run_passes_with_the_matching_nodes(self):
        # Documented behaviour: "A node with no matching NIC is left out of
        # the run rather than failed."
        from cvs.lib import globals as cvs_globals

        cvs_globals.error_list = []
        orch, _result = self._collect()
        matrix = {('A', 'mlx5_0'): {('B', 'mlx5_0'): 100.0}, ('B', 'mlx5_0'): {('A', 'mlx5_0'): 100.0}}
        mapping = {host: {'card0': {'PCI Bus': '0001:01:00.0'}} for host in ('A', 'B', 'C')}
        with (
            patch.object(nic_bandwidth.rocm_plib, 'get_gpu_pcie_bus_dict', return_value=mapping),
            patch.object(nic_bandwidth.nic_table, 'query_nic_table', side_effect=self._table),
            patch.object(nic_bandwidth, '_dmesg_window', return_value=(None, [], {})),
            patch.object(nic_bandwidth.nic_runner, 'run_matrix', return_value=(matrix, [1, 2], [])),
            patch.object(nic_bandwidth, '_write_topology_json'),
        ):
            try:
                nic_bandwidth.test_nic_bandwidth(orch, self.SETTINGS, {}, {})
                failure = ''
            except pytest.fail.Exception as exc:
                failure = str(exc)
        self.assertEqual(failure, '', 'node C is out of scope, not broken')

    def test_a_real_table_failure_on_an_in_scope_node_still_fails(self):
        probes = {'A': self.MLX, 'B': self.MLX}
        mapping = {host: {'card0': {'PCI Bus': '0001:01:00.0'}} for host in probes}
        orch = _orch(probes)
        with (
            patch.object(nic_bandwidth.rocm_plib, 'get_gpu_pcie_bus_dict', return_value=mapping),
            patch.object(
                nic_bandwidth.nic_table, 'query_nic_table', return_value=({}, {}, {'B': 'TransferBench exited 127'})
            ),
        ):
            result = nic_bandwidth._collect_inventory(orch, self.SETTINGS)
        self.assertIn('B', result.failures, 'B matches the filter, so its missing table is a real failure')


class TestAnUnmeasuredNodeNamesTheRun(unittest.TestCase):
    """A host in the inventory had addressable NICs, so its own NIC
    exclusions explain nothing -- and on real hardware they always include
    the management NIC, which would blame a front-end NIC for a crashed run."""

    def _run(self, problems):
        from cvs.lib import globals as cvs_globals

        cvs_globals.error_list = []
        inv = {host: [{'nic': 'mlx5_0', 'index': 0, 'gpu': 0}] for host in ('A', 'B')}
        excluded = {host: [{'nic': 'mgmt0', 'reason': nic_inventory.EXCLUDED_NO_LOCAL_GPU}] for host in ('A', 'B')}
        orch = MagicMock()
        orch.hosts = ['A', 'B']
        with (
            patch.object(
                nic_bandwidth, '_collect_inventory', return_value=(inv, excluded, {}, 1, {'A', 'B'}, set(), False)
            ),
            patch.object(nic_bandwidth, '_dmesg_window', return_value=(None, [], {})),
            patch.object(nic_bandwidth.nic_runner, 'run_matrix', return_value=({}, [1, 2], problems)),
            patch.object(nic_bandwidth, '_write_topology_json'),
        ):
            try:
                nic_bandwidth.test_nic_bandwidth(orch, TestAFilterIsIntentNotAFault.SETTINGS, {}, {})
            except pytest.fail.Exception as exc:
                return str(exc)
        return ''

    def test_a_crashed_run_is_named_instead_of_the_management_nic(self):
        failure = self._run(['TransferBench exited 134 on rank 0'])
        self.assertIn('A was not measured: TransferBench exited 134 on rank 0', failure)
        self.assertNotIn(nic_inventory.EXCLUDED_NO_LOCAL_GPU, failure, 'the management NIC did not cause the crash')

    def test_with_nothing_known_it_says_so_rather_than_inventing_a_cause(self):
        failure = self._run([])
        self.assertIn('was not measured: it contributed no measurable NIC pair', failure)
        self.assertNotIn(nic_inventory.EXCLUDED_NO_LOCAL_GPU, failure)


class TestPublicationSurvivesAnUnexpectedError(unittest.TestCase):
    """The deck and topology.json are the only record of which nodes went
    untested. An error the suite did not anticipate must not take that with
    it, and must not be replaced by a failure in the recording itself."""

    SETTINGS = TestAFilterIsIntentNotAFault.SETTINGS

    def _run(self, run_matrix_side_effect=None, scan_side_effect=None):
        from cvs.lib import globals as cvs_globals

        cvs_globals.error_list = []
        store = {}
        inv = {host: [{'nic': 'n0', 'index': 0, 'gpu': 0}] for host in ('A', 'B')}
        orch = MagicMock()
        orch.hosts = ['A', 'B']
        window = MagicMock()
        if scan_side_effect:
            window.close_and_scan.side_effect = scan_side_effect
        else:
            window.close_and_scan.return_value = {}
        matrix = {('A', 'n0'): {('B', 'n0'): 100.0}, ('B', 'n0'): {('A', 'n0'): 100.0}}
        run_matrix = (
            {'side_effect': run_matrix_side_effect}
            if run_matrix_side_effect
            else {'return_value': (matrix, [1, 2], [])}
        )
        with (
            patch.object(nic_bandwidth, '_collect_inventory', return_value=(inv, {}, {}, 1, {'A', 'B'}, set(), False)),
            patch.object(nic_bandwidth, '_dmesg_window', return_value=(window, ['A', 'B'], {})),
            patch.object(nic_bandwidth, '_dmesg_probe', return_value=(['A', 'B'], [], [])),
            patch.object(nic_bandwidth.nic_runner, 'run_matrix', **run_matrix),
            patch.object(nic_bandwidth, '_write_topology_json'),
        ):
            try:
                nic_bandwidth.test_nic_bandwidth(orch, self.SETTINGS, {}, store)
                raised = None
            except pytest.fail.Exception:
                raised = 'fail'
            except RuntimeError as exc:
                raised = str(exc)
        return raised, store

    def test_an_unexpected_error_still_leaves_a_record(self):
        raised, store = self._run(run_matrix_side_effect=RuntimeError('ssh transport died'))
        self.assertEqual(raised, 'ssh transport died', 'the original error must still reach the user')
        self.assertEqual(sorted(store['groups'][nic_reporting.GROUP]['nodes']), ['A', 'B'])

    def test_a_failing_kernel_scan_does_not_replace_the_real_error(self):
        raised, _store = self._run(
            run_matrix_side_effect=RuntimeError('ssh transport died'),
            scan_side_effect=RuntimeError('dmesg blew up'),
        )
        self.assertEqual(raised, 'ssh transport died', 'the scan failure must not mask the cause')

    def test_a_failing_kernel_scan_alone_is_reported_not_raised(self):
        raised, store = self._run(scan_side_effect=RuntimeError('dmesg blew up'))
        self.assertEqual(raised, 'fail')
        self.assertTrue(store['groups'][nic_reporting.GROUP]['nodes'])


class TestOneFaultIsReportedOnce(unittest.TestCase):
    def test_a_host_that_died_mid_run_is_not_also_failed_for_not_measuring(self):
        from cvs.lib import globals as cvs_globals

        cvs_globals.error_list = []
        inv = {host: [{'nic': 'n0', 'index': 0, 'gpu': 0}] for host in ('A', 'B', 'C')}
        orch = MagicMock()
        orch.hosts = ['A', 'B', 'C']
        from types import SimpleNamespace

        window = MagicMock()
        window.close_and_scan.return_value = {}
        # C died during the measurement: its kernel-log read came back
        # unreachable, which is how the collection reports it.
        window.handle = SimpleNamespace(incomplete={'C': nic_bandwidth.KERNEL_LOG_HOST_GONE})
        matrix = {('A', 'n0'): {('B', 'n0'): 100.0}, ('B', 'n0'): {('A', 'n0'): 100.0}}
        with (
            patch.object(
                nic_bandwidth, '_collect_inventory', return_value=(inv, {}, {}, 1, {'A', 'B', 'C'}, set(), False)
            ),
            patch.object(nic_bandwidth, '_dmesg_window', return_value=(window, ['A', 'B', 'C'], {})),
            patch.object(nic_bandwidth.nic_runner, 'run_matrix', return_value=(matrix, [1, 2], [])),
            patch.object(nic_bandwidth, '_write_topology_json'),
        ):
            try:
                nic_bandwidth.test_nic_bandwidth(orch, TestAFilterIsIntentNotAFault.SETTINGS, {}, {})
                failure = ''
            except pytest.fail.Exception as exc:
                failure = str(exc)
        self.assertIn(nic_bandwidth.KERNEL_LOG_HOST_GONE, failure)
        self.assertNotIn('C was not measured', failure, 'one fault must not be reported as two')


class TestOutOfScopeNodesStandOnTheirOwnParameter(unittest.TestCase):
    def test_record_results_records_them_without_help_from_excluded_by_node(self):
        from cvs.lib.topology import nic_matrix

        matrix = {('A', 'n0'): {('B', 'n0'): 100.0}}
        store = {}
        nic_reporting.record_results(
            store,
            matrix,
            nic_matrix.flag_outliers(matrix),
            meta={'suite': 'nic_bandwidth'},
            out_of_scope={'C'},
        )
        nodes = store['groups'][nic_reporting.GROUP]['nodes']
        self.assertIn('C', nodes, 'the docstring promises these nodes a record')
        self.assertEqual(nodes['C']['status'], 'na')


class TestADegradedDiagnosticNeverCostsTheRun(unittest.TestCase):
    """Everything after the measurement only refines a report. None of it may
    turn a complete, healthy matrix into a cluster-wide failure."""

    SETTINGS = TestAFilterIsIntentNotAFault.SETTINGS
    MATRIX = {('A', 'n0'): {('B', 'n0'): 100.0}, ('B', 'n0'): {('A', 'n0'): 100.0}}

    def _run(self, *, window=None, probe=None, write=None, dmesg_window=None):
        from cvs.lib import globals as cvs_globals

        cvs_globals.error_list = []
        store, doc = {}, {}
        inv = {host: [{'nic': 'n0', 'index': 0, 'gpu': 0}] for host in ('A', 'B')}
        orch = MagicMock()
        orch.hosts = ['A', 'B']
        win = MagicMock()
        if window:
            win.close_and_scan.side_effect = window
        else:
            win.close_and_scan.return_value = {}
        window_patch = {'side_effect': dmesg_window} if dmesg_window else {'return_value': (win, ['A', 'B'], {})}
        with (
            patch.object(nic_bandwidth, '_collect_inventory', return_value=(inv, {}, {}, 1, {'A', 'B'}, set(), False)),
            patch.object(nic_bandwidth, '_dmesg_window', **window_patch),
            patch.object(
                nic_bandwidth,
                '_dmesg_probe',
                **({'side_effect': probe} if probe else {'return_value': (['A', 'B'], [], [])}),
            ),
            patch.object(nic_bandwidth.nic_runner, 'run_matrix', return_value=(self.MATRIX, [1, 2], [])),
            patch.object(
                nic_bandwidth,
                '_write_topology_json',
                **({'side_effect': write} if write else {'side_effect': lambda d: doc.update(d)}),
            ),
        ):
            try:
                nic_bandwidth.test_nic_bandwidth(orch, self.SETTINGS, {}, store)
                outcome = 'pass'
            except pytest.fail.Exception as exc:
                outcome = f'fail: {exc}'
            except RuntimeError as exc:
                outcome = f'raised: {exc}'
        return outcome, store.get('groups', {}).get(nic_reporting.GROUP, {}).get('nodes', {}), doc

    def test_a_failing_re_probe_does_not_fail_a_healthy_cluster(self):
        # It runs in a finally and does another remote round. Escaping, it
        # replaced the run's outcome and rewrote the deck as a total failure.
        outcome, nodes, doc = self._run(probe=RuntimeError('ssh channel closed'))
        self.assertEqual(outcome, 'pass')
        self.assertEqual({record['status'] for record in nodes.values()}, {'pass'})
        self.assertEqual(doc['median_gbps'], 100.0, 'the measured matrix must survive')

    def test_a_failing_artefact_write_keeps_the_deck_records(self):
        # Two independent outputs: a read-only run directory costs the file,
        # not the verdict the deck already holds.
        outcome, nodes, _doc = self._run(write=OSError('read-only file system'))
        self.assertIn('topology.json could not be written', outcome)
        self.assertEqual({record['status'] for record in nodes.values()}, {'pass'})
        self.assertNotIn('the measurement did not complete', str(nodes))

    def test_a_failing_kernel_log_setup_still_publishes(self):
        # It runs remote commands before the measurement; an error there used
        # to leave a traceback and no record at all.
        outcome, nodes, _doc = self._run(dmesg_window=RuntimeError('orchestrator died'))
        self.assertEqual(outcome, 'raised: orchestrator died', 'the real error must still reach the user')
        self.assertEqual(sorted(nodes), ['A', 'B'], 'the nodes must still be named')


class TestAGoodRecordIsNeverOverwritten(unittest.TestCase):
    """The fallback publish exists for a run that died before recording. It
    must not fire for one that recorded fine and then tripped on the
    artefact: record_group merges, so it would replace a measured cluster
    with all-failed records and blank heatmaps."""

    SETTINGS = TestAFilterIsIntentNotAFault.SETTINGS
    MATRIX = {('A', 'n0'): {('B', 'n0'): 100.0}, ('B', 'n0'): {('A', 'n0'): 100.0}}

    def _run(self, write_error):
        from cvs.lib import globals as cvs_globals

        cvs_globals.error_list = []
        store = {}
        inv = {host: [{'nic': 'n0', 'index': 0, 'gpu': 0}] for host in ('A', 'B')}
        orch = MagicMock()
        orch.hosts = ['A', 'B']
        window = MagicMock()
        window.close_and_scan.return_value = {}
        with (
            patch.object(nic_bandwidth, '_collect_inventory', return_value=(inv, {}, {}, 1, {'A', 'B'}, set(), False)),
            patch.object(nic_bandwidth, '_dmesg_window', return_value=(window, ['A', 'B'], {})),
            patch.object(nic_bandwidth, '_dmesg_probe', return_value=(['A', 'B'], [], [])),
            patch.object(nic_bandwidth.nic_runner, 'run_matrix', return_value=(self.MATRIX, [1, 2], [])),
            patch.object(nic_bandwidth, '_write_topology_json', side_effect=write_error),
        ):
            try:
                nic_bandwidth.test_nic_bandwidth(orch, self.SETTINGS, {}, store)
                outcome = 'pass'
            except pytest.fail.Exception as exc:
                outcome = f'fail: {exc}'
            except RuntimeError as exc:
                outcome = f'raised: {exc}'
        return outcome, store['groups'][nic_reporting.GROUP]['nodes']

    def test_an_unexpected_artefact_error_does_not_rewrite_the_records(self):
        # OSError is handled inside _publish; anything else used to leave the
        # flag unset and let the fallback republish with flags={}.
        _outcome, nodes = self._run(RuntimeError('run layout is gone'))
        self.assertEqual({record['status'] for record in nodes.values()}, {'pass'})
        self.assertNotIn('the measurement did not complete', str(nodes))

    def test_the_measured_bandwidth_survives_in_the_heatmap(self):
        # The republish passed flags={}, so every cell was recomputed as a
        # percentage of a median that no longer existed and came out blank.
        # The statuses looked fine, which is what made it hard to see.
        _outcome, nodes = self._run(RuntimeError('run layout is gone'))
        values = [value for record in nodes.values() for row in record['heatmaps'][0]['values'] for value in row]
        self.assertTrue(values, 'the heatmaps must still hold cells')
        self.assertNotIn(None, values, f'a measured cell was blanked: {values}')

    def test_a_handled_artefact_error_still_fails_the_run_but_keeps_records(self):
        outcome, nodes = self._run(OSError('read-only file system'))
        self.assertIn('could not be written', outcome)
        self.assertEqual({record['status'] for record in nodes.values()}, {'pass'})


class TestTheFilterIsNotQuotedBackAsAFault(unittest.TestCase):
    def test_a_node_dropped_by_the_table_is_not_blamed_on_nic_filter(self):
        # The filter kept this node's NICs; the table then dropped them. The
        # exemption two lines above treats the filter as intent, so repeating
        # it here as a reason contradicts it.
        from cvs.lib import globals as cvs_globals

        cvs_globals.error_list = []
        excluded = {
            'C': [
                {'nic': 'mlx1', 'reason': nic_inventory.EXCLUDED_BY_FILTER},
                {'nic': 'mlx0', 'reason': nic_inventory.EXCLUDED_NOT_IN_TB_TABLE},
            ]
        }
        inv = {host: [{'nic': 'mlx0', 'index': 0, 'gpu': 0}] for host in ('A', 'B')}
        orch = MagicMock()
        orch.hosts = ['A', 'B', 'C']
        with (
            patch.object(
                nic_bandwidth,
                '_collect_inventory',
                return_value=(inv, excluded, {}, 1, {'A', 'B', 'C'}, set(), False),
            ),
            patch.object(nic_bandwidth, '_dmesg_window', return_value=(None, [], {})),
            patch.object(
                nic_bandwidth.nic_runner,
                'run_matrix',
                return_value=({('A', 'mlx0'): {('B', 'mlx0'): 100.0}, ('B', 'mlx0'): {('A', 'mlx0'): 100.0}}, [1], []),
            ),
            patch.object(nic_bandwidth, '_write_topology_json'),
        ):
            try:
                nic_bandwidth.test_nic_bandwidth(orch, TestAFilterIsIntentNotAFault.SETTINGS, {}, {})
                failure = ''
            except pytest.fail.Exception as exc:
                failure = str(exc)
        self.assertIn(nic_inventory.EXCLUDED_NOT_IN_TB_TABLE, failure, 'the real reason must be named')
        self.assertNotIn(nic_inventory.EXCLUDED_BY_FILTER, failure, 'the filter did its job here')


class TestNothingInTheGuardCanMaskTheRealError(unittest.TestCase):
    """The guard runs in a finally. Every statement in it -- the salvage
    bookkeeping as much as the two writes -- can replace the error that
    brought the run there, which is the one the user needs.

    The matrix has to be non-empty to reach that bookkeeping at all, so the
    original failure here is the deck write itself: the one thing that can
    fail after a successful measurement and before the guard is disarmed.
    """

    MATRIX = {('A', 'n0'): {('B', 'n0'): 100.0}, ('B', 'n0'): {('A', 'n0'): 100.0}}

    def _run(self, secondary, owner=None):
        from contextlib import ExitStack

        from cvs.lib import globals as cvs_globals

        cvs_globals.error_list = []
        inv = {host: [{'nic': 'n0', 'index': 0, 'gpu': 0}] for host in ('A', 'B')}
        orch = MagicMock()
        orch.hosts = ['A', 'B']
        patchers = [
            patch.object(nic_bandwidth, '_collect_inventory', return_value=(inv, {}, {}, 1, {'A', 'B'}, set(), False)),
            patch.object(nic_bandwidth, '_dmesg_window', return_value=(None, [], {})),
            patch.object(nic_bandwidth.nic_runner, 'run_matrix', return_value=(self.MATRIX, [1, 2], [])),
            patch.object(nic_bandwidth, '_write_topology_json'),
            # The original error: a successful measurement whose deck write
            # fails, which is what leaves the guard armed with real results.
            patch.object(nic_bandwidth, '_record_deck', side_effect=RuntimeError('deck write died')),
        ]
        if secondary:
            patchers.append(patch.object(owner or nic_bandwidth, secondary, side_effect=ValueError('secondary')))
        with ExitStack() as stack:
            for patcher in patchers:
                stack.enter_context(patcher)
            try:
                nic_bandwidth.test_nic_bandwidth(orch, TestAFilterIsIntentNotAFault.SETTINGS, {}, {})
            except Exception as exc:  # noqa: BLE001 - what surfaces is the point
                return f'{type(exc).__name__}: {exc}'
        return ''

    def test_the_original_error_surfaces_when_nothing_else_fails(self):
        self.assertIn('deck write died', self._run(None))

    def test_a_failing_salvage_flag_computation_does_not_replace_it(self):
        # flag_outliers runs twice: once on the main path, once in the guard
        # to salvage the measured results. Only the second may fail here --
        # a failure on the first would be the original error, not a mask.
        from contextlib import ExitStack

        from cvs.lib import globals as cvs_globals

        real = nic_bandwidth.nic_matrix.flag_outliers
        calls = []

        def once_then_raise(matrix, *args, **kwargs):
            calls.append(1)
            if len(calls) > 1:
                raise ValueError('secondary')
            return real(matrix, *args, **kwargs)

        cvs_globals.error_list = []
        inv = {host: [{'nic': 'n0', 'index': 0, 'gpu': 0}] for host in ('A', 'B')}
        orch = MagicMock()
        orch.hosts = ['A', 'B']
        with ExitStack() as stack:
            for patcher in (
                patch.object(
                    nic_bandwidth, '_collect_inventory', return_value=(inv, {}, {}, 1, {'A', 'B'}, set(), False)
                ),
                patch.object(nic_bandwidth, '_dmesg_window', return_value=(None, [], {})),
                patch.object(nic_bandwidth.nic_runner, 'run_matrix', return_value=(self.MATRIX, [1, 2], [])),
                patch.object(nic_bandwidth, '_write_topology_json'),
                patch.object(nic_bandwidth, '_record_deck', side_effect=RuntimeError('deck write died')),
                patch.object(nic_bandwidth.nic_matrix, 'flag_outliers', side_effect=once_then_raise),
            ):
                stack.enter_context(patcher)
            with self.assertRaises(RuntimeError) as caught:
                nic_bandwidth.test_nic_bandwidth(orch, TestAFilterIsIntentNotAFault.SETTINGS, {}, {})
        self.assertIn('deck write died', str(caught.exception))
        self.assertEqual(len(calls), 2, 'the guard must have attempted the salvage')

    def test_a_failing_artefact_write_does_not_replace_it(self):
        self.assertIn('deck write died', self._run('_write_artefact'))


class TestASingleSurvivingNodeStillReports(unittest.TestCase):
    """nic_filter matching on one node and excluding every peer leaves no
    failure and no measurement. Skipping without recording loses the only
    account of what discovery found."""

    def test_the_exclusions_are_published_before_the_skip(self):
        from cvs.lib import globals as cvs_globals

        cvs_globals.error_list = []
        store = {}
        inv = {'A': [{'nic': 'rdma0', 'index': 0, 'gpu': 0}]}
        excluded = {'B': [{'nic': 'mlx0', 'reason': nic_inventory.EXCLUDED_BY_FILTER}]}
        orch = MagicMock()
        orch.hosts = ['A', 'B']
        with (
            patch.object(
                nic_bandwidth,
                '_collect_inventory',
                return_value=(inv, excluded, {}, 1, {'A', 'B'}, {'B'}, False),
            ),
            patch.object(nic_bandwidth, '_write_topology_json') as artefact,
        ):
            with self.assertRaises(pytest.skip.Exception) as caught:
                nic_bandwidth.test_nic_bandwidth(orch, TestAFilterIsIntentNotAFault.SETTINGS, {}, store)
        self.assertIn('nic_filter', str(caught.exception), 'the skip must say why there are too few peers')
        nodes = store['groups'][nic_reporting.GROUP]['nodes']
        self.assertIn('B', nodes, 'the excluded peer must still be recorded')
        self.assertEqual(nodes['B']['status'], 'na')
        artefact.assert_called_once()

    def test_an_unwritable_artefact_fails_rather_than_skipping(self):
        # fail_test only records; without folding that into the guard the
        # run reports SKIPPED over a recorded failure and leaves the entry
        # in the shared error list for the next test to trip over.
        from cvs.lib import globals as cvs_globals

        cvs_globals.error_list = []
        inv = {'A': [{'nic': 'rdma0', 'index': 0, 'gpu': 0}]}
        excluded = {'B': [{'nic': 'mlx0', 'reason': nic_inventory.EXCLUDED_BY_FILTER}]}
        orch = MagicMock()
        orch.hosts = ['A', 'B']
        with (
            patch.object(
                nic_bandwidth, '_collect_inventory', return_value=(inv, excluded, {}, 1, {'A', 'B'}, {'B'}, False)
            ),
            patch.object(nic_bandwidth, '_write_topology_json', side_effect=OSError('read-only file system')),
        ):
            with self.assertRaises(pytest.fail.Exception) as caught:
                nic_bandwidth.test_nic_bandwidth(orch, TestAFilterIsIntentNotAFault.SETTINGS, {}, {})
        # The contract is that the recorded failure becomes the verdict --
        # update_test_result raises on it rather than leaving it for the
        # next test, which is what a SKIP here would have done.
        self.assertIn('could not be written', str(caught.exception))

    def test_a_cluster_with_nothing_discovered_still_just_skips(self):
        from cvs.lib import globals as cvs_globals

        cvs_globals.error_list = []
        store = {}
        orch = MagicMock()
        orch.hosts = ['A', 'B']
        with (
            patch.object(nic_bandwidth, '_collect_inventory', return_value=({}, {}, {}, 1, set(), set(), False)),
            patch.object(nic_bandwidth, '_write_topology_json') as artefact,
        ):
            with self.assertRaises(pytest.skip.Exception):
                nic_bandwidth.test_nic_bandwidth(orch, TestAFilterIsIntentNotAFault.SETTINGS, {}, store)
        self.assertEqual(store, {}, 'nothing was discovered, so there is nothing to record')
        artefact.assert_not_called()


# Taken from the repo's own real capture rather than written from memory: an
# invented line had the facility/level and the timestamp the wrong way round,
# which let the whole suite pass green while the production check matched no
# genuine dmesg output at all.
DMESG_LINE = CE_LINES[0]


class TestAnIncompleteKernelReadIsNotAPass(unittest.TestCase):
    """The scanner returns matched lines only. A read cut short looks exactly
    like a clean log, so the handle that carried it is the only place the
    truth exists."""

    def _handle(self, out_dict):
        orch = MagicMock()
        orch.exec_on_host.return_value = out_dict
        handle = nic_bandwidth._HostSubsetHandle(orch, sorted(out_dict))
        handle.exec('sudo dmesg --time-format iso -x | grep -v x')
        return handle.incomplete

    def test_an_empty_read_is_recorded_as_incomplete(self):
        incomplete = self._handle({'A': DMESG_LINE, 'B': ''})
        self.assertNotIn('A', incomplete)
        self.assertIn('B', incomplete)
        self.assertIn('was not read', incomplete['B'])

    def test_an_unreachable_read_is_recorded_with_that_reason(self):
        incomplete = self._handle({'A': nic_bandwidth.UNREACHABLE_ABORT})
        self.assertEqual(incomplete['A'], nic_bandwidth.KERNEL_LOG_HOST_GONE)

    def test_a_sudo_or_dmesg_diagnostic_is_not_mistaken_for_a_log(self):
        # The parallel layer folds stderr into the same string, so these
        # arrive as ordinary non-empty text with no abort marker. Checking
        # only for emptiness let the host pass as validated.
        for text in (
            'sudo: a password is required',
            'sudo: no tty present and no askpass program specified',
            'dmesg: read kernel buffer failed: Operation not permitted',
        ):
            with self.subTest(text=text):
                incomplete = self._handle({'A': text})
                self.assertIn('A', incomplete, f'{text!r} is not a kernel log')
                self.assertIn(text, incomplete['A'], 'the diagnostic must be quoted back')

    def test_a_real_kernel_log_line_counts_as_read(self):
        self.assertEqual(self._handle({'A': DMESG_LINE}), {})

    def test_the_whole_real_capture_counts_as_read(self):
        # The collector runs `dmesg --time-format iso -x`, which prints the
        # decoded facility and level before the timestamp. A check anchored
        # to the start of the line matches none of this, and would fail every
        # host on every healthy run.
        self.assertEqual(self._handle({'A': '\n'.join(CE_LINES)}), {})

    def test_output_without_the_x_prefix_also_counts(self):
        plain = '2026-10-15T06:24:34,073039+00:00 mce: [Hardware Error]: logged'
        self.assertEqual(self._handle({'A': plain}), {})

    def test_a_non_dmesg_command_is_not_judged(self):
        orch = MagicMock()
        orch.exec_on_host.return_value = {'A': ''}
        handle = nic_bandwidth._HostSubsetHandle(orch, ['A'])
        handle.exec('date +"%a %b %e %H:%M:%S"')
        self.assertEqual(handle.incomplete, {}, 'only the kernel-log read is judged here')


class TestATimedOutKernelReadIsIncomplete(unittest.TestCase):
    """A timeout keeps whatever arrived and appends its own marker, so the
    output is neither empty nor marked unreachable -- it just stops part-way
    through the log, and the scan that follows sees a truncated buffer."""

    def _incomplete(self, out_dict):
        orch = MagicMock()
        orch.exec_on_host.return_value = out_dict
        handle = nic_bandwidth._HostSubsetHandle(orch, sorted(out_dict))
        handle.exec('sudo dmesg --time-format iso -x | grep -v x')
        return handle.incomplete

    def test_a_timed_out_read_is_flagged(self):
        incomplete = self._incomplete({'slow': f'{DMESG_LINE}\n{nic_bandwidth.TIMEOUT_ABORT}: slow'})
        self.assertIn('slow', incomplete)
        self.assertIn('timed out', incomplete['slow'])

    def test_each_cause_keeps_its_own_wording(self):
        incomplete = self._incomplete(
            {
                'ok': DMESG_LINE,
                'gone': nic_bandwidth.UNREACHABLE_ABORT,
                'slow': f'{DMESG_LINE}\n{nic_bandwidth.TIMEOUT_ABORT}: slow',
                'empty': '',
            }
        )
        self.assertNotIn('ok', incomplete)
        self.assertEqual(incomplete['gone'], nic_bandwidth.KERNEL_LOG_HOST_GONE)
        self.assertIn('timed out', incomplete['slow'])
        self.assertIn('was not read', incomplete['empty'])


class TestTheArtefactCountsWhatWasMeasured(unittest.TestCase):
    """run_matrix returns the pairs it planned even when nothing ran, so a
    count taken from the plan contradicts the empty matrix beside it."""

    SETTINGS = TestAFilterIsIntentNotAFault.SETTINGS

    def _doc(self, matrix, problems):
        from cvs.lib import globals as cvs_globals

        cvs_globals.error_list = []
        captured = {}
        inv = {host: [{'nic': 'n0', 'index': 0, 'gpu': 0}] for host in ('A', 'B')}
        orch = MagicMock()
        orch.hosts = ['A', 'B']
        with (
            patch.object(nic_bandwidth, '_collect_inventory', return_value=(inv, {}, {}, 1, {'A', 'B'}, set(), False)),
            patch.object(nic_bandwidth, '_dmesg_window', return_value=(None, [], {})),
            patch.object(nic_bandwidth.nic_runner, 'run_matrix', return_value=(matrix, [1] * 128, problems)),
            patch.object(nic_bandwidth, '_write_topology_json', side_effect=lambda d: captured.update(d)),
        ):
            try:
                nic_bandwidth.test_nic_bandwidth(orch, self.SETTINGS, {}, {})
            except pytest.fail.Exception:
                pass
        return captured

    def test_a_failed_run_reports_zero_measured(self):
        doc = self._doc({}, ['staging incomplete, no measurement attempted'])
        self.assertEqual(doc['matrix'], [])
        self.assertEqual(doc['meta']['pairs_measured'], 0, 'nothing ran, so nothing was measured')
        self.assertEqual(doc['meta']['pairs_planned'], 128, 'the plan is still worth reporting')

    def test_a_good_run_counts_the_cells_it_has(self):
        matrix = {('A', 'n0'): {('B', 'n0'): 100.0}, ('B', 'n0'): {('A', 'n0'): 99.0}}
        doc = self._doc(matrix, [])
        self.assertEqual(doc['meta']['pairs_measured'], len(doc['matrix']))


class TestTheKernelReasonSurvivesAFailedMeasurement(unittest.TestCase):
    """The window works out exactly why each host could not be scanned. If
    that only reaches the record on the happy path, an exception out of the
    measurement replaces it with the salvage path's generic wording -- losing
    the diagnosis the whole path exists to produce."""

    def _run(self, run_matrix_effect):
        from types import SimpleNamespace

        from cvs.lib import globals as cvs_globals

        cvs_globals.error_list = []
        store = {}
        inv = {host: [{'nic': 'n0', 'index': 0, 'gpu': 0}] for host in ('A', 'B')}
        orch = MagicMock()
        orch.hosts = ['A', 'B']
        window = MagicMock()
        window.close_and_scan.return_value = {}
        window.handle = SimpleNamespace(incomplete={'A': nic_bandwidth.KERNEL_LOG_HOST_GONE})
        with (
            patch.object(nic_bandwidth, '_collect_inventory', return_value=(inv, {}, {}, 1, {'A', 'B'}, set(), False)),
            patch.object(
                nic_bandwidth,
                '_dmesg_window',
                return_value=(window, ['A', 'B'], {'B': nic_bandwidth.KERNEL_LOG_NEEDS_SUDO}),
            ),
            patch.object(nic_bandwidth.nic_runner, 'run_matrix', **run_matrix_effect),
            patch.object(nic_bandwidth, '_write_topology_json'),
        ):
            try:
                nic_bandwidth.test_nic_bandwidth(orch, TestAFilterIsIntentNotAFault.SETTINGS, {}, store)
                raised = ''
            except pytest.fail.Exception:
                raised = 'fail'
            except RuntimeError as exc:
                raised = str(exc)
        return raised, store['groups'][nic_reporting.GROUP]['nodes']

    def test_an_unexpected_error_keeps_each_hosts_own_reason(self):
        raised, nodes = self._run({'side_effect': RuntimeError('ssh transport died')})
        self.assertEqual(raised, 'ssh transport died', 'the real error must still surface')
        self.assertIn(nic_bandwidth.KERNEL_LOG_HOST_GONE, nodes['A']['items_summary'])
        self.assertIn(nic_bandwidth.KERNEL_LOG_NEEDS_SUDO, nodes['B']['items_summary'])
        self.assertNotIn('the measurement did not complete', str(nodes))

    def test_the_normal_path_still_reports_them(self):
        matrix = {('A', 'n0'): {('B', 'n0'): 100.0}, ('B', 'n0'): {('A', 'n0'): 100.0}}
        raised, nodes = self._run({'return_value': (matrix, [1, 2], [])})
        self.assertEqual(raised, 'fail')
        self.assertIn(nic_bandwidth.KERNEL_LOG_HOST_GONE, nodes['A']['items_summary'])


class TestTheProbeCoversWhatTheWindowRuns(unittest.TestCase):
    def test_both_privileged_commands_are_probed(self):
        # The window reads the log and writes a marker to /dev/kmsg. A rule
        # scoped to dmesg alone passes a dmesg-only probe and then errors on
        # every marker write.
        self.assertIn('dmesg', nic_bandwidth.DMESG_PROBE_CMD)
        self.assertIn('tee', nic_bandwidth.DMESG_PROBE_CMD)

    def test_the_probe_is_non_interactive_throughout(self):
        # Stricter than the collector's plain sudo, so a host that passes
        # here cannot fail there for want of a password.
        self.assertEqual(nic_bandwidth.DMESG_PROBE_CMD.count('sudo -n'), 2)
        self.assertNotIn('sudo dmesg', nic_bandwidth.DMESG_PROBE_CMD)

    def test_the_probe_does_not_write_to_the_kernel_log(self):
        self.assertNotIn('/dev/kmsg', nic_bandwidth.DMESG_PROBE_CMD)

    def test_a_refusal_of_either_command_fails_the_probe(self):
        orch = MagicMock()
        for label, status in (('dmesg denied', 1), ('tee denied', 1)):
            orch.exec_on_host.return_value = {'n1': f'{nic_bandwidth.DMESG_PROBE_MARKER}={status}'}
            readable, denied, _gone = nic_bandwidth._dmesg_probe(orch, ['n1'])
            self.assertEqual((readable, denied), ([], ['n1']), label)


if __name__ == '__main__':
    unittest.main()
