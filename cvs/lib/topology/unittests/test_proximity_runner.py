"""Unit tests for the ib_write_lat latency runner.

The orchestrator is mocked throughout; nothing here reaches a cluster. The
perftest output fixtures are built from the regex this suite already reads
real hardware with (``ibperf_lib.lat_result_pattern``) rather than from a
recollection of perftest's table, and one test asserts the two cannot drift.
"""

import shlex
import shutil
import subprocess
import unittest
from unittest.mock import MagicMock

from cvs.lib import ibperf_lib
from cvs.lib.topology import proximity, proximity_runner as runner


def lat_row(t_typical, size=runner.MESSAGE_BYTES):
    """A perftest latency row, in the column order the shared regex reads."""
    return f' {size}       2000          1.95           12.30        {t_typical}        2.20        0.31        3.10        4.00'


def client_log(tag, t_typical=2.10, code=0, row=None):
    body = lat_row(t_typical) if row is None else row
    return f'{runner.LOG_BEGIN}|{tag}\n{body}\n{runner.RC_MARKER}|{tag}|{code}\n{runner.LOG_END}|{tag}\n'


# Two pairs sharing no endpoint, so the scheduler fits both in one round.
PAIRS = [
    {'src': ('n1', 'nic0'), 'dst': ('n2', 'nic0')},
    {'src': ('n1', 'nic1'), 'dst': ('n2', 'nic1')},
]
# Two pairs sharing n1:nic0, so they cannot share a round. Used where a test
# needs the run to make more than one dispatch.
SERIAL_PAIRS = [
    {'src': ('n1', 'nic0'), 'dst': ('n2', 'nic0')},
    {'src': ('n1', 'nic0'), 'dst': ('n2', 'nic1')},
]
# n2 is the client of the first pair and the server of the second, which is
# what a node's role looks like in a real round.
MIXED_PAIRS = [
    {'src': ('n1', 'nic0'), 'dst': ('n2', 'nic0')},
    {'src': ('n2', 'nic1'), 'dst': ('n3', 'nic1')},
]
# Addresses perftest dials for its TCP rendezvous: per node, not per NIC.
# The backend NIC's own address is deliberately not used -- on a routed
# fabric those /31 links carry no host-to-host traffic (found on 10E).
RDV = {'n1': '192.0.2.1', 'n2': '192.0.2.2', 'n3': '192.0.2.3'}
# Per-NIC addresses, still needed by traceroute.
IPV4 = {
    ('n1', 'nic0'): '10.0.0.1',
    ('n1', 'nic1'): '10.0.1.1',
    ('n2', 'nic0'): '10.0.0.2',
    ('n2', 'nic1'): '10.0.1.2',
    ('n3', 'nic1'): '10.0.1.3',
}
GIDS = {
    'n1': {'nic0': '3', 'nic1': '3'},
    'n2': {'nic0': '3', 'nic1': '3'},
    'n3': {'nic0': '3', 'nic1': '3'},
}
BINS = {'n1': '/usr/bin/ib_write_lat', 'n2': '/usr/bin/ib_write_lat', 'n3': '/usr/bin/ib_write_lat'}


def fake_orch(hosts=('n1', 'n2')):
    orch = MagicMock()
    orch.all.reachable_hosts = list(hosts)
    return orch


class TestSharedRegex(unittest.TestCase):
    def test_the_parser_uses_ibperf_s_own_pattern(self):
        # Borrowed, not re-derived: ibperf validates this against hardware.
        values, code = runner.parse_round_output(client_log('cp0', t_typical=2.37), 'cp0')
        self.assertEqual(code, 0)
        self.assertEqual(values['t_typical'], 2.37)
        self.assertEqual(set(values), set(ibperf_lib.LAT_RESULT_KEYS))

    def test_the_signal_column_is_one_ibperf_reports(self):
        self.assertIn(runner.SIGNAL_COLUMN, ibperf_lib.LAT_RESULT_KEYS)


class TestGeneratedCommandParses(unittest.TestCase):
    """The command must be valid shell, which matching text cannot tell you.

    Every other test here asserts that some substring is present. That is
    blind to the one defect that matters most: a round whose pieces are
    joined wrongly is a syntax error, every substring is still present, and
    nothing runs. ``bash -n`` parses without executing, so this is an oracle
    rather than another text match.
    """

    def _assert_parses(self, command):
        bash = shutil.which('bash')
        if bash is None:  # pragma: no cover - bash is present wherever CVS runs
            self.skipTest('bash is not available to parse the command')
        done = subprocess.run(  # noqa: S603 - fixed argv, no shell
            [bash, '-n'], input=command, capture_output=True, text=True, check=False
        )
        self.assertEqual(done.returncode, 0, f'generated command is not valid bash:\n{done.stderr}\n{command}')

    def test_a_server_and_client_round_parses(self):
        plan, _ = runner.plan_round(MIXED_PAIRS, RDV, GIDS)
        for node, entries in plan.items():
            with self.subTest(node=node):
                self._assert_parses(runner.build_round_command(entries, '/usr/bin/ib_write_lat', 0))

    def test_a_backgrounded_invocation_is_not_followed_by_a_semicolon(self):
        # The exact defect found on hardware: '&' already terminates a
        # command, so '& ;' is a syntax error and the whole round dies.
        command = runner.build_round_command(runner.plan_round(PAIRS, RDV, GIDS)[0]['n2'], '/usr/bin/ib_write_lat')
        self.assertNotIn('&;', command.replace(' ', ''))

    def test_a_servers_only_round_parses(self):
        plan, _ = runner.plan_round(PAIRS, RDV, GIDS)
        self._assert_parses(runner.build_round_command(plan['n1'], '/usr/bin/ib_write_lat', 96))

    def test_a_hostile_value_cannot_break_the_parse(self):
        entry = {
            'tag': 'c0',
            'nic': "x'; rm -rf /; echo '",
            'gid': '3',
            'port': 18515,
            'peer': '10.0.0.1',
            'pair': None,
        }
        self._assert_parses(runner.build_round_command({'clients': [entry]}, '/usr/bin/ib_write_lat'))


class TestLimits(unittest.TestCase):
    def test_round_budget_covers_the_work(self):
        # Each constant is defensible alone; together they must leave the
        # per-process timeout room to fire before the round is killed.
        needed = runner.SETTLE_SECONDS + runner.PROCESS_TIMEOUT_SECONDS + 5
        self.assertGreater(runner.ROUND_TIMEOUT_SECONDS, needed)

    def test_a_full_round_command_stays_well_inside_the_ssh_limit(self):
        # A node hosts at most one invocation per NIC per side. Measured at
        # the widest adapter count the suite targets.
        entries = {
            'servers': [
                {'tag': f's{i}', 'nic': f'ionic_{i}', 'gid': '3', 'port': 18515 + i, 'peer': '', 'pair': None}
                for i in range(12)
            ],
            'clients': [
                {
                    'tag': f'c{i}',
                    'nic': f'ionic_{i}',
                    'gid': '3',
                    'port': 18600 + i,
                    'peer': '10.0.0.9',
                    'pair': None,
                }
                for i in range(12)
            ],
        }
        command = runner.build_round_command(entries, '/usr/bin/ib_write_lat', 96)
        self.assertLess(len(command.encode()), 30 * 1024)


class TestRoundCommand(unittest.TestCase):
    def setUp(self):
        self.plan, self.skipped = runner.plan_round(PAIRS, RDV, GIDS)

    def test_a_mixed_node_starts_its_servers_before_the_settle(self):
        # A node is the server for some pairs in a round and the client for
        # others, which is the case the ordering has to get right.
        plan, _ = runner.plan_round(MIXED_PAIRS, RDV, GIDS)
        command = runner.build_round_command(plan['n2'], '/usr/bin/ib_write_lat')
        before, settle, after = command.partition(f'sleep {runner.SETTLE_SECONDS}')
        self.assertTrue(settle, 'a node with clients must settle first')
        self.assertIn('ib_write_lat', before, 'its servers start before the settle')
        self.assertIn(RDV['n1'], after, 'its clients connect after it')
        self.assertNotIn(RDV['n1'], before)

    def test_a_node_with_only_servers_has_nothing_to_wait_for(self):
        command = runner.build_round_command(self.plan['n1'], '/usr/bin/ib_write_lat')
        self.assertNotIn('sleep', command)

    def test_a_node_with_only_clients_still_waits_for_the_other_nodes(self):
        command = runner.build_round_command(self.plan['n2'], '/usr/bin/ib_write_lat')
        before, settle, _ = command.partition(f'sleep {runner.SETTLE_SECONDS}')
        self.assertTrue(settle)
        self.assertNotIn('ib_write_lat', before)

    def test_every_process_carries_its_own_timeout(self):
        command = runner.build_round_command(self.plan['n2'], '/usr/bin/ib_write_lat')
        starts = command.count('ib_write_lat')
        self.assertEqual(command.count(f'timeout -k 5 {runner.PROCESS_TIMEOUT_SECONDS}'), starts)

    def test_the_fixed_measurement_settings_are_not_negotiable(self):
        command = runner.build_round_command(self.plan['n2'], '/usr/bin/ib_write_lat')
        self.assertIn(f'-s {runner.MESSAGE_BYTES}', command)
        self.assertIn(f'-n {runner.ITERATIONS}', command)

    def test_the_client_names_the_server_address_and_its_port(self):
        command = runner.build_round_command(self.plan['n2'], '/usr/bin/ib_write_lat')
        self.assertIn(RDV['n1'], command)
        self.assertIn('-p 18515', command)

    def test_tclass_is_only_passed_when_the_binary_takes_it(self):
        with_support = runner.build_round_command(self.plan['n2'], '/usr/bin/ib_write_lat', 96, tclass_supported=True)
        without = runner.build_round_command(self.plan['n2'], '/usr/bin/ib_write_lat', 96, tclass_supported=False)
        self.assertIn('--tclass 96', with_support)
        self.assertNotIn('--tclass', without)

    def test_no_traffic_class_passes_no_flag(self):
        self.assertNotIn('--tclass', runner.build_round_command(self.plan['n2'], '/usr/bin/ib_write_lat', None))

    def test_a_node_with_nothing_to_do_runs_a_noop(self):
        self.assertEqual(runner.build_round_command({}, '/usr/bin/ib_write_lat'), 'true')

    def test_a_hostile_value_in_any_parameter_cannot_add_shell_syntax(self):
        # Searching the command for the payload's text is not an oracle: a
        # correctly quoted payload still contains it verbatim. Tokenizing
        # instead proves what matters -- that it arrives as exactly one argv
        # word, so it was never read as syntax. Parametrised over the fields
        # so a newly added one is conspicuous.
        payload = "x'; touch /tmp/cvs_pwned; echo '"
        for field in ('nic', 'gid', 'peer'):
            with self.subTest(field=field):
                entry = {'tag': 'c0', 'nic': 'nic0', 'gid': '3', 'port': 18515, 'peer': '10.0.0.1', 'pair': None}
                entry[field] = payload
                command = runner.build_round_command({'clients': [entry]}, '/usr/bin/ib_write_lat')
                tokens = shlex.split(command)
                self.assertIn(payload, tokens, 'the value must arrive as one argv word')
                self.assertNotIn('touch', tokens, 'no part of it may become a word of its own')

    def test_a_hostile_binary_path_is_quoted(self):
        payload = "/usr/bin/x'; touch /tmp/pwn; echo '"
        tokens = shlex.split(runner.build_round_command(self.plan['n2'], payload))
        self.assertIn(payload, tokens)
        self.assertNotIn('touch', tokens)

    def test_a_tag_that_is_not_a_slot_name_is_refused(self):
        # The tag is interpolated unquoted into a filename and a printf, so
        # the shape is enforced rather than trusted.
        entry = {'tag': 'c0; rm -rf /', 'nic': 'nic0', 'gid': '3', 'port': 1, 'peer': '', 'pair': None}
        with self.assertRaises(ValueError):
            runner.build_round_command({'servers': [entry]}, '/usr/bin/ib_write_lat')


class TestPlanRound(unittest.TestCase):
    def test_ports_do_not_collide_on_one_server_node(self):
        plan, skipped = runner.plan_round(PAIRS, RDV, GIDS)
        self.assertEqual(skipped, [])
        ports = [entry['port'] for entry in plan['n1']['servers']]
        self.assertEqual(len(ports), len(set(ports)))

    def test_both_halves_of_a_pair_agree_on_the_port(self):
        plan, _ = runner.plan_round(PAIRS, RDV, GIDS)
        by_pair = {}
        for entries in plan.values():
            for entry in entries['servers'] + entries['clients']:
                by_pair.setdefault(entry['pair'], set()).add(entry['port'])
        for pair, ports in by_pair.items():
            self.assertEqual(len(ports), 1, f'{pair} disagrees on its port')

    def test_a_missing_rendezvous_address_skips_the_pair_with_a_reason(self):
        _, skipped = runner.plan_round(PAIRS, {}, GIDS)
        self.assertEqual(len(skipped), 2)
        self.assertIn('no address its peers can reach', skipped[0][1])

    def test_the_client_dials_the_node_address_not_the_backend_nic(self):
        # Found on hardware: the backend NICs are point-to-point /31 links
        # that do not route host to host, so dialling them never connects.
        plan, _ = runner.plan_round(PAIRS, RDV, GIDS)
        command = runner.build_round_command(plan['n2'], '/usr/bin/ib_write_lat')
        self.assertIn(RDV['n1'], command)
        for nic_addr in IPV4.values():
            self.assertNotIn(nic_addr, command)

    def test_a_missing_gid_skips_the_pair_rather_than_defaulting(self):
        # Falling back to index 0 would measure a link nothing resolved,
        # which is the mistake the per-NIC inference exists to prevent.
        plan, skipped = runner.plan_round(PAIRS, RDV, {'n1': {'nic0': '3'}, 'n2': {'nic0': '3'}})
        self.assertEqual(len(skipped), 1)
        self.assertIn('no usable GID index', skipped[0][1])
        self.assertEqual(len(plan['n1']['servers']), 1)


class TestCollectRound(unittest.TestCase):
    def setUp(self):
        self.plan, _ = runner.plan_round(PAIRS, RDV, GIDS)
        self.tags = [entry['tag'] for entry in self.plan['n2']['clients']]

    def _output(self, logs):
        return {'n1': '', 'n2': ''.join(logs)}

    def test_a_clean_round_records_every_pair(self):
        logs = [client_log(tag, t_typical=2.0 + index / 10) for index, tag in enumerate(self.tags)]
        latencies, problems = runner.collect_round(self._output(logs), self.plan)
        self.assertEqual(problems, [])
        self.assertEqual(len(latencies), 2)
        self.assertIn(proximity.pair_key(('n1', 'nic0'), ('n2', 'nic0')), latencies)

    def test_a_missing_exit_status_is_not_a_measurement(self):
        # Output without a recovered exit code is not proof the run finished:
        # perftest prints its banner before it measures anything.
        logs = [f'{runner.LOG_BEGIN}|{self.tags[0]}\n{lat_row(2.1)}\n{runner.LOG_END}|{self.tags[0]}\n']
        logs.append(client_log(self.tags[1]))
        latencies, problems = runner.collect_round(self._output(logs), self.plan)
        self.assertEqual(len(latencies), 1)
        self.assertIn('did not report an exit status', problems[0])

    def test_a_nonzero_exit_is_reported_and_its_number_discarded(self):
        logs = [client_log(self.tags[0], code=1), client_log(self.tags[1])]
        latencies, problems = runner.collect_round(self._output(logs), self.plan)
        self.assertEqual(len(latencies), 1)
        self.assertIn('exited 1', problems[0])

    def test_output_with_no_latency_row_is_reported(self):
        logs = [
            f'{runner.LOG_BEGIN}|{self.tags[0]}\nCould not find NIC\n{runner.RC_MARKER}|{self.tags[0]}|0\n'
            f'{runner.LOG_END}|{self.tags[0]}\n',
            client_log(self.tags[1]),
        ]
        latencies, problems = runner.collect_round(self._output(logs), self.plan)
        self.assertEqual(len(latencies), 1)
        self.assertIn('printed no latency row', problems[0])

    def test_a_login_banner_before_the_output_is_ignored(self):
        logs = ['Welcome to Ubuntu\nLast login: today\n' + client_log(self.tags[0]), client_log(self.tags[1])]
        latencies, _ = runner.collect_round(self._output(logs), self.plan)
        self.assertEqual(len(latencies), 2)

    def test_detailed_orchestrator_results_are_unwrapped(self):
        logs = [client_log(tag) for tag in self.tags]
        output = {'n1': {'output': ''}, 'n2': {'output': ''.join(logs)}}
        latencies, _ = runner.collect_round(output, self.plan)
        self.assertEqual(len(latencies), 2)


class TestRunLatency(unittest.TestCase):
    def test_a_clean_run_measures_every_pair(self):
        orch = fake_orch()

        def exec_cmd_list(commands, **_kw):
            # Reply as the real thing does: each node's own tagged logs.
            return {'n1': '', 'n2': _logs_for(commands)}

        orch.exec_cmd_list.side_effect = exec_cmd_list
        latencies, problems = runner.run_latency(orch, PAIRS, BINS, GIDS, RDV)
        self.assertEqual(problems, [])
        self.assertEqual(len(latencies), 2)

    def test_a_transport_fault_costs_its_round_not_the_run(self):
        # The two pairs share a NIC, so they are measured in separate rounds
        # and the second can survive the first failing. Deliberately an
        # exception the runner does not enumerate.
        orch = fake_orch()
        calls = {'n': 0}

        def exec_cmd_list(commands, **_kw):
            calls['n'] += 1
            if calls['n'] == 1:
                raise RuntimeError('ssh died')
            return {'n1': '', 'n2': _logs_for(commands)}

        orch.exec_cmd_list.side_effect = exec_cmd_list
        latencies, problems = runner.run_latency(orch, SERIAL_PAIRS, BINS, GIDS, RDV)
        self.assertEqual(calls['n'], 2, 'the run must continue past the failed round')
        # The exception type is named, not just its message: triaging a
        # transport fault from logs needs to tell a timeout from a reset.
        self.assertTrue(any('did not run (RuntimeError: ssh died)' in problem for problem in problems))
        self.assertEqual(len(latencies), 1)

    def test_a_node_that_dropped_out_skips_its_rounds_rather_than_half_running(self):
        orch = fake_orch(hosts=['n1'])
        orch.exec_cmd_list.side_effect = lambda commands, **_kw: {'n1': ''}
        latencies, problems = runner.run_latency(orch, PAIRS, BINS, GIDS, RDV)
        self.assertEqual(latencies, {})
        self.assertTrue(all('no longer reachable' in problem for problem in problems))

    def test_a_node_without_the_binary_skips_its_rounds(self):
        orch = fake_orch()
        orch.exec_cmd_list.side_effect = lambda commands, **_kw: {'n1': '', 'n2': ''}
        latencies, problems = runner.run_latency(orch, PAIRS, {'n1': '/usr/bin/ib_write_lat'}, GIDS, RDV)
        self.assertEqual(latencies, {})
        self.assertTrue(all('is not available on n2' in problem for problem in problems))

    def test_no_pairs_runs_nothing(self):
        orch = fake_orch()
        latencies, problems = runner.run_latency(orch, [], BINS, GIDS, RDV)
        self.assertEqual((latencies, problems), ({}, []))
        orch.exec_cmd_list.assert_not_called()


def _logs_for(commands):
    """Reply to whatever tags the round's command asked n2 to report."""
    import re as _re

    joined = ' '.join(commands)
    tags = _re.findall(rf'{runner.LOG_BEGIN}\|(c[A-Za-z0-9_]+)', joined)
    return ''.join(client_log(tag) for tag in tags)


class TestDiscovery(unittest.TestCase):
    def test_the_discovery_command_looks_in_path_first(self):
        cmd = runner.build_discover_cmd('bob')
        self.assertIn('command -v ib_write_lat', cmd)
        self.assertIn('/home/bob/INSTALL/perftest/ib_write_lat', cmd)

    def test_a_relative_path_is_not_accepted_as_a_find(self):
        self.assertEqual(runner.parse_discovered_binary(f'{runner.LOG_BEGIN}|ib_write_lat'), '')
        self.assertEqual(runner.parse_discovered_binary(f'{runner.LOG_BEGIN}|/usr/bin/x'), '/usr/bin/x')

    def test_a_node_without_the_binary_is_named_with_where_we_looked(self):
        orch = fake_orch()
        orch.exec.return_value = {'n1': f'{runner.LOG_BEGIN}|/usr/bin/ib_write_lat', 'n2': ''}
        found, failures = runner.discover_binary(orch, 'bob')
        self.assertEqual(found, {'n1': '/usr/bin/ib_write_lat'})
        self.assertIn('/home/bob/INSTALL/perftest', failures['n2'])

    def test_tclass_is_probed_against_the_binary_not_assumed(self):
        orch = fake_orch()
        orch.exec.return_value = dict.fromkeys(BINS, 'tclass=supported')
        self.assertTrue(runner.probe_tclass_support(orch, BINS))
        orch.exec.return_value = dict(dict.fromkeys(BINS, 'tclass=supported'), n2='tclass=unsupported')
        self.assertFalse(runner.probe_tclass_support(orch, BINS))

    def test_an_unreadable_probe_counts_as_unsupported(self):
        orch = fake_orch()
        orch.exec.return_value = dict.fromkeys(BINS, '')
        self.assertFalse(runner.probe_tclass_support(orch, BINS))

    def test_a_node_whose_probe_never_came_back_counts_as_unsupported(self):
        # Silence is not consent: an option passed on a node that never
        # answered would fail every pair there, after dispatch.
        orch = fake_orch()
        orch.exec.return_value = {'n1': 'tclass=supported'}
        self.assertFalse(runner.probe_tclass_support(orch, BINS))

    def test_nothing_to_probe_is_unsupported_not_an_error(self):
        self.assertFalse(runner.probe_tclass_support(fake_orch(), {}))


class TestSurvivors(unittest.TestCase):
    def test_a_clean_cluster_has_none(self):
        orch = fake_orch()
        orch.exec.return_value = {'n1': 'pgrep_rc=1', 'n2': 'pgrep_rc=1'}
        self.assertEqual(runner.survivors(orch), [])

    def test_a_leftover_process_is_named_not_killed(self):
        orch = fake_orch()
        orch.exec.return_value = {'n1': 'pgrep_rc=1', 'n2': 'pgrep_rc=0'}
        self.assertEqual(runner.survivors(orch), ['n2'])

    def test_a_failed_check_does_not_raise(self):
        orch = fake_orch()
        orch.exec.side_effect = RuntimeError('ssh died')
        self.assertEqual(runner.survivors(orch), [])


class TestTraceroute(unittest.TestCase):
    def test_the_source_address_is_bound_never_the_interface(self):
        # -I <ifname> bypasses policy routing, so it can describe a path the
        # RDMA traffic would never take.
        cmd = runner.build_traceroute_cmd('10.0.0.1', '10.0.0.2')
        self.assertIn('-s 10.0.0.1', cmd)
        self.assertNotIn('-I', cmd)

    def test_a_hostile_address_cannot_add_shell_syntax(self):
        payload = '1.2.3.4; touch /tmp/pwn'
        tokens = shlex.split(runner.build_traceroute_cmd(payload, '10.0.0.2'))
        self.assertIn(payload, tokens)
        self.assertNotIn('touch', tokens)

    def test_hops_that_did_not_answer_are_kept_as_blanks(self):
        text = ' 1  10.0.0.254  0.2 ms\n 2  * * *\n 3  10.9.0.1  0.9 ms\n'
        hops = runner.parse_traceroute(text)
        self.assertEqual([hop['hop'] for hop in hops], [1, 2, 3])
        self.assertEqual(hops[1]['address'], '')

    def test_an_empty_trace_is_not_an_error(self):
        self.assertEqual(runner.parse_traceroute(''), [])

    def test_one_trace_per_node_pair_not_per_nic_pair(self):
        # Each trace is a round trip. Tracing every NIC pair would cost far
        # more wall clock than the measurement it only annotates.
        pairs = [{'src': ('n1', f'nic{i}'), 'dst': ('n2', f'nic{j}')} for i in range(4) for j in range(4)] + [
            {'src': ('n1', 'nic0'), 'dst': ('n3', 'nic0')}
        ]
        chosen, dropped = runner.select_traceroute_pairs(pairs)
        self.assertEqual(len(chosen), 2)
        self.assertEqual(dropped, 0)
        self.assertEqual(sorted({(src[0], dst[0]) for src, dst in chosen}), [('n1', 'n2'), ('n1', 'n3')])

    def test_the_trace_count_is_capped_and_says_how_many_it_dropped(self):
        pairs = [{'src': (f'n{i}', 'nic0'), 'dst': (f'n{i + 1}', 'nic0')} for i in range(100)]
        chosen, dropped = runner.select_traceroute_pairs(pairs, limit=10)
        self.assertEqual(len(chosen), 10)
        self.assertEqual(dropped, 90)

    def test_a_pair_without_addresses_is_skipped(self):
        orch = fake_orch()
        traces = runner.collect_traceroutes(orch, [(('n1', 'nic0'), ('n2', 'nic0'))], {})
        self.assertEqual(traces, {})
        orch.exec.assert_not_called()

    def test_a_failed_trace_does_not_raise(self):
        orch = fake_orch()
        orch.exec.side_effect = RuntimeError('no traceroute')
        traces = runner.collect_traceroutes(orch, [(('n1', 'nic0'), ('n2', 'nic0'))], IPV4)
        self.assertEqual(traces, {})


if __name__ == '__main__':
    unittest.main()
