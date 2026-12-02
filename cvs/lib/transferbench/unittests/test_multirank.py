"""Unit tests for the shared multi-rank TransferBench runner.

All fixtures are synthetic: generic node names and binary paths, no real
hostnames, usernames or home paths.
"""

import os
import shlex
import shutil
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..', '..'))

from cvs.lib.transferbench import multirank
from cvs.unittests.support import run_trusted


def _make_orch(phdl):
    orch = MagicMock()
    orch.all = phdl
    return orch


def _make_phdl(reachable_hosts, cmd_list_response=None):
    phdl = MagicMock()
    phdl.reachable_hosts = list(reachable_hosts)
    phdl.exec_cmd_list.return_value = cmd_list_response or {host: '' for host in reachable_hosts}
    return phdl


class TestValidateBinaryName(unittest.TestCase):
    def test_strips_surrounding_whitespace(self):
        self.assertEqual(multirank.validate_binary_name('tb_binary', '  TransferBench '), 'TransferBench')

    def test_rejects_empty_and_non_string(self):
        for bad in ['', '   ', None, 7, ['TransferBench']]:
            with self.assertRaises(ValueError):
                multirank.validate_binary_name('tb_binary', bad)


class TestValidateExtraEnv(unittest.TestCase):
    def test_none_means_absent(self):
        self.assertEqual(multirank.validate_extra_env(None), {})

    def test_rejects_non_mapping(self):
        for bad in [[], 'LD_LIBRARY_PATH=/x', 5]:
            with self.assertRaises(ValueError):
                multirank.validate_extra_env(bad)

    def test_rejects_key_that_could_change_command_syntax(self):
        for bad_key in ['LD;rm -rf /', 'A B', '1ABC', '', 'A-B']:
            with self.assertRaises(ValueError):
                multirank.validate_extra_env({bad_key: 'x'})

    def test_rejects_null_value_but_coerces_other_types(self):
        with self.assertRaises(ValueError):
            multirank.validate_extra_env({'LD_LIBRARY_PATH': None})
        self.assertEqual(multirank.validate_extra_env({'TB_DEBUG': 1}), {'TB_DEBUG': '1'})


class TestResolveSocketMasterPort(unittest.TestCase):
    """The configured value is the only source: an environment override would
    silently beat `advanced.master_port`, which is where #794 settled it."""

    def test_default_when_nothing_supplied(self):
        self.assertEqual(multirank.resolve_socket_master_port(), multirank.DEFAULT_SOCKET_MASTER_PORT)

    def test_configured_value_is_used(self):
        self.assertEqual(multirank.resolve_socket_master_port(configured=41337), 41337)

    def test_a_blank_configured_value_falls_back_to_the_default(self):
        self.assertEqual(multirank.resolve_socket_master_port(configured='  '), multirank.DEFAULT_SOCKET_MASTER_PORT)

    def test_no_environment_variable_can_override_it(self):
        with patch.dict(os.environ, {'CVS_TOPO_TB_PORT': '45000'}):
            self.assertEqual(multirank.resolve_socket_master_port(configured=41337), 41337)

    def test_rejects_non_integer_and_out_of_range(self):
        for bad in ['not-a-port', '0', '65536', '-1', [1234]]:
            with self.assertRaises(ValueError):
                multirank.resolve_socket_master_port(configured=bad)


class TestSudoExecutableArgument(unittest.TestCase):
    def test_bare_name_is_resolved_by_the_outer_shell(self):
        self.assertEqual(multirank.sudo_executable_argument('TransferBench'), '"$(command -v TransferBench)"')

    def test_explicit_path_is_quoted(self):
        self.assertEqual(multirank.sudo_executable_argument('/opt/tb/TransferBench'), '/opt/tb/TransferBench')

    def test_path_containing_a_space_stays_a_single_argument(self):
        rendered = multirank.sudo_executable_argument('/opt/my tools/TransferBench')
        self.assertEqual(shlex.split(rendered), ['/opt/my tools/TransferBench'])


class TestRankEnv(unittest.TestCase):
    def test_single_rank_gets_no_socket_environment(self):
        self.assertEqual(multirank.rank_env(0, 1, '127.0.0.1'), {})

    def test_multi_rank_carries_rank_and_master(self):
        env = multirank.rank_env(2, 4, '10.0.0.1', master_port=41337)
        self.assertEqual(
            env,
            {
                'TB_NUM_RANKS': '4',
                'TB_RANK': '2',
                'TB_MASTER_ADDR': '10.0.0.1',
                'TB_MASTER_PORT': '41337',
            },
        )


class TestRenderEnvAssignments(unittest.TestCase):
    def test_values_are_quoted_so_they_cannot_expand(self):
        rendered = multirank.render_env_assignments({'SIZE_LIST': '1K,16M', 'EVIL': '$(touch /tmp/pwned)'})
        self.assertIn("EVIL='$(touch /tmp/pwned)'", rendered)
        self.assertEqual(rendered[0], 'SIZE_LIST=1K,16M')

    def test_a_name_cannot_smuggle_shell_syntax(self):
        # A name is not quotable (a quoted word stops being an assignment), so
        # it has to be rejected rather than escaped.
        for bad in ['X; printf pwned; #', 'A B', 'A=B', 'A$(id)', 'A`id`', 'A\nB', '1ABC', '', 'A-B']:
            with self.assertRaises(ValueError, msg=f'accepted name {bad!r}'):
                multirank.render_env_assignments({bad: '1'})

    def test_non_string_name_is_rejected(self):
        for bad in [1, None, ('A',)]:
            with self.assertRaises(ValueError):
                multirank.render_env_assignments({bad: '1'})


class TestBuildCommand(unittest.TestCase):
    def test_plain_command_wraps_payload_and_appends_sentinel(self):
        cmd = multirank.build_command('TransferBench', ['smoketest'], {'NUM_ITERATIONS': '2'})
        self.assertTrue(cmd.startswith('bash -c '))
        inner = shlex.split(cmd)[2]
        self.assertEqual(inner, f'NUM_ITERATIONS=2 TransferBench smoketest; echo "{multirank.EXIT_SENTINEL}=$?"')

    def test_environment_is_inside_the_privileged_shell(self):
        cmd = multirank.build_command('TransferBench', ['smoketest'], {'TB_RANK': '1'}, use_sudo=True)
        self.assertTrue(cmd.startswith('sudo bash -c '))
        # The env assignment must sit inside the quoted inner script, not before
        # sudo, or the privileged child never sees it.
        inner = shlex.split(cmd)[3]
        self.assertIn('TB_RANK=1', inner)
        self.assertIn('"$1" smoketest', inner)
        self.assertTrue(cmd.endswith('transferbench "$(command -v TransferBench)"'))

    def test_sudo_argv0_is_caller_supplied(self):
        cmd = multirank.build_command('TransferBench', ['x'], {}, use_sudo=True, sudo_argv0='topology-nic')
        self.assertIn(' topology-nic ', cmd)

    def test_binary_path_with_a_space_survives_quoting(self):
        cmd = multirank.build_command('/opt/my tools/TransferBench', ['smoketest'], {})
        inner = shlex.split(cmd)[2]
        self.assertEqual(shlex.split(inner)[0], '/opt/my tools/TransferBench')

    def test_runtime_prefix_precedes_the_invocation(self):
        cmd = multirank.build_command('TransferBench', ['p'], {}, runtime_env_prefix='export LD_LIBRARY_PATH=/x')
        inner = shlex.split(cmd)[2]
        self.assertTrue(inner.startswith('export LD_LIBRARY_PATH=/x; '))

    def test_empty_environment_leaves_no_leading_space(self):
        cmd = multirank.build_command('TransferBench', ['smoketest'], {})
        inner = shlex.split(cmd)[2]
        self.assertTrue(inner.startswith('TransferBench smoketest;'))

    def test_arguments_are_quoted_individually(self):
        cmd = multirank.build_command('TransferBench', ['/tmp/a b.txt', '--flag'], {})
        invocation = shlex.split(cmd)[2].split('; echo ')[0]
        self.assertEqual(shlex.split(invocation), ['TransferBench', '/tmp/a b.txt', '--flag'])


class TestBuildCommandAgainstHostileInput(unittest.TestCase):
    """One hostile value into every parameter, not just the obvious one.

    The payload creates a file rather than printing a marker: a quoted payload
    is echoed back by the command itself, so searching the output for a marker
    reports an injection that never happened.
    """

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()
        self.witness = os.path.join(self.tmpdir, 'injected')
        self.hostile = f'x; touch {self.witness}; #'

    def tearDown(self):
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def _assert_no_injection(self, cmd, argv=()):
        run_trusted(['bash', '-c', cmd] + list(argv), capture_output=True, text=True)
        self.assertFalse(os.path.exists(self.witness), f'injected via: {cmd}')

    def test_env_name_cannot_inject(self):
        with self.assertRaises(ValueError):
            multirank.build_command('/bin/echo', ['hi'], {self.hostile: '1'})

    def test_env_value_cannot_inject(self):
        self._assert_no_injection(multirank.build_command('/bin/echo', ['hi'], {'EVIL': self.hostile}))

    def test_binary_cannot_inject(self):
        self._assert_no_injection(multirank.build_command(self.hostile, ['hi'], {}))

    def test_argument_cannot_inject(self):
        self._assert_no_injection(multirank.build_command('/bin/echo', [self.hostile], {}))

    def test_runtime_env_prefix_is_trusted_but_args_around_it_are_not(self):
        cmd = multirank.build_command('/bin/echo', [self.hostile], {}, runtime_env_prefix='export A=1')
        self._assert_no_injection(cmd)

    def test_sentinel_cannot_inject(self):
        # The sentinel is echoed inside double quotes, where a command
        # substitution would still expand.
        with self.assertRaises(ValueError):
            multirank.build_command('/bin/echo', ['hi'], {}, sentinel=f'$(touch {self.witness})')
        self.assertFalse(os.path.exists(self.witness))

    def test_sentinel_rejects_regex_and_shell_metacharacters(self):
        for bad in ['A B', 'A.B', 'A$B', 'A`B`', 'A|B', '', 'A-B', None]:
            with self.assertRaises(ValueError, msg=f'accepted sentinel {bad!r}'):
                multirank.build_command('/bin/echo', ['hi'], {}, sentinel=bad)

    def test_default_sentinel_is_accepted(self):
        cmd = multirank.build_command('/bin/echo', ['hi'], {})
        self.assertIn(multirank.EXIT_SENTINEL, cmd)

    def test_sudo_argv0_with_a_space_keeps_the_binary_in_dollar_one(self):
        # An unquoted argv0 would split, so bash would take the second word as
        # $1 and run that instead of the binary.
        cmd = multirank.build_command('/bin/echo', ['MARKER'], {}, use_sudo=True, sudo_argv0='topology nic')
        parts = shlex.split(cmd)
        self.assertEqual(parts[4], 'topology nic', 'argv0 must survive as one word')
        self.assertEqual(parts[5], '/bin/echo')

        result = run_trusted(['bash', '-c', parts[3]] + parts[4:], capture_output=True, text=True)
        self.assertIn('MARKER', result.stdout, 'the real binary must have run')

    def test_sudo_argv0_cannot_inject(self):
        cmd = multirank.build_command('/bin/echo', ['hi'], {}, use_sudo=True, sudo_argv0=self.hostile)
        parts = shlex.split(cmd)
        self._assert_no_injection(parts[3], parts[4:])


class TestExtractExitCode(unittest.TestCase):
    def test_reads_the_sentinel(self):
        self.assertEqual(multirank.extract_exit_code(f'output\n{multirank.EXIT_SENTINEL}=3\n'), 3)

    def test_missing_sentinel_is_none(self):
        self.assertIsNone(multirank.extract_exit_code('output with no sentinel'))

    def test_non_string_is_none(self):
        self.assertIsNone(multirank.extract_exit_code(None))

    def test_last_sentinel_wins(self):
        text = f'{multirank.EXIT_SENTINEL}=0\nmore\n{multirank.EXIT_SENTINEL}=7\n'
        self.assertEqual(multirank.extract_exit_code(text), 7)


class TestMasterSelection(unittest.TestCase):
    def test_preferred_master_used_when_reachable(self):
        self.assertEqual(multirank.resolve_master_node(['nodeB', 'nodeA'], preferred='nodeB'), 'nodeB')

    def test_unreachable_preference_falls_back_to_sorted_first(self):
        self.assertEqual(multirank.resolve_master_node(['nodeB', 'nodeA'], preferred='nodeZ'), 'nodeA')

    def test_no_hosts_yields_none(self):
        self.assertIsNone(multirank.resolve_master_node([]))

    def test_rank_order_puts_master_first(self):
        self.assertEqual(multirank.rank_order(['nodeC', 'nodeA', 'nodeB'], 'nodeC'), ['nodeC', 'nodeA', 'nodeB'])


class TestDispatchMultiRank(unittest.TestCase):
    def _command_for_rank(self, rank, num_ranks, master_addr):
        return f'run rank={rank} of={num_ranks} master={master_addr}'

    def test_commands_align_with_reachable_host_order_not_rank_order(self):
        # exec_cmd_list pairs commands to reachable_hosts positionally, so a
        # list built in rank order would hand each node another node's rank.
        phdl = _make_phdl(['nodeB', 'nodeA'])
        multirank.dispatch_multi_rank(_make_orch(phdl), self._command_for_rank)

        phdl.exec_cmd_list.assert_called_once()
        sent = phdl.exec_cmd_list.call_args[0][0]
        self.assertEqual(sent, ['run rank=1 of=2 master=nodeA', 'run rank=0 of=2 master=nodeA'])

    def test_records_rank_and_output_per_node(self):
        phdl = _make_phdl(['nodeB', 'nodeA'], cmd_list_response={'nodeA': 'out-a', 'nodeB': 'out-b'})
        per_node = multirank.dispatch_multi_rank(_make_orch(phdl), self._command_for_rank)

        self.assertEqual(per_node['nodeA']['rank'], 0)
        self.assertEqual(per_node['nodeB']['rank'], 1)
        self.assertEqual(per_node['nodeA']['output'], 'out-a')
        self.assertEqual(per_node['nodeB']['output'], 'out-b')

    def test_no_reachable_hosts_runs_nothing(self):
        phdl = _make_phdl([])
        self.assertEqual(multirank.dispatch_multi_rank(_make_orch(phdl), self._command_for_rank), {})
        phdl.exec_cmd_list.assert_not_called()

    def test_preferred_master_becomes_rank_zero(self):
        phdl = _make_phdl(['nodeA', 'nodeB'])
        per_node = multirank.dispatch_multi_rank(_make_orch(phdl), self._command_for_rank, preferred_master='nodeB')
        self.assertEqual(per_node['nodeB']['rank'], 0)
        self.assertIn('master=nodeB', per_node['nodeA']['command'])

    def test_output_for_an_unexpected_host_is_still_recorded(self):
        phdl = _make_phdl(['nodeA'], cmd_list_response={'nodeA': 'out-a', 'nodeZ': 'late'})
        per_node = multirank.dispatch_multi_rank(_make_orch(phdl), self._command_for_rank)
        self.assertEqual(per_node['nodeZ']['output'], 'late')


class TestLaunchCapacity(unittest.TestCase):
    """Only process-sharded execution can queue a rank. Everything else runs
    the fan-out in one process, so nothing is held back."""

    class _Cfg:
        def __init__(self, hosts_per_shard, max_workers):
            self.hosts_per_shard = hosts_per_shard
            self.max_workers = max_workers

    def _handle(self, cfg, sharded=True):
        # The real handle sets .sharder only when it process-shards, and keeps
        # the config it actually decided with.
        return SimpleNamespace(config=cfg, sharder=object() if sharded else None)

    def test_capacity_that_fits_is_allowed(self):
        self.assertIsNone(multirank.launch_capacity_shortfall(self._handle(self._Cfg(32, 64)), 256))

    def test_more_shards_than_workers_is_refused_before_dispatch(self):
        msg = multirank.launch_capacity_shortfall(self._handle(self._Cfg(2, 16)), 256)
        self.assertIsNotNone(msg)
        self.assertIn('CVS_HOSTS_PER_SHARD', msg, 'the message must name the setting to change')

    def test_the_boundary_is_not_off_by_one(self):
        self.assertIsNone(multirank.launch_capacity_shortfall(self._handle(self._Cfg(2, 32)), 64))
        self.assertIsNotNone(multirank.launch_capacity_shortfall(self._handle(self._Cfg(2, 32)), 66))

    def test_a_handle_that_does_not_shard_is_never_refused(self):
        # Managed compute runs over an HTTP agent, which never process-shards
        # however CVS_HOSTS_PER_SHARD is tuned. Refusing it would block a
        # launch that could not deadlock.
        unsharded = self._handle(self._Cfg(2, 16), sharded=False)
        self.assertIsNone(multirank.launch_capacity_shortfall(unsharded, 100000))

    def test_the_handles_own_config_is_used_not_the_environment(self):
        # An override on the handle must win; re-deriving from the environment
        # would both miss a real shortfall and invent one.
        tight = self._handle(self._Cfg(2, 4))
        roomy = self._handle(self._Cfg(4096, 4096))
        self.assertIsNotNone(multirank.launch_capacity_shortfall(tight, 64))
        self.assertIsNone(multirank.launch_capacity_shortfall(roomy, 64))

    def test_a_handle_without_a_config_is_not_refused(self):
        self.assertIsNone(multirank.launch_capacity_shortfall(SimpleNamespace(sharder=object()), 10**6))


class TestLaunchCapacityFailsOpen(unittest.TestCase):
    def test_an_unreadable_config_lets_the_launch_through(self):
        # A false refusal blocks a run that would have worked; the scenario
        # this guards is rare enough that letting it through is the safer way
        # to be wrong.
        self.assertIsNone(
            multirank.launch_capacity_shortfall(SimpleNamespace(sharder=object(), config=object()), 10**6)
        )


class TestTheCapacityGuardCoversEveryCollectiveCaller(unittest.TestCase):
    """Every caller of dispatch_multi_rank runs the same socket-comm
    rendezvous, so a caller that does not number its own ranks deadlocks in
    exactly the same way. Keying the guard on `hosts` exempted the preflight
    smoketest from a guard written for the fault it has."""

    def _orch(self, hosts, per_shard, workers):
        orch = MagicMock()
        orch.all.reachable_hosts = list(hosts)
        orch.all.config = SimpleNamespace(hosts_per_shard=per_shard, max_workers=workers)
        orch.all.transport = 'ssh'
        return orch

    def test_a_caller_without_hosts_is_still_guarded(self):
        orch = self._orch([f'n{i}' for i in range(8)], per_shard=1, workers=2)
        with self.assertRaises(multirank.LaunchCapacityError):
            multirank.dispatch_multi_rank(orch, lambda rank, n, addr: 'true')

    def test_the_refusal_is_a_valueerror_for_callers_written_before_it(self):
        self.assertTrue(issubclass(multirank.LaunchCapacityError, ValueError))

    def test_ample_capacity_is_not_refused(self):
        orch = self._orch(['n0', 'n1'], per_shard=64, workers=16)
        orch.all.exec_cmd_list.return_value = {'n0': '', 'n1': ''}
        multirank.dispatch_multi_rank(orch, lambda rank, n, addr: 'true')


class TestTheCallersRankNumberingIsHonoured(unittest.TestCase):
    """A caller that passes ``hosts`` has already numbered the ranks and may
    have staged a file against those numbers. Re-deriving the order here lets
    a node pruned in between shift every later rank, so the file names ranks
    belonging to other hosts."""

    def _orch(self, reachable):
        orch = MagicMock()
        orch.all.reachable_hosts = list(reachable)
        orch.all.config = SimpleNamespace(hosts_per_shard=64, max_workers=64)
        orch.all.exec_cmd_list.return_value = {host: '' for host in reachable}
        return orch

    def test_the_given_order_is_used_verbatim(self):
        # Deliberately not sorted, and not the orchestrator's order.
        hosts = ['n2', 'n0', 'n1']
        orch = self._orch(['n0', 'n1', 'n2'])
        seen = {}

        def command_for_rank(rank, num_ranks, master_addr):
            seen[rank] = master_addr
            return 'true'

        result = multirank.dispatch_multi_rank(orch, command_for_rank, hosts=hosts)
        self.assertEqual([result[host]['rank'] for host in hosts], [0, 1, 2])
        self.assertEqual(set(seen.values()), {'n2'}, 'rank 0 is the caller\'s first host')

    def test_a_node_pruned_after_numbering_is_refused_not_renumbered(self):
        orch = self._orch(['n0', 'n2'])
        with self.assertRaises(multirank.RankSetChanged) as caught:
            multirank.dispatch_multi_rank(orch, lambda rank, n, addr: 'true', hosts=['n0', 'n1', 'n2'])
        self.assertIn('n1', str(caught.exception))

    def test_both_refusals_share_a_base_so_one_catch_covers_them(self):
        self.assertTrue(issubclass(multirank.LaunchCapacityError, multirank.DispatchRefused))
        self.assertTrue(issubclass(multirank.RankSetChanged, multirank.DispatchRefused))
        self.assertTrue(issubclass(multirank.DispatchRefused, ValueError))

    def test_a_caller_without_hosts_still_derives_the_order(self):
        orch = self._orch(['n1', 'n0'])
        result = multirank.dispatch_multi_rank(orch, lambda rank, n, addr: 'true')
        self.assertEqual(result['n0']['rank'], 0, 'unchanged for callers that do not number')


class TestTheRankOrderContractIsEnforceable(unittest.TestCase):
    """``hosts`` is the rank order. Anything that cannot express an order, or
    that disagrees about rank 0, is a silent mismatch with whatever the
    caller already staged -- so it is refused rather than guessed at."""

    def _orch(self, reachable):
        orch = MagicMock()
        orch.all.reachable_hosts = list(reachable)
        orch.all.config = SimpleNamespace(hosts_per_shard=64, max_workers=64)
        orch.all.exec_cmd_list.return_value = {host: '' for host in reachable}
        return orch

    def test_an_unordered_hosts_argument_is_refused(self):
        orch = self._orch(['n0', 'n1'])
        with self.assertRaises(TypeError):
            multirank.dispatch_multi_rank(orch, lambda r, n, a: 'true', hosts={'n0', 'n1'})

    def test_a_preferred_master_that_contradicts_rank_zero_is_refused(self):
        orch = self._orch(['n0', 'n1'])
        with self.assertRaises(ValueError):
            multirank.dispatch_multi_rank(orch, lambda r, n, a: 'true', hosts=['n0', 'n1'], preferred_master='n1')

    def test_a_preferred_master_that_agrees_is_accepted(self):
        orch = self._orch(['n0', 'n1'])
        result = multirank.dispatch_multi_rank(orch, lambda r, n, a: 'true', hosts=['n0', 'n1'], preferred_master='n0')
        self.assertEqual(result['n0']['rank'], 0)

    def test_preferred_master_still_works_without_an_explicit_order(self):
        orch = self._orch(['n0', 'n1'])
        result = multirank.dispatch_multi_rank(orch, lambda r, n, a: 'true', preferred_master='n1')
        self.assertEqual(result['n1']['rank'], 0)


if __name__ == '__main__':
    unittest.main()
