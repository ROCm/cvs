"""Unit tests for the NIC bandwidth TransferBench run."""

import os
import sys
import unittest
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..', '..'))

from cvs.lib.topology import nic_runner
from cvs.lib.transferbench import multirank, staging

INVENTORY = {
    'nodeA': [{'nic': 'nic0', 'index': 0, 'gpu': 0}],
    'nodeB': [{'nic': 'nic0', 'index': 0, 'gpu': 0}],
}


class _Phdl:
    """Stand-in matching the real routing.

    Staging, cleanup and the rank dispatch all go through the orchestrator's
    public interface, so one ``exec_cmd_list`` serves all three and the calls
    are told apart by what they carry. ``orch.all`` is a separate mock that
    only supplies the host list, so a regression to the host-only handle shows
    up as an unexpected call on it.
    """

    def __init__(self, hosts, stage_ok=True, run_output=None):
        self.reachable_hosts = list(hosts)
        self.stage_ok = stage_ok
        self.run_output = run_output or {}
        self.cmd_lists = []
        self.removed = False

    def stage_exec(self, cmd, **kwargs):
        if not self.stage_ok:
            return {host: {'output': '', 'exit_code': 1} for host in self.reachable_hosts}
        return {
            host: {'output': f'{staging.PATH_MARKER}|/tmp/{nic_runner.STAGED_FILE_PREFIX}{host}', 'exit_code': 0}
            for host in self.reachable_hosts
        }

    def exec_cmd_list(self, cmd_list, **kwargs):
        joined = ' '.join(cmd_list)
        if 'rm -f --' in joined:
            self.removed = True
            return {host: f'{staging.REMOVE_SENTINEL}=0' for host in self.reachable_hosts}
        if staging.APPEND_SENTINEL in joined:
            return {host: f'{staging.APPEND_SENTINEL}=0' for host in self.reachable_hosts}
        self.cmd_lists.append(list(cmd_list))
        return dict(self.run_output)


def _orch(phdl):
    orch = MagicMock()
    orch.exec.side_effect = phdl.stage_exec
    orch.exec_cmd_list.side_effect = phdl.exec_cmd_list
    orch.all = MagicMock()
    orch.all.reachable_hosts = phdl.reachable_hosts
    return orch


def _worker_output(exit_code=0):
    """What a non-rank-0 rank really returns: no table, but a sentinel.

    ``build_command`` appends one to every rank's command, so a fixture that
    leaves a worker silent models a rank that died, not a healthy one.
    """
    return f'{multirank.EXIT_SENTINEL}={exit_code}\n'


def _results(count, exit_code=0):
    # Transfer-file order for a 2-node, 1-NIC-each cluster. Rank 0's own
    # output carries the sentinel run_matrix now requires before trusting it.
    if count != 2:
        return ''
    body = 'Executor: Rank 0 NIC 0 | 94.36 GB/s\nExecutor: Rank 1 NIC 0 | 93.69 GB/s\n'
    return f'{body}{multirank.EXIT_SENTINEL}={exit_code}\n'


class TestBuildSettings(unittest.TestCase):
    def test_defaults_apply_when_nothing_is_configured(self):
        settings = nic_runner.build_settings({})
        self.assertEqual(settings['message_size'], nic_runner.DEFAULT_MESSAGE_SIZE)
        self.assertEqual(settings['queue_pairs'], nic_runner.DEFAULT_QUEUE_PAIRS)
        self.assertEqual(settings['iterations'], nic_runner.DEFAULT_ITERATIONS)
        self.assertEqual(settings['warmup_iterations'], nic_runner.DEFAULT_WARMUP_ITERATIONS)
        self.assertIsNone(settings['timeout'], 'an unset timeout is derived from the run size')
        self.assertEqual(settings['traffic_class'], 0)

    def test_advanced_block_overrides_defaults(self):
        settings = nic_runner.build_settings({'advanced': {'message_size': '16M', 'queue_pairs': 8}})
        self.assertEqual(settings['message_size'], '16M')
        self.assertEqual(settings['queue_pairs'], 8)

    def test_traffic_class_auto_reads_the_cluster_file(self):
        settings = nic_runner.build_settings({'traffic_class': 'auto'}, {'env_vars': {'NCCL_IB_TC': '128'}})
        self.assertEqual(settings['traffic_class'], 128)

    def test_bad_configuration_is_rejected_at_load(self):
        with self.assertRaises(ValueError):
            nic_runner.build_settings({'traffic_class': 999})
        with self.assertRaises(ValueError):
            nic_runner.build_settings({'tb_binary': ''})
        with self.assertRaises(ValueError):
            nic_runner.build_settings({'transferbench_env': {'BAD KEY': '1'}})

    def test_non_dict_advanced_block_does_not_crash(self):
        self.assertEqual(nic_runner.build_settings({'advanced': 'nope'})['queue_pairs'], nic_runner.DEFAULT_QUEUE_PAIRS)


class TestBuildRunEnv(unittest.TestCase):
    def test_carries_traffic_class(self):
        env = nic_runner.build_run_env(nic_runner.build_settings({'traffic_class': 96}))
        self.assertEqual(env['NIC_TRAFFIC_CLASS'], '96')

    def test_message_size_is_not_an_environment_variable(self):
        # TransferBench has no environment variable for the byte count; setting
        # one silently leaves every transfer at the built-in default size.
        env = nic_runner.build_run_env(nic_runner.build_settings({'advanced': {'message_size': '64M'}}))
        self.assertNotIn('SIZE_LIST', env)
        for key, value in env.items():
            self.assertNotEqual(value, '64M', f'message size must not be passed via {key}')

    def test_nic_filter_is_omitted_unless_configured(self):
        self.assertNotIn('TB_NIC_FILTER', nic_runner.build_run_env(nic_runner.build_settings({})))
        env = nic_runner.build_run_env(nic_runner.build_settings({'nic_filter': 'ionic'}))
        self.assertEqual(env['TB_NIC_FILTER'], 'ionic')


class TestRunMatrix(unittest.TestCase):
    def _settings(self, **overrides):
        config = {'coverage': 'full'}
        config.update(overrides)
        return nic_runner.build_settings(config)

    def test_measures_every_pair_and_cleans_up(self):
        phdl = _Phdl(['nodeA', 'nodeB'], run_output={'nodeA': _results(2), 'nodeB': _worker_output()})
        matrix, pairs, problems = nic_runner.run_matrix(_orch(phdl), INVENTORY, self._settings())

        self.assertEqual(len(pairs), 2)
        self.assertEqual(matrix[('nodeA', 'nic0')][('nodeB', 'nic0')], 94.36)
        self.assertEqual(problems, [])
        self.assertTrue(phdl.removed, 'staged transfer files must be removed')

    def test_each_rank_reads_its_own_staged_copy(self):
        phdl = _Phdl(['nodeB', 'nodeA'], run_output={'nodeA': _results(2), 'nodeB': _worker_output()})
        nic_runner.run_matrix(_orch(phdl), INVENTORY, self._settings())

        run_cmds = phdl.cmd_lists[0]
        # exec_cmd_list is aligned to reachable_hosts, so nodeB's command comes first.
        self.assertIn(f'/tmp/{nic_runner.STAGED_FILE_PREFIX}nodeB', run_cmds[0])
        self.assertIn(f'/tmp/{nic_runner.STAGED_FILE_PREFIX}nodeA', run_cmds[1])

    def test_traffic_class_reaches_the_command(self):
        phdl = _Phdl(['nodeA', 'nodeB'], run_output={'nodeA': _results(2), 'nodeB': _worker_output()})
        nic_runner.run_matrix(_orch(phdl), INVENTORY, self._settings(traffic_class=128))
        self.assertIn('NIC_TRAFFIC_CLASS=128', phdl.cmd_lists[0][0])

    def test_staging_failure_is_reported_without_running(self):
        phdl = _Phdl(['nodeA', 'nodeB'], stage_ok=False)
        matrix, _, problems = nic_runner.run_matrix(_orch(phdl), INVENTORY, self._settings())

        self.assertEqual(matrix, {})
        self.assertEqual(len(problems), 2)
        self.assertEqual(phdl.cmd_lists, [], 'nothing should run without a transfer file')

    def test_message_size_is_passed_as_the_transferbench_size_argument(self):
        phdl = _Phdl(['nodeA', 'nodeB'], run_output={'nodeA': _results(2), 'nodeB': _worker_output()})
        nic_runner.run_matrix(_orch(phdl), INVENTORY, self._settings(advanced={'message_size': '64M'}))
        command = phdl.cmd_lists[0][0]
        self.assertRegex(command, r'cvs_topo_nic_\w+ 64M', 'size must follow the transfer file as argv')

    def test_ranks_stay_aligned_when_a_reachable_node_has_no_backend_nics(self):
        # nodeB is reachable but has nothing to measure. If the transfer file
        # numbered ranks over the inventory while the launcher numbered them
        # over reachable hosts, 'R1' would mean nodeC in the file and nodeB on
        # the wire, and every measurement would name the wrong host.
        phdl = _Phdl(['nodeA', 'nodeB', 'nodeC'], run_output={'nodeA': _results(2), 'nodeC': _worker_output()})
        inventory = {'nodeA': INVENTORY['nodeA'], 'nodeC': INVENTORY['nodeB']}
        _, pairs, _ = nic_runner.run_matrix(_orch(phdl), inventory, self._settings())

        rank_of = {p['src_node']: p['src_rank'] for p in pairs}
        self.assertEqual(rank_of, {'nodeA': 0, 'nodeC': 1})
        run_cmds = phdl.cmd_lists[0]
        # Commands are positional against reachable_hosts: A, B, C.
        self.assertIn('TB_RANK=0', run_cmds[0])
        self.assertEqual(run_cmds[1], 'true', 'a node with no NICs must not be given a rank')
        self.assertIn('TB_RANK=1', run_cmds[2])
        self.assertIn('TB_NUM_RANKS=2', run_cmds[2])

    def test_nothing_to_measure_on_a_single_node(self):
        phdl = _Phdl(['nodeA'])
        matrix, pairs, problems = nic_runner.run_matrix(_orch(phdl), {'nodeA': INVENTORY['nodeA']}, self._settings())
        self.assertEqual((matrix, pairs, problems), ({}, [], []))

    def test_output_that_does_not_match_the_transfer_file_is_reported_not_raised(self):
        # Clean exit recovered (so the sentinel check passes), but TransferBench's
        # own output does not match the transfer file. Raising here would
        # abandon a run of tens of minutes: the deck is never recorded and the
        # problems collected so far are lost.
        bad_output = f'no results at all\n{multirank.EXIT_SENTINEL}=0\n'
        phdl = _Phdl(['nodeA', 'nodeB'], run_output={'nodeA': bad_output, 'nodeB': _worker_output()})
        matrix, pairs, problems = nic_runner.run_matrix(_orch(phdl), INVENTORY, self._settings())

        self.assertEqual(matrix, {})
        self.assertTrue(pairs)
        self.assertTrue(any('could not be matched' in p for p in problems), problems)
        self.assertTrue(phdl.removed, 'the staged files must still be cleaned up')

    def test_missing_exit_sentinel_is_reported_as_a_problem_not_treated_as_success(self):
        # dispatch_multi_rank's own contract: non-empty output is not proof the
        # run finished. No sentinel at all must not reach parse_results.
        phdl = _Phdl(
            ['nodeA', 'nodeB'], run_output={'nodeA': 'Executor: Rank 0 NIC 0 | 94.36 GB/s\n', 'nodeB': _worker_output()}
        )
        matrix, _, problems = nic_runner.run_matrix(_orch(phdl), INVENTORY, self._settings())

        self.assertEqual(matrix, {})
        self.assertIn('did not report an exit status', problems[0])
        self.assertIn('nodeA', problems[0], 'the rank that failed must be named')
        self.assertTrue(phdl.removed, 'staged files must still be cleaned up')

    def test_nonzero_exit_is_reported_as_a_problem(self):
        phdl = _Phdl(['nodeA', 'nodeB'], run_output={'nodeA': _results(2, exit_code=1), 'nodeB': _worker_output()})
        matrix, _, problems = nic_runner.run_matrix(_orch(phdl), INVENTORY, self._settings())

        self.assertEqual(matrix, {})
        self.assertIn('exited 1', problems[0])
        self.assertTrue(phdl.removed, 'staged files must still be cleaned up')


class TestValidateMessageSize(unittest.TestCase):
    def test_plain_and_suffixed_sizes_are_accepted(self):
        for good in ('64M', '1024', '2G', '512k'):
            self.assertEqual(nic_runner.validate_message_size(good), good.strip())

    def test_non_ascii_digits_are_refused(self):
        # \d matches Unicode digits, which TransferBench cannot parse; the
        # failure belongs at config load, not mid-run on every node.
        with self.assertRaises(ValueError):
            nic_runner.validate_message_size('٥M')

    def test_shell_metacharacters_and_junk_are_refused(self):
        for bad in ('64M; rm -rf /', '64 M', '', 'M', '64X', '64M\nrm -rf /'):
            with self.assertRaises(ValueError):
                nic_runner.validate_message_size(bad)


class TestDispatchRouting(unittest.TestCase):
    """The ranks must run wherever the files were staged."""

    def test_ranks_run_through_the_public_interface_not_the_host_handle(self):
        # orch.all is not container-aware: dispatching through it would run the
        # ranks on the host while their transfer file sits inside a container.
        phdl = _Phdl(['nodeA', 'nodeB'], run_output={'nodeA': _results(2), 'nodeB': _worker_output()})
        orch = _orch(phdl)
        nic_runner.run_matrix(orch, INVENTORY, nic_runner.build_settings({'coverage': 'full'}))
        orch.all.exec_cmd_list.assert_not_called()
        orch.all.exec.assert_not_called()
        self.assertTrue(orch.exec_cmd_list.called)


class TestPartialStaging(unittest.TestCase):
    def test_a_rank_without_a_staged_file_stops_the_run_cleanly(self):
        # Every rank reads its own copy, and the pairs are numbered against
        # this rank set, so a partial stage cannot simply run smaller.
        phdl = _Phdl(['nodeA', 'nodeB'])

        def stage_only_nodeA(cmd, **kwargs):
            return {
                'nodeA': {'output': f'{staging.PATH_MARKER}|/tmp/cvs_topo_nic_A', 'exit_code': 0},
                'nodeB': {'output': '', 'exit_code': 1},
            }

        orch = _orch(phdl)
        orch.exec.side_effect = stage_only_nodeA
        matrix, pairs, problems = nic_runner.run_matrix(orch, INVENTORY, nic_runner.build_settings({}))

        self.assertEqual(matrix, {})
        self.assertTrue(pairs)
        self.assertTrue(any('staging incomplete' in p for p in problems), problems)
        self.assertEqual(phdl.cmd_lists, [], 'nothing may be dispatched against a partial stage')
        self.assertTrue(phdl.removed, 'the file that did stage must be cleaned up')


class TestResolveTimeout(unittest.TestCase):
    """A fixed timeout cannot track the work; quick coverage on a big cluster
    measures far more pairs than full coverage on a small one."""

    def test_an_unset_timeout_scales_with_the_pair_count(self):
        small = nic_runner.resolve_timeout(None, 128)
        large = nic_runner.resolve_timeout(None, 8064)
        self.assertGreater(large, small)
        self.assertGreaterEqual(large, 8064, 'must allow at least a second per pair')

    def test_a_tiny_run_still_gets_a_usable_floor(self):
        self.assertEqual(nic_runner.resolve_timeout(None, 1), nic_runner.MIN_RUN_TIMEOUT)

    def test_quick_coverage_on_a_large_cluster_is_covered(self):
        # 64 nodes x 8 NICs in quick mode is 8064 pairs, which a fixed
        # half-hour or ninety-minute timeout would kill part-way through.
        self.assertGreater(nic_runner.resolve_timeout(None, 8064), 8064 * 1.14)

    def test_a_configured_timeout_is_honoured_and_a_short_one_warns(self):
        with self.assertLogs(nic_runner.log, level='WARNING') as captured:
            self.assertEqual(nic_runner.resolve_timeout(60, 8064), 60)
        self.assertIn('may not cover', ' '.join(captured.output))

    def test_a_generous_configured_timeout_does_not_warn(self):
        self.assertEqual(nic_runner.resolve_timeout(99999, 128), 99999)


class TestIbPortReachesTheCommand(unittest.TestCase):
    def test_the_selected_port_is_passed_to_transferbench(self):
        # TransferBench defaults IB_PORT_NUMBER to 1; a cluster up on port 2
        # would otherwise be measured on a down link.
        phdl = _Phdl(['nodeA', 'nodeB'], run_output={'nodeA': _results(2), 'nodeB': _worker_output()})
        nic_runner.run_matrix(_orch(phdl), INVENTORY, nic_runner.build_settings({}), ib_port=2)
        self.assertIn('IB_PORT_NUMBER=2', phdl.cmd_lists[0][0])

    def test_no_port_is_forced_when_none_was_selected(self):
        self.assertNotIn('IB_PORT_NUMBER', nic_runner.build_run_env(nic_runner.build_settings({})))

    def test_the_selected_port_wins_over_the_same_key_in_transferbench_env(self):
        # transferbench_env is exported ahead of the binary while the selected
        # port is a command-local assignment, so the selection takes effect.
        # Were that order reversed, a stale configured port would silently
        # measure the link CVS deliberately ruled out.
        settings = nic_runner.build_settings({'transferbench_env': {'IB_PORT_NUMBER': '1'}})
        phdl = _Phdl(['nodeA', 'nodeB'], run_output={'nodeA': _results(2), 'nodeB': _worker_output()})
        nic_runner.run_matrix(_orch(phdl), INVENTORY, settings, ib_port=2)
        command = phdl.cmd_lists[0][0]
        self.assertIn('IB_PORT_NUMBER=2', command)
        self.assertLess(
            command.index('export IB_PORT_NUMBER=1'),
            command.index('IB_PORT_NUMBER=2'),
            'the selected port must be the assignment nearest the binary',
        )


class TestThresholdValidation(unittest.TestCase):
    """flag_outliers multiplies by this, so an unvalidated value raises only
    after the whole matrix has been measured."""

    def test_a_non_numeric_threshold_is_refused_at_load(self):
        for bad in ('ninety', None, [90], True):
            with self.assertRaises(ValueError):
                nic_runner.build_settings({'flag_below_pct_of_median': bad})

    def test_an_out_of_range_or_non_finite_threshold_is_refused(self):
        for bad in (0, -5, 101, float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                nic_runner.build_settings({'flag_below_pct_of_median': bad})

    def test_sensible_thresholds_pass(self):
        for good in (90, 99.5, 100, 1):
            self.assertEqual(
                nic_runner.build_settings({'flag_below_pct_of_median': good})['flag_below_pct_of_median'], good
            )


class TestTimeoutTracksTheWorkload(unittest.TestCase):
    def _settings(self, **advanced):
        return nic_runner.build_settings({'advanced': advanced})

    def test_more_iterations_buy_more_time(self):
        base = self._settings(iterations=10)
        heavy = self._settings(iterations=1000)
        self.assertGreater(
            nic_runner.resolve_timeout(None, 1920, heavy),
            nic_runner.resolve_timeout(None, 1920, base) * 10,
        )

    def test_a_larger_message_buys_more_time(self):
        small = self._settings(message_size='64M')
        large = self._settings(message_size='1G')
        self.assertGreater(
            nic_runner.resolve_timeout(None, 1920, large),
            nic_runner.resolve_timeout(None, 1920, small),
        )

    def test_a_lighter_workload_never_drops_below_the_calibrated_allowance(self):
        light = self._settings(iterations=1, warmup_iterations=0, message_size='1K')
        self.assertEqual(
            nic_runner.resolve_timeout(None, 1920, light),
            nic_runner.resolve_timeout(None, 1920, None),
        )


class TestCountSettingsValidation(unittest.TestCase):
    """Same class as the threshold: these reach arithmetic and the command."""

    def test_non_numeric_counts_are_refused_at_load(self):
        for key in ('queue_pairs', 'iterations', 'warmup_iterations'):
            for bad in ('ten', None, 1.5, True):
                with self.assertRaises(ValueError, msg=f'{key}={bad!r}'):
                    nic_runner.build_settings({'advanced': {key: bad}})

    def test_counts_below_their_floor_are_refused(self):
        for key in ('queue_pairs', 'iterations'):
            with self.assertRaises(ValueError):
                nic_runner.build_settings({'advanced': {key: 0}})
        with self.assertRaises(ValueError):
            nic_runner.build_settings({'advanced': {'warmup_iterations': -1}})

    def test_zero_warmups_are_allowed(self):
        self.assertEqual(nic_runner.build_settings({'advanced': {'warmup_iterations': 0}})['warmup_iterations'], 0)


class TestRemainingSettingsValidation(unittest.TestCase):
    """Second instances of the threshold class: both reached a later crash."""

    def test_an_unknown_coverage_is_refused_at_load_not_after_discovery(self):
        with self.assertRaises(ValueError):
            nic_runner.build_settings({'coverage': 'fll'})
        for good in ('full', 'quick', 'auto'):
            self.assertEqual(nic_runner.build_settings({'coverage': good})['coverage'], good)

    def test_a_non_numeric_timeout_is_refused_at_load(self):
        for bad in ('soon', [1], float('nan'), 0, -5, True):
            with self.assertRaises(ValueError):
                nic_runner.build_settings({'advanced': {'timeout': bad}})

    def test_an_absent_timeout_still_means_derive_it(self):
        self.assertIsNone(nic_runner.build_settings({})['timeout'])
        self.assertEqual(nic_runner.build_settings({'advanced': {'timeout': 900}})['timeout'], 900)


class TestNicFilterValidation(unittest.TestCase):
    def test_a_non_string_filter_is_refused(self):
        for bad in (['ionic'], 5, {'a': 1}):
            with self.assertRaises(ValueError):
                nic_runner.build_settings({'nic_filter': bad})

    def test_absent_or_empty_means_no_filter(self):
        self.assertIsNone(nic_runner.build_settings({})['nic_filter'])
        self.assertIsNone(nic_runner.build_settings({'nic_filter': ''})['nic_filter'])
        self.assertNotIn('TB_NIC_FILTER', nic_runner.build_run_env(nic_runner.build_settings({'nic_filter': ''})))

    def test_a_pattern_still_reaches_the_environment(self):
        env = nic_runner.build_run_env(nic_runner.build_settings({'nic_filter': '^(rdma0)$'}))
        self.assertEqual(env['TB_NIC_FILTER'], '^(rdma0)$')


class TestMessageSizeMatchesTheToolsContract(unittest.TestCase):
    """TransferBench's own usage text: a multiple of 4 bytes, and 0 sweeps a
    range of sizes rather than measuring one."""

    def test_a_count_that_is_not_a_multiple_of_four_is_refused(self):
        for bad in ('1', '2', '6', '1023'):
            with self.assertRaises(ValueError, msg=bad):
                nic_runner.validate_message_size(bad)

    def test_zero_is_refused_because_it_sweeps_a_range(self):
        with self.assertRaises(ValueError):
            nic_runner.validate_message_size('0')

    def test_zero_is_refused_whatever_the_suffix(self):
        # 0 makes TransferBench sweep a range of sizes; 0M is the same zero,
        # and it also collapses the timeout estimate's workload factor.
        for bad in ('0', '0K', '0M', '0G'):
            with self.assertRaises(ValueError, msg=f'{bad} must be refused'):
                nic_runner.validate_message_size(bad)

    def test_suffixed_and_aligned_sizes_pass(self):
        for good in ('64M', '1G', '512K', '1024', '4'):
            self.assertEqual(nic_runner.validate_message_size(good), good)


class TestDerivedTimeoutIsBounded(unittest.TestCase):
    def test_an_absurd_workload_does_not_yield_an_unbounded_timeout(self):
        # The largest workload the validator will accept, on a cluster-sized
        # pair count: the estimate must still land on the cap.
        st = nic_runner.build_settings({'advanced': {'message_size': '1024G', 'iterations': 10000}})
        self.assertEqual(nic_runner.resolve_timeout(None, 100000, st), nic_runner.MAX_DERIVED_TIMEOUT)

    def test_a_size_too_large_to_estimate_with_is_refused_at_load(self):
        # Unbounded digits reached a float division that raised OverflowError
        # and took the run down instead of reaching the cap above.
        with self.assertRaises(ValueError):
            nic_runner.build_settings({'advanced': {'message_size': '9' * 400 + 'G'}})

    def test_an_explicit_timeout_is_still_honoured_past_the_cap(self):
        big = nic_runner.MAX_DERIVED_TIMEOUT * 3
        self.assertEqual(nic_runner.resolve_timeout(big, 1920, nic_runner.build_settings({})), big)


class TestALaunchRefusalIsReportedNotRaised(unittest.TestCase):
    """A refusal that escapes run_matrix skips the caller's publish step, so
    the user gets a traceback and no deck -- the failure the parse_results
    catch exists to prevent, by a different door."""

    def test_a_capacity_shortfall_comes_back_as_a_problem(self):
        phdl = _Phdl(['nodeA', 'nodeB'], run_output={'nodeA': '', 'nodeB': _worker_output()})
        with patch.object(
            nic_runner.multirank,
            'dispatch_multi_rank',
            side_effect=nic_runner.multirank.LaunchCapacityError('only 2 of 4 shards can run at once'),
        ):
            matrix, pairs, problems = nic_runner.run_matrix(
                _orch(phdl), INVENTORY, nic_runner.build_settings({}), ib_port=1
            )
        self.assertEqual(matrix, {})
        self.assertTrue(pairs, 'the planned pairs must still be reported')
        self.assertIn('only 2 of 4 shards can run at once', '; '.join(problems))

    def test_the_staged_files_are_still_removed(self):
        phdl = _Phdl(['nodeA', 'nodeB'], run_output={'nodeA': '', 'nodeB': _worker_output()})
        with patch.object(
            nic_runner.multirank,
            'dispatch_multi_rank',
            side_effect=nic_runner.multirank.LaunchCapacityError('no capacity'),
        ):
            nic_runner.run_matrix(_orch(phdl), INVENTORY, nic_runner.build_settings({}), ib_port=1)
        self.assertTrue(phdl.removed, 'the staged file must not be left behind')


class TestTheCapCeasesAdvisingWhatTheUserAlreadyDid(unittest.TestCase):
    def test_no_cap_warning_when_a_timeout_is_configured(self):
        # The advice is "set advanced.timeout explicitly"; it has nothing to
        # say to someone who did.
        settings = nic_runner.build_settings({'advanced': {'message_size': '1G', 'iterations': 1000}})
        with self.assertLogs(nic_runner.log, level='WARNING') as captured:
            nic_runner.resolve_timeout(600, 10**9, settings)
        self.assertNotIn('set advanced.timeout explicitly', ' '.join(captured.output))

    def test_the_cap_still_warns_when_the_timeout_is_derived(self):
        settings = nic_runner.build_settings({'advanced': {'message_size': '1G', 'iterations': 1000}})
        with self.assertLogs(nic_runner.log, level='WARNING') as captured:
            nic_runner.resolve_timeout(None, 10**9, settings)
        self.assertIn('set advanced.timeout explicitly', ' '.join(captured.output))

    def test_an_absurd_estimate_is_reported_on_a_human_scale(self):
        self.assertIn('days', nic_runner._duration(9216000000000000000000000))
        self.assertEqual(nic_runner._duration(60), '60s')


class TestAConfiguredTimeoutIsJudgedAgainstTheWork(unittest.TestCase):
    """MIN_RUN_TIMEOUT is padding for the timeout the suite derives itself.
    Measuring a deliberate cap against it warns on small runs that are
    nowhere near it."""

    def test_a_small_run_with_a_deliberate_cap_does_not_warn(self):
        st = nic_runner.build_settings({})
        with self.assertNoLogs(nic_runner.log, level='WARNING'):
            self.assertEqual(nic_runner.resolve_timeout(300, 4, st), 300)

    def test_a_cap_that_really_cannot_cover_the_work_still_warns(self):
        st = nic_runner.build_settings({})
        with self.assertLogs(nic_runner.log, level='WARNING') as captured:
            nic_runner.resolve_timeout(60, 8064, st)
        self.assertIn('may not cover', ' '.join(captured.output))

    def test_the_derived_default_still_has_its_floor(self):
        self.assertEqual(nic_runner.resolve_timeout(None, 4, nic_runner.build_settings({})), nic_runner.MIN_RUN_TIMEOUT)

    def test_the_work_estimate_is_unfloored(self):
        self.assertLess(nic_runner.work_estimate(4, nic_runner.build_settings({})), nic_runner.MIN_RUN_TIMEOUT)


class TestCountsAreBoundedAbove(unittest.TestCase):
    def test_an_absurd_queue_pair_count_is_refused(self):
        # It reaches the transfer file unmediated; nothing downstream caps it.
        with self.assertRaises(ValueError):
            nic_runner.build_settings({'advanced': {'queue_pairs': 10**9}})

    def test_a_realistic_count_still_passes(self):
        self.assertEqual(nic_runner.build_settings({'advanced': {'queue_pairs': 8}})['queue_pairs'], 8)


class TestStagingFailuresAreAttributedToTheRightHost(unittest.TestCase):
    """Staging runs on every reachable host. A host with no rank takes no
    part in the run, so quoting its failure against a ranked node sends the
    user to a machine that is fine."""

    def test_an_unranked_hosts_staging_failure_is_not_a_run_problem(self):
        # nodeC has no backend NIC, so it is never ranked; its full disk is
        # not this run's coverage problem.
        phdl = _Phdl(
            ['nodeA', 'nodeB', 'nodeC'],
            run_output={'nodeA': _results(2), 'nodeB': _worker_output(), 'nodeC': _worker_output()},
        )
        inventory = dict(INVENTORY)
        with patch.object(
            nic_runner.staging,
            'stage_file',
            return_value=(
                {'nodeA': '/tmp/a', 'nodeB': '/tmp/b'},
                {'nodeC': 'could not create staged file: no space left on device'},
            ),
        ):
            _matrix, _pairs, problems = nic_runner.run_matrix(
                _orch(phdl), inventory, nic_runner.build_settings({}), ib_port=1
            )
        self.assertEqual(problems, [], f'nodeC has no rank; got {problems}')

    def test_a_ranked_hosts_staging_failure_is_still_reported(self):
        phdl = _Phdl(['nodeA', 'nodeB'], run_output={'nodeA': '', 'nodeB': _worker_output()})
        with patch.object(
            nic_runner.staging,
            'stage_file',
            return_value=({'nodeA': '/tmp/a'}, {'nodeB': 'could not create staged file'}),
        ):
            _matrix, _pairs, problems = nic_runner.run_matrix(
                _orch(phdl), INVENTORY, nic_runner.build_settings({}), ib_port=1
            )
        self.assertTrue(any('nodeB' in problem for problem in problems), problems)


class TestEveryRanksCompletionIsChecked(unittest.TestCase):
    """Rank 0 prints the table, so its sentinel is the one that is easy to
    look at. A worker that dies after its transfers leaves rank 0 with a
    complete-looking result, and accepting it reports bandwidth measured
    against a process that was not there at the end."""

    def test_a_worker_that_exits_nonzero_is_not_accepted(self):
        phdl = _Phdl(['nodeA', 'nodeB'], run_output={'nodeA': _results(2), 'nodeB': _worker_output(139)})
        matrix, _pairs, problems = nic_runner.run_matrix(
            _orch(phdl), INVENTORY, nic_runner.build_settings({}), ib_port=1
        )
        self.assertEqual(matrix, {}, 'a crashed worker must not yield a passing matrix')
        self.assertIn('nodeB', '; '.join(problems))
        self.assertIn('139', '; '.join(problems))

    def test_a_worker_with_no_sentinel_is_not_accepted(self):
        phdl = _Phdl(['nodeA', 'nodeB'], run_output={'nodeA': _results(2), 'nodeB': ''})
        matrix, _pairs, problems = nic_runner.run_matrix(
            _orch(phdl), INVENTORY, nic_runner.build_settings({}), ib_port=1
        )
        self.assertEqual(matrix, {})
        self.assertIn('did not report an exit status', '; '.join(problems))

    def test_every_rank_clean_is_still_accepted(self):
        phdl = _Phdl(['nodeA', 'nodeB'], run_output={'nodeA': _results(2), 'nodeB': _worker_output()})
        matrix, _pairs, _problems = nic_runner.run_matrix(
            _orch(phdl), INVENTORY, nic_runner.build_settings({}), ib_port=1
        )
        self.assertTrue(matrix)


class TestCleanupNeverCostsTheResult(unittest.TestCase):
    """_report_cleanup runs in a finally. A transport fault while tidying up
    must not discard a complete measurement or replace the dispatch error."""

    def test_a_raising_cleanup_keeps_the_matrix(self):
        phdl = _Phdl(['nodeA', 'nodeB'], run_output={'nodeA': _results(2), 'nodeB': _worker_output()})
        with patch.object(nic_runner.staging, 'remove_files', side_effect=RuntimeError('transport died')):
            matrix, _pairs, problems = nic_runner.run_matrix(
                _orch(phdl), INVENTORY, nic_runner.build_settings({}), ib_port=1
            )
        self.assertTrue(matrix, 'a complete measurement must survive a failed cleanup')
        self.assertIn('could not be removed', '; '.join(problems))

    def test_a_raising_cleanup_does_not_replace_the_dispatch_error(self):
        phdl = _Phdl(['nodeA', 'nodeB'], run_output={'nodeA': '', 'nodeB': ''})
        with (
            patch.object(
                nic_runner.multirank, 'dispatch_multi_rank', side_effect=nic_runner.multirank.RankSetChanged('gone')
            ),
            patch.object(nic_runner.staging, 'remove_files', side_effect=RuntimeError('transport died')),
        ):
            _matrix, _pairs, problems = nic_runner.run_matrix(
                _orch(phdl), INVENTORY, nic_runner.build_settings({}), ib_port=1
            )
        self.assertIn('gone', '; '.join(problems), 'the dispatch refusal must still be reported')


class TestAPrunedHostDoesNotDiscardTheMatrix(unittest.TestCase):
    """The parallel layer appends every host it pruned to the result dict,
    carrying an unreachable marker and no rank. Judging completion over
    whatever the dispatch returned reads that as a rank that failed, and
    throws away a matrix every real rank completed."""

    @staticmethod
    def _dispatch_with_stray(per_node_result):
        def fake(orch, command_for_rank, **kwargs):
            return per_node_result

        return fake

    def test_an_unreachable_stray_entry_is_not_read_as_a_failed_rank(self):
        phdl = _Phdl(['nodeA', 'nodeB'], run_output={})
        stray = {
            'nodeA': {'rank': 0, 'output': _results(2)},
            'nodeB': {'rank': 1, 'output': _worker_output()},
            'nodeC': {'rank': None, 'output': '\nABORT: Host Unreachable Error'},
        }
        with patch.object(nic_runner.multirank, 'dispatch_multi_rank', side_effect=self._dispatch_with_stray(stray)):
            matrix, _pairs, problems = nic_runner.run_matrix(
                _orch(phdl), INVENTORY, nic_runner.build_settings({}), ib_port=1
            )
        self.assertTrue(matrix, f'every real rank finished; got problems {problems}')
        self.assertNotIn('nodeC', '; '.join(problems))

    def test_a_rank_that_returned_no_record_at_all_is_still_caught(self):
        phdl = _Phdl(['nodeA', 'nodeB'], run_output={})
        missing = {'nodeA': {'rank': 0, 'output': _results(2)}}
        with patch.object(nic_runner.multirank, 'dispatch_multi_rank', side_effect=self._dispatch_with_stray(missing)):
            matrix, _pairs, problems = nic_runner.run_matrix(
                _orch(phdl), INVENTORY, nic_runner.build_settings({}), ib_port=1
            )
        self.assertEqual(matrix, {})
        self.assertIn('nodeB', '; '.join(problems))


class TestCleanupProblemsSurviveEveryReturn(unittest.TestCase):
    """A return value is built before the finally runs, so appending to
    problems there is discarded on any path that returns from inside the
    try -- taking the "remove by hand" paths with it."""

    def test_a_refused_dispatch_still_reports_leaked_files(self):
        phdl = _Phdl(['nodeA', 'nodeB'], run_output={})
        with (
            patch.object(
                nic_runner.multirank,
                'dispatch_multi_rank',
                side_effect=nic_runner.multirank.RankSetChanged('nodeB went away'),
            ),
            patch.object(nic_runner.staging, 'remove_files', return_value=['nodeA']),
        ):
            _matrix, _pairs, problems = nic_runner.run_matrix(
                _orch(phdl), INVENTORY, nic_runner.build_settings({}), ib_port=1
            )
        joined = '; '.join(problems)
        self.assertIn('nodeB went away', joined, 'the refusal must still be reported')
        self.assertIn('could not be removed', joined, 'and so must the files left behind')

    def test_cleanup_runs_exactly_once_on_the_refusal_path(self):
        phdl = _Phdl(['nodeA', 'nodeB'], run_output={})
        with (
            patch.object(
                nic_runner.multirank, 'dispatch_multi_rank', side_effect=nic_runner.multirank.RankSetChanged('x')
            ),
            patch.object(nic_runner.staging, 'remove_files', return_value=[]) as remove,
        ):
            nic_runner.run_matrix(_orch(phdl), INVENTORY, nic_runner.build_settings({}), ib_port=1)
        self.assertEqual(remove.call_count, 1)


if __name__ == '__main__':
    unittest.main()
