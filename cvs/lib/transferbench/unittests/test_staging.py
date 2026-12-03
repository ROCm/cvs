"""Unit tests for staging a generated TransferBench input file.

All fixtures are synthetic: generic node names and temp paths.
"""

import os
import shutil
import sys
import tempfile
import unittest
from unittest.mock import MagicMock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..', '..'))

from cvs.lib.transferbench import staging
from cvs.unittests.support import run_trusted


def _make_orch(reachable_hosts, exec_result=None, cmd_list_result=None):
    """orch.exec/orch.exec_cmd_list are what staging must call; orch.all is the
    legacy phdl path, kept distinct so a test can assert staging never touches it."""
    orch = MagicMock()
    orch.exec.return_value = exec_result or {}
    orch.exec_cmd_list.return_value = cmd_list_result or {}
    orch.all = MagicMock()
    orch.all.reachable_hosts = list(reachable_hosts)
    return orch


def _ok(path, banner=False):
    """A successful stage echoes the path behind a marker, after any banner."""
    prefix = '*** WELCOME ***\nLast login: never\n' if banner else ''
    return {'output': f'{prefix}{staging.PATH_MARKER}|{path}', 'exit_code': 0}


class TestStageFile(unittest.TestCase):
    def test_rejects_prefix_that_could_alter_the_command(self):
        orch = _make_orch(['nodeA'])
        for bad in ['tb;rm -rf /', 'tb file', 'tb$(id)', '', 'tb`id`', None]:
            with self.assertRaises(ValueError):
                staging.stage_file(orch, 'content', bad)
        orch.exec.assert_not_called()

    def test_rejects_non_string_content(self):
        orch = _make_orch(['nodeA'])
        with self.assertRaises(ValueError):
            staging.stage_file(orch, ['line'], 'cvs_tb_')

    def test_creates_a_private_file_and_returns_its_path(self):
        orch = _make_orch(
            ['nodeA', 'nodeB'], exec_result={'nodeA': _ok('/tmp/cvs_tb_abc'), 'nodeB': _ok('/tmp/cvs_tb_def')}
        )
        paths, failures = staging.stage_file(orch, '1 4 (R0G0->R0I0.0->R1G0)\n', 'cvs_tb_')

        self.assertEqual(paths, {'nodeA': '/tmp/cvs_tb_abc', 'nodeB': '/tmp/cvs_tb_def'})
        self.assertEqual(failures, {})
        cmd = orch.exec.call_args[0][0]
        self.assertIn('umask 077', cmd)
        self.assertIn('mktemp -p "${TMPDIR:-/tmp}" cvs_tb_XXXXXXXXXX', cmd)

    def test_runs_through_the_orchestrators_public_exec_not_the_legacy_handle(self):
        # orch.all.exec bypasses the container under the container orchestrator
        # (it is the bare-host phdl, inherited unmodified by ContainerOrchestrator);
        # staging must go through orch.exec so it runs wherever TransferBench runs.
        orch = _make_orch(['nodeA'], exec_result={'nodeA': _ok('/tmp/cvs_tb_abc')})
        staging.stage_file(orch, 'x', 'cvs_tb_')
        orch.exec.assert_called_once()
        orch.all.exec.assert_not_called()

    def test_content_with_shell_metacharacters_is_quoted(self):
        orch = _make_orch(['nodeA'], exec_result={'nodeA': _ok('/tmp/cvs_tb_abc')})
        staging.stage_file(orch, '$(touch /tmp/pwned)`id`\n', 'cvs_tb_')
        cmd = orch.exec.call_args[0][0]
        self.assertIn("'$(touch /tmp/pwned)`id`", cmd)

    def test_content_with_shell_metacharacters_cannot_execute(self):
        # A string match on the rendered command proves it looks quoted, not
        # that it is safe to run; actually running it is the real proof.
        workdir = tempfile.mkdtemp()
        try:
            witness = os.path.join(workdir, 'injected')
            hostile = f'$(touch {witness})`touch {witness}`\n'
            orch = _make_orch(['nodeA'], exec_result={'nodeA': _ok(os.path.join(workdir, 'cvs_tb_abc'))})
            staging.stage_file(orch, hostile, 'cvs_tb_')
            cmd = orch.exec.call_args[0][0]

            run_trusted(['bash', '-c', cmd], capture_output=True, text=True, env=dict(os.environ, TMPDIR=workdir))
            self.assertFalse(os.path.exists(witness), f'content executed via: {cmd}')
        finally:
            shutil.rmtree(workdir, ignore_errors=True)

    def test_write_failure_after_mktemp_leaves_no_orphaned_file(self):
        # mktemp can succeed and the write still fail (e.g. a quota); without
        # the trap, that leaves an untracked file the caller never learns of
        # and can never clean up.
        workdir = tempfile.mkdtemp()
        try:
            orch = _make_orch(['nodeA'], exec_result={'nodeA': _ok(os.path.join(workdir, 'cvs_tb_abc'))})
            staging.stage_file(orch, 'x' * 1000, 'cvs_tb_')
            cmd = orch.exec.call_args[0][0]

            # ulimit -f 0 forces the printf write to fail after mktemp has
            # already created the file, the same failure a real quota causes.
            result = run_trusted(
                ['bash', '-c', f'ulimit -f 0; {cmd}'],
                capture_output=True,
                text=True,
                env=dict(os.environ, TMPDIR=workdir),
            )
            self.assertNotEqual(result.returncode, 0)
            orphans = [name for name in os.listdir(workdir) if name.startswith('cvs_tb_')]
            self.assertEqual(orphans, [], f'orphaned file(s) left behind: {orphans}')
        finally:
            shutil.rmtree(workdir, ignore_errors=True)

    def test_nonzero_exit_is_reported_not_raised(self):
        orch = _make_orch(
            ['nodeA', 'nodeB'], exec_result={'nodeA': _ok('/tmp/cvs_tb_abc'), 'nodeB': {'output': '', 'exit_code': 1}}
        )
        paths, failures = staging.stage_file(orch, 'x', 'cvs_tb_')

        self.assertEqual(list(paths), ['nodeA'])
        self.assertIn('nodeB', failures)

    def test_path_outside_the_expected_shape_is_rejected(self):
        # A newline is not in this list because the marked record is read a
        # line at a time, so an embedded newline cannot reach the validator.
        bad_paths = ['relative/cvs_tb_abc', '/tmp/other_file', '/tmp/wrong_prefix_abc', '']
        for bad in bad_paths:
            orch = _make_orch(['nodeA'], exec_result={'nodeA': _ok(bad)})
            paths, failures = staging.stage_file(orch, 'x', 'cvs_tb_')
            self.assertEqual(paths, {}, f'accepted bad path {bad!r}')
            self.assertIn('nodeA', failures)

    def test_login_banner_before_the_path_is_ignored(self):
        orch = _make_orch(['nodeA'], exec_result={'nodeA': _ok('/tmp/cvs_tb_abc', banner=True)})
        paths, failures = staging.stage_file(orch, 'x', 'cvs_tb_')

        self.assertEqual(paths, {'nodeA': '/tmp/cvs_tb_abc'})
        self.assertEqual(failures, {})

    def test_trailing_output_after_the_path_is_ignored(self):
        noisy = {'output': f'{staging.PATH_MARKER}|/tmp/cvs_tb_abc\nConnection to node closed.', 'exit_code': 0}
        orch = _make_orch(['nodeA'], exec_result={'nodeA': noisy})
        self.assertEqual(staging.stage_file(orch, 'x', 'cvs_tb_')[0], {'nodeA': '/tmp/cvs_tb_abc'})

    def test_output_without_the_marker_is_a_failure(self):
        orch = _make_orch(['nodeA'], exec_result={'nodeA': {'output': '/tmp/cvs_tb_abc', 'exit_code': 0}})
        paths, failures = staging.stage_file(orch, 'x', 'cvs_tb_')
        self.assertEqual(paths, {})
        self.assertIn('nodeA', failures)

    def test_command_marks_the_path_it_echoes(self):
        orch = _make_orch(['nodeA'], exec_result={'nodeA': _ok('/tmp/cvs_tb_abc')})
        staging.stage_file(orch, 'x', 'cvs_tb_')
        self.assertIn(staging.PATH_MARKER, orch.exec.call_args[0][0])

    def test_unreachable_shaped_result_is_a_failure(self):
        orch = _make_orch(['nodeA'], exec_result={'nodeA': '\nABORT: Host Unreachable Error'})
        paths, failures = staging.stage_file(orch, 'x', 'cvs_tb_')
        self.assertEqual(paths, {})
        self.assertIn('nodeA', failures)


class TestRemoveFiles(unittest.TestCase):
    def test_commands_align_with_reachable_hosts_and_skip_unstaged(self):
        orch = _make_orch(
            ['nodeB', 'nodeA'],
            cmd_list_result={'nodeA': f'{staging.REMOVE_SENTINEL}=0', 'nodeB': f'{staging.REMOVE_SENTINEL}=0'},
        )
        staging.remove_files(orch, {'nodeA': '/tmp/cvs_tb_abc'})

        sent = orch.exec_cmd_list.call_args[0][0]
        self.assertEqual(sent[0], 'true')
        self.assertIn('rm -f -- /tmp/cvs_tb_abc', sent[1])

    def test_runs_through_the_orchestrators_public_exec_cmd_list_not_the_legacy_handle(self):
        orch = _make_orch(['nodeA'], cmd_list_result={'nodeA': f'{staging.REMOVE_SENTINEL}=0'})
        staging.remove_files(orch, {'nodeA': '/tmp/cvs_tb_abc'})
        orch.exec_cmd_list.assert_called_once()
        orch.all.exec_cmd_list.assert_not_called()

    def test_confirmed_removal_leaves_nothing_outstanding(self):
        orch = _make_orch(['nodeA'], cmd_list_result={'nodeA': f'{staging.REMOVE_SENTINEL}=0'})
        self.assertEqual(staging.remove_files(orch, {'nodeA': '/tmp/cvs_tb_abc'}), [])

    def test_failed_removal_is_reported(self):
        orch = _make_orch(['nodeA'], cmd_list_result={'nodeA': f'{staging.REMOVE_SENTINEL}=1'})
        self.assertEqual(staging.remove_files(orch, {'nodeA': '/tmp/cvs_tb_abc'}), ['nodeA'])

    def test_missing_output_is_reported(self):
        orch = _make_orch(['nodeA'], cmd_list_result={})
        self.assertEqual(staging.remove_files(orch, {'nodeA': '/tmp/cvs_tb_abc'}), ['nodeA'])

    def test_path_with_a_space_is_quoted(self):
        orch = _make_orch(['nodeA'], cmd_list_result={'nodeA': f'{staging.REMOVE_SENTINEL}=0'})
        staging.remove_files(orch, {'nodeA': '/tmp/dir with space/cvs_tb_abc'})
        sent = orch.exec_cmd_list.call_args[0][0]
        self.assertIn("rm -f -- '/tmp/dir with space/cvs_tb_abc'", sent[0])

    def test_nothing_staged_runs_nothing(self):
        orch = _make_orch(['nodeA'])
        self.assertEqual(staging.remove_files(orch, {}), [])
        orch.exec_cmd_list.assert_not_called()

    def test_every_host_unreachable_still_reports_the_staged_files(self):
        # No removal could be attempted, so the caller must keep the paths for
        # a retry rather than be told nothing is outstanding.
        orch = _make_orch([])
        outstanding = staging.remove_files(orch, {'nodeA': '/tmp/cvs_tb_abc', 'nodeB': '/tmp/cvs_tb_def'})

        self.assertEqual(outstanding, ['nodeA', 'nodeB'])
        orch.exec_cmd_list.assert_not_called()

    def test_host_that_went_unreachable_is_reported_outstanding(self):
        orch = _make_orch(['nodeA'], cmd_list_result={'nodeA': f'{staging.REMOVE_SENTINEL}=0'})
        outstanding = staging.remove_files(orch, {'nodeA': '/tmp/cvs_tb_abc', 'nodeB': '/tmp/cvs_tb_def'})
        self.assertEqual(outstanding, ['nodeB'])


class TestPrefixValidation(unittest.TestCase):
    def test_a_prefix_starting_with_a_hyphen_is_refused(self):
        # Not shell syntax, but mktemp would parse it as its own option.
        with self.assertRaises(ValueError):
            staging.stage_file(MagicMock(), 'body', '-rf')

    def test_ordinary_prefixes_are_still_accepted(self):
        for good in ('cvs_topo_nic_', 'a.b-c', 'X9_'):
            staging._validate_prefix(good)


class TestChunkedStaging(unittest.TestCase):
    """A cluster-sized transfer file exceeds the 128 KiB single-argv cap."""

    def _orch(self, hosts, append_ok=True, remove_ok=True):
        orch = MagicMock()
        orch.all = MagicMock()
        orch.all.reachable_hosts = list(hosts)
        orch.exec.return_value = {h: {'output': f'{staging.PATH_MARKER}|/tmp/cvs_x_{h}', 'exit_code': 0} for h in hosts}
        self.commands = []

        def exec_cmd_list(cmd_list, **kwargs):
            self.commands.append(list(cmd_list))
            joined = ' '.join(cmd_list)
            if 'rm -f --' in joined:
                token = f'{staging.REMOVE_SENTINEL}=0' if remove_ok else f'{staging.REMOVE_SENTINEL}=1'
                return {h: token for h in hosts}
            token = f'{staging.APPEND_SENTINEL}=0' if append_ok else f'{staging.APPEND_SENTINEL}=1'
            return {h: token for h in hosts}

        orch.exec_cmd_list.side_effect = exec_cmd_list
        return orch

    def test_a_large_file_is_written_in_commands_under_the_argv_cap(self):
        orch = self._orch(['n1'])
        paths, failures = staging.stage_file(orch, 'x' * 200_000, 'cvs_x_')
        self.assertEqual(failures, {})
        self.assertEqual(paths, {'n1': '/tmp/cvs_x_n1'})
        issued = [orch.exec.call_args.args[0]] + [c[0] for c in self.commands]
        self.assertGreater(len(issued), 1, 'a 200 KB file must not go in one command')
        self.assertLess(
            max(len(c.encode()) for c in issued),
            staging.MAX_ARG_STRLEN,
            'every rendered command, wrapper included, must fit one argv entry',
        )

    def test_a_small_file_still_takes_exactly_one_command(self):
        orch = self._orch(['n1'])
        staging.stage_file(orch, '1 4 (R0G0->R0I0.0->R1G0)\n', 'cvs_x_')
        self.assertEqual(self.commands, [], 'a small file needs no append round trips')

    def test_a_failed_append_removes_the_partial_file_and_reports_the_host(self):
        orch = self._orch(['n1'], append_ok=False)
        paths, failures = staging.stage_file(orch, 'x' * 200_000, 'cvs_x_')
        self.assertEqual(paths, {})
        self.assertIn('could not write staged file', failures['n1'])
        self.assertTrue(any('rm -f --' in ' '.join(c) for c in self.commands), 'partial file must be removed')

    def test_a_partial_file_that_cannot_be_removed_is_named(self):
        orch = self._orch(['n1'], append_ok=False, remove_ok=False)
        _, failures = staging.stage_file(orch, 'x' * 200_000, 'cvs_x_')
        self.assertIn('could not be removed', failures['n1'])
        self.assertIn('/tmp/cvs_x_n1', failures['n1'])


class TestTheChunkBudgetIsMeasuredOnQuotedBytes(unittest.TestCase):
    """Each chunk is one parallel round across the cluster, so the pieces are
    as large as MAX_ARG_STRLEN allows. Measuring the quoted bytes is what
    makes a large piece safe: the expansion is accounted for, not guessed."""

    def _check(self, content):
        chunks = staging._split_for_argv(content)
        self.assertEqual(''.join(chunks), content, 'content must round-trip')
        for chunk in chunks:
            self.assertLessEqual(staging._quoted_size(chunk), staging.MAX_QUOTED_CONTENT_BYTES)
        return chunks

    def test_a_cluster_sized_transfer_file_takes_few_rounds(self):
        line = '1 4 (R0G1->R0I1.1->R1G1)\n'
        chunks = self._check(line * 15000)
        # Bounded by the SSH exec-request cap, not the kernel argv limit, so
        # the count is higher than the raw argv budget would allow -- still
        # far below the ~24 rounds the old 16 KB budget cost.
        self.assertLess(len(chunks), 20, f'15k pairs should not cost {len(chunks)} cluster-wide rounds')

    def test_content_that_quotes_badly_costs_chunks_not_an_overrun(self):
        self._check("it's " * 40000)

    def test_multibyte_content_is_budgeted_in_bytes_not_codepoints(self):
        # One codepoint is two bytes here, so a codepoint-counted budget would
        # let the command run to twice the cap.
        self._check('\u00fc' * 60000)

    def test_empty_content_still_writes_one_chunk(self):
        self.assertEqual(staging._split_for_argv(''), [''])

    def test_splitting_does_not_re_quote_the_whole_remainder_each_pass(self):
        # Restarting from the whole remainder is quadratic: a 26 MB transfer
        # file would copy and scan gigabytes before the first command is sent.
        seen = []
        real = staging._quoted_size
        try:
            staging._quoted_size = lambda text: (seen.append(len(text)), real(text))[1]
            content = '1 4 (R0G1->R0I1.1->R1G1)\n' * 200000
            chunks = staging._split_for_argv(content)
        finally:
            staging._quoted_size = real
        self.assertEqual(''.join(chunks), content)
        scanned = sum(seen)
        self.assertLess(
            scanned,
            4 * len(content),
            f'quoted {scanned / 1e6:.0f} MB to split {len(content) / 1e6:.0f} MB',
        )

    def test_the_budget_leaves_room_under_max_arg_strlen(self):
        self.assertLess(staging.MAX_QUOTED_CONTENT_BYTES, staging.MAX_ARG_STRLEN)


class TestTheWrapperFitsBesideTheChunk(unittest.TestCase):
    """The budget bounds the chunk; the cap applies to the whole command the
    chunk is embedded in. The headroom between them has to cover the wrapper
    for the largest chunk the budget allows, not just for a small one."""

    def _orch(self, hosts):
        orch = MagicMock()
        orch.all = MagicMock()
        orch.all.reachable_hosts = list(hosts)
        orch.exec.return_value = {h: {'output': f'{staging.PATH_MARKER}|/tmp/cvs_x_{h}', 'exit_code': 0} for h in hosts}
        self.commands = []

        def exec_cmd_list(cmd_list, **kwargs):
            self.commands.append(list(cmd_list))
            return {h: f'{staging.APPEND_SENTINEL}=0' for h in hosts}

        orch.exec_cmd_list.side_effect = exec_cmd_list
        return orch

    def test_a_full_sized_chunk_plus_its_wrapper_stays_under_the_cap(self):
        orch = self._orch(['n1'])
        staging.stage_file(orch, 'a' * staging.MAX_QUOTED_CONTENT_BYTES, 'cvs-tb', timeout=5)
        issued = [cmd for call in self.commands for cmd in call]
        issued += [call.args[0] for call in orch.exec.call_args_list]
        self.assertTrue(issued, 'the staging commands must be observed')
        worst = max(len(cmd.encode()) for cmd in issued)
        self.assertLess(worst, staging.MAX_ARG_STRLEN, f'largest rendered command was {worst} bytes')


class TestAnAbandonedStagingRoundDoesNotLeak(unittest.TestCase):
    """The first command disarms its own EXIT trap once it reports the path.
    From then on the only record of the file is the return value -- which a
    caller never binds if a later round raises."""

    def _orch(self, hosts, append):
        orch = MagicMock()
        orch.all = MagicMock()
        orch.all.reachable_hosts = list(hosts)
        orch.exec.return_value = {
            host: {'output': f'{staging.PATH_MARKER}|/tmp/cvs_topo_nic_{host}', 'exit_code': 0} for host in hosts
        }
        self.removed = []

        def exec_cmd_list(cmd_list, **_kwargs):
            joined = ' '.join(cmd_list)
            if 'rm -f --' in joined:
                self.removed.append(joined)
                return {host: f'{staging.REMOVE_SENTINEL}=0' for host in hosts}
            return append(cmd_list)

        orch.exec_cmd_list.side_effect = exec_cmd_list
        return orch

    @staticmethod
    def _two_chunk_content():
        content = 'x' * (staging.MAX_QUOTED_CONTENT_BYTES + 10)
        assert len(staging._split_for_argv(content)) > 1
        return content

    def test_a_raising_append_removes_the_files_it_already_made(self):
        def boom(_cmd_list):
            raise RuntimeError('container is no longer running')

        orch = self._orch(['n1', 'n2'], boom)
        with self.assertRaises(RuntimeError):
            staging.stage_file(orch, self._two_chunk_content(), 'cvs_topo_nic', timeout=5)
        self.assertTrue(self.removed, 'the staged files must not be left referenced nowhere')
        for host in ('n1', 'n2'):
            self.assertIn(f'/tmp/cvs_topo_nic_{host}', ' '.join(self.removed))

    def test_the_original_error_still_reaches_the_caller(self):
        def boom(_cmd_list):
            raise RuntimeError('container is no longer running')

        orch = self._orch(['n1'], boom)
        with self.assertRaises(RuntimeError) as caught:
            staging.stage_file(orch, self._two_chunk_content(), 'cvs_topo_nic', timeout=5)
        self.assertIn('container is no longer running', str(caught.exception))

    def test_a_cleanup_that_also_fails_names_the_leaked_files(self):
        orch = self._orch(['n1'], lambda _c: (_ for _ in ()).throw(RuntimeError('gone')))
        orch.exec_cmd_list.side_effect = RuntimeError('gone')
        with self.assertLogs(staging.log, level='ERROR') as captured:
            with self.assertRaises(RuntimeError):
                staging.stage_file(orch, self._two_chunk_content(), 'cvs_topo_nic', timeout=5)
        self.assertIn('/tmp/cvs_topo_nic_n1', ' '.join(captured.output))

    def test_a_single_chunk_file_is_unaffected(self):
        orch = self._orch(['n1'], lambda _c: {'n1': f'{staging.APPEND_SENTINEL}=0'})
        paths, failures = staging.stage_file(orch, 'small', 'cvs_topo_nic', timeout=5)
        self.assertEqual(failures, {})
        self.assertEqual(paths, {'n1': '/tmp/cvs_topo_nic_n1'})
        self.assertEqual(self.removed, [], 'nothing to clean up on the happy path')


class TestTheBudgetFitsTheTransportNotJustTheKernel(unittest.TestCase):
    """MAX_ARG_STRLEN is not the binding limit. libssh2 caps an SSH exec
    request near 30 KB, and SSH is the shipped default, so a command sized
    for the kernel is accepted over HTTP and silently too large over SSH."""

    def test_an_expensive_region_does_not_cap_every_later_chunk(self):
        # The seed is a ratio, not the last span: a head that quotes badly
        # would otherwise hold every following chunk down to its size, and
        # each extra chunk is a full cluster-wide round.
        awkward = staging._split_for_argv("'" * 30000 + 'x' * 200000)
        plain = staging._split_for_argv('x' * 230000)
        self.assertLess(
            len(awkward),
            2 * len(plain),
            f'{len(awkward)} chunks for content that needs about {len(plain)}',
        )
        self.assertEqual(''.join(awkward), "'" * 30000 + 'x' * 200000)

    def test_the_budget_is_under_the_ssh_exec_request_cap(self):
        self.assertLess(staging.MAX_QUOTED_CONTENT_BYTES, staging.SSH_EXEC_REQUEST_LIMIT)

    def test_a_default_six_node_matrix_fits_every_transport(self):
        # 6 nodes x 8 NICs is 1920 pairs, inside the auto coverage cap, so
        # this is a supported default run and it has to stage over SSH.
        line = '1 4 (R0G1->R0I1.1->R1G1)\n'
        content = line * (6 * 5 * 8 * 8)
        for chunk in staging._split_for_argv(content):
            self.assertLess(staging._quoted_size(chunk), staging.SSH_EXEC_REQUEST_LIMIT)


if __name__ == '__main__':
    unittest.main()
