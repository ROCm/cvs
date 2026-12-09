"""Unit tests for Spur/container sudo handling in AGFHC health."""

import importlib.util
import json
import os
import signal
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from cvs.core.runtimes.docker import DockerRuntime
from cvs.lib.agfhc_cmd import RECIPE_NAMES


def _load(name, relative):
    path = Path(__file__).resolve().parents[2] / relative
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


agfhc = _load('agfhc_cvs_under_test', 'tests/health/agfhc_cvs.py')
csp_qual = _load('csp_qual_agfhc_under_test', 'tests/health/csp_qual_agfhc.py')
install_agfhc = _load('install_agfhc_under_test', 'tests/health/install/install_agfhc.py')


class _HostExec:
    def __init__(self, captured, result):
        self.captured = captured
        self.result = result
        self.host_list = ('host1',)
        self.reachable_hosts = ('host1',)

    def exec(self, cmd, timeout=None, detailed=False, print_console=True):
        self.captured.append(cmd)
        return self.result

    def exec_cmd_list(self, cmd_list, timeout=None, print_console=True):
        self.captured.extend(cmd_list)
        return {self.host_list[0]: self.result.get(self.host_list[0], '')}


class _ContainerOrch:
    orchestrator_type = 'container'
    hosts = ('host1',)

    def __init__(self, captured, result):
        self.all = _HostExec(captured, result)

    def sudo_prefix(self):
        return 'sudo -n '

    def exec(self, cmd, hosts=None, timeout=None, detailed=False, print_console=True):
        return DockerRuntime(MagicMock(), self).exec('cvs_health', cmd, hosts, timeout, detailed, print_console)


class TestAgfhcPayloadSudo(unittest.TestCase):
    def test_container_payload_omits_sudo(self):
        orch = MagicMock()
        orch.orchestrator_type = 'container'
        orch.sudo_prefix.return_value = 'sudo -n '
        self.assertEqual(agfhc._payload_sudo_prefix(orch), '')
        cmd = agfhc._build_agfhc_cmd(orch, '/opt/amd/agfhc', '-r hbm')
        self.assertTrue(cmd.startswith('bash -c '))
        self.assertIn('exec /opt/amd/agfhc/agfhc -r hbm', cmd)
        self.assertNotIn('sudo', cmd)

    def test_baremetal_payload_uses_sudo_prefix(self):
        orch = MagicMock()
        orch.orchestrator_type = 'baremetal'
        orch.sudo_prefix.return_value = 'sudo -n '
        self.assertEqual(agfhc._payload_sudo_prefix(orch), 'sudo -n ')
        cmd = agfhc._build_agfhc_cmd(orch, '/opt/amd/agfhc', '-r hbm')
        self.assertTrue(cmd.startswith('sudo -n bash -c '))
        self.assertIn('exec /opt/amd/agfhc/agfhc -r hbm', cmd)

    def test_container_run_keeps_sudo_on_docker_exec(self):
        captured = []
        orch = _ContainerOrch(captured, {'host1': 'return code AGFHC_SUCCESS\n'})
        with (
            patch.object(agfhc, 'scan_agfc_results'),
            patch.object(agfhc, 'print_test_output'),
            patch.object(agfhc, '_capture_agfhc_rundeck'),
            patch.object(agfhc, 'update_test_result'),
            patch.object(agfhc, 'timed_stage') as timed,
        ):
            timed.return_value.__enter__ = MagicMock(return_value=None)
            timed.return_value.__exit__ = MagicMock(return_value=False)
            agfhc._run_agfhc(
                orch,
                {'path': '/opt/amd/agfhc'},
                '-r hbm',
                60,
                'hbm',
                {},
                {},
                MagicMock(),
            )
        rendered = captured[0]
        self.assertTrue(rendered.startswith('sudo -n docker exec cvs_health bash -c '))
        payload = rendered.split(' bash -c ', 1)[1]
        self.assertNotIn('sudo', payload)
        self.assertIn('/opt/amd/agfhc/agfhc -r hbm', payload)


class TestCspQualAgfhcOrch(unittest.TestCase):
    def test_build_cmd_matches_agfhc_cvs(self):
        orch = MagicMock()
        orch.orchestrator_type = 'baremetal'
        orch.sudo_prefix.return_value = 'sudo -n '
        bare = csp_qual._build_agfhc_cmd(orch, '/opt/amd/agfhc', '-v')
        self.assertEqual(bare, agfhc._build_agfhc_cmd(orch, '/opt/amd/agfhc', '-v'))

    def test_get_log_results_uses_payload_sudo_prefix(self):
        orch = MagicMock()
        orch.orchestrator_type = 'baremetal'
        orch.hosts = ['host1']
        orch.sudo_prefix.return_value = 'sudo -n '
        orch.exec_cmd_list.return_value = {'host1': '"total_failed": 0,\n'}
        out_dict = {'host1': 'Log directory: /home/first.last/agfhc_logs/run1\n'}
        res = csp_qual.get_log_results(orch, out_dict)
        self.assertIn('total_failed', res['host1'])
        cmd_list = orch.exec_cmd_list.call_args.args[0]
        self.assertEqual(len(cmd_list), 1)
        self.assertTrue(cmd_list[0].startswith('sudo -n cat '))
        self.assertIn('/home/first.last/agfhc_logs/run1/results.json', cmd_list[0])
        orch.all.exec_cmd_list.assert_not_called()

    def test_get_log_results_container_reads_dict_output_in_parallel(self):
        orch = MagicMock()
        orch.orchestrator_type = 'container'
        orch.hosts = ['host2', 'host1']
        orch.sudo_prefix.return_value = 'sudo -n '
        orch.exec_cmd_list.return_value = {
            'host2': {'output': '"total_failed": 0,\n'},
            'host1': {'output': '"total_failed": 0,\n'},
        }
        out_dict = {
            'host1': 'Log directory: /var/tmp/agfhc_logs/run1\n',
            'host2': 'Log directory: /var/tmp/agfhc_logs/run2\n',
        }
        res = csp_qual.get_log_results(orch, out_dict)
        self.assertIn('total_failed', res['host1'])
        self.assertIn('total_failed', res['host2'])
        cmd_list = orch.exec_cmd_list.call_args.args[0]
        self.assertEqual(
            cmd_list,
            [
                'cat /var/tmp/agfhc_logs/run2/results.json',
                'cat /var/tmp/agfhc_logs/run1/results.json',
            ],
        )
        self.assertEqual(orch.exec_cmd_list.call_count, 1)
        orch.all.exec_cmd_list.assert_not_called()

    def test_get_log_results_dumps_once_after_a_failure(self):
        orch = MagicMock()
        orch.orchestrator_type = 'baremetal'
        orch.hosts = ['host1', 'host2']
        orch.sudo_prefix.return_value = 'sudo -n '

        def exec_cmd_list(cmd_list, timeout=None, print_console=True):
            joined = ' '.join(cmd_list)
            if 'results.json' in joined:
                return {'host1': '"total_failed": 1,\n', 'host2': '"total_failed": 2,\n'}
            if 'journal.log' in joined:
                return {'host1': 'journal-1', 'host2': 'journal-2'}
            return {'host1': 'error-1', 'host2': 'error-2'}

        orch.exec_cmd_list.side_effect = exec_cmd_list
        out_dict = {
            'host1': 'Log directory: /tmp/a\n',
            'host2': 'Log directory: /tmp/b\n',
            'host3': 'no log directory here',
        }
        with patch.object(csp_qual, 'fail_test') as fail, patch.object(csp_qual.log, 'info') as info:
            csp_qual.get_log_results(orch, out_dict)
        self.assertEqual(orch.exec_cmd_list.call_count, 3)
        messages = [call.args[0] for call in fail.call_args_list]
        self.assertTrue(any('host3' in message for message in messages))
        self.assertTrue(any('host1' in message for message in messages))
        dumped = [call.args[0] for call in info.call_args_list if 'journal.log' in call.args[0]]
        self.assertEqual(len(dumped), 2)

    def test_get_log_results_distinguishes_unread_from_nonzero(self):
        reads = {
            'node-ok': '{\n  "total_failed": 0,\n}\n',
            'node-bad': '"total_failed": 2,',
            'node-missing': 'cat: /var/tmp/agfhc_logs/node-missing/results.json: No such file or directory\n',
            'node-ssh-error': '("Error connecting to host \'%s:%s\' - %s - retry %s/%s", \'node-ssh-error\', 22, \'Connection refused\', 3, 3)\n',
            'node-empty': '',
        }
        orch = MagicMock(orchestrator_type='baremetal', hosts=list(reads))
        orch.sudo_prefix.return_value = ''
        orch.exec_cmd_list.return_value = reads
        out_dict = {node: f'Log directory: /var/tmp/agfhc_logs/{node}\n' for node in reads}

        with patch.object(csp_qual, 'fail_test') as fail:
            self.assertEqual(csp_qual.get_log_results(orch, out_dict), reads)

        messages = [call.args[0] for call in fail.call_args_list]
        self.assertEqual(len(messages), 4)
        self.assertIn('Total failed tests in results.json is not zero on node node-bad', messages)
        for node in ('node-missing', 'node-ssh-error', 'node-empty'):
            self.assertTrue(
                any(message.startswith(f'results.json could not be read on node {node}: ') for message in messages)
            )
        self.assertTrue(any('No such file or directory' in message for message in messages))
        self.assertTrue(any('Connection refused' in message for message in messages))
        self.assertIn('results.json could not be read on node node-empty: no output', messages)
        self.assertFalse(any('node-ok' in message for message in messages))
        self.assertEqual(sum('not zero' in message for message in messages), 1)

    def test_get_log_results_dumps_logs_for_unread_node(self):
        orch = MagicMock(orchestrator_type='baremetal', hosts=['node-missing'])
        orch.sudo_prefix.return_value = ''
        orch.exec_cmd_list.side_effect = [
            {'node-missing': 'cat: results.json: No such file or directory'},
            {'node-missing': 'journal clue'},
            {'node-missing': 'error clue'},
        ]

        with patch.object(csp_qual, 'fail_test'), patch.object(csp_qual.log, 'info') as info:
            csp_qual.get_log_results(orch, {'node-missing': 'Log directory: /var/tmp/agfhc_logs/node-missing\n'})

        self.assertEqual(orch.exec_cmd_list.call_count, 3)
        self.assertIn(
            ('node-missing', 'journal clue'),
            [call.args[1:] for call in info.call_args_list if 'journal.log' in call.args[0]],
        )
        self.assertIn(
            ('node-missing', 'error clue'),
            [call.args[1:] for call in info.call_args_list if 'error.json' in call.args[0]],
        )

    def test_get_log_results_noop_fills_a_host_with_no_log_directory(self):
        orch = MagicMock()
        orch.orchestrator_type = 'baremetal'
        orch.hosts = ['h1', 'h2', 'h3']
        orch.sudo_prefix.return_value = 'sudo -n '
        orch.exec_cmd_list.return_value = {
            'h1': '"total_failed": 0,\n',
            'h3': '"total_failed": 0,\n',
        }
        out_dict = {
            'h1': 'Log directory: /tmp/a\n',
            'h2': 'no log directory here',
            'h3': 'Log directory: /tmp/c\n',
        }
        with patch.object(csp_qual, 'fail_test') as fail:
            res = csp_qual.get_log_results(orch, out_dict)
        cmd_list = orch.exec_cmd_list.call_args.args[0]
        self.assertEqual(
            cmd_list,
            [
                'sudo -n cat /tmp/a/results.json',
                'true',
                'sudo -n cat /tmp/c/results.json',
            ],
        )
        self.assertEqual(orch.exec_cmd_list.call_count, 1)
        self.assertNotIn('h2', res)
        fail.assert_called_once()
        self.assertIn('h2', fail.call_args.args[0])

    def test_recipe_quotes_log_dir_with_a_dollar(self):
        orch = MagicMock()
        orch.orchestrator_type = 'baremetal'
        orch.sudo_prefix.return_value = ''
        orch.exec.return_value = {'host1': 'return code AGFHC_SUCCESS\n'}
        with (
            patch.object(csp_qual, 'scan_agfc_results'),
            patch.object(csp_qual, 'get_log_results', return_value={}),
            patch.object(csp_qual, 'print_test_output'),
            patch.object(csp_qual, '_capture_agfhc_rundeck'),
            patch.object(csp_qual, 'update_test_result'),
            patch.object(csp_qual, 'timed_stage') as timed,
        ):
            timed.return_value.__enter__ = MagicMock(return_value=None)
            timed.return_value.__exit__ = MagicMock(return_value=False)
            csp_qual._run_agfhc_recipe(
                orch,
                {'path': '/opt/amd/agfhc', 'log_dir': '/tmp/$logs'},
                '-r hbm',
                3600,
                'hbm',
                'out',
                {},
                {},
                MagicMock(),
            )
        cmd = orch.exec.call_args.args[0]
        self.assertIn('/tmp/$logs/out', cmd)
        self.assertNotIn('-o /tmp/$logs/out', cmd)

    def _run_recipe(self, orch, config, **patches):
        with (
            patch.object(csp_qual, 'scan_agfc_results') as scan,
            patch.object(csp_qual, 'get_log_results', return_value={}) as results,
            patch.object(csp_qual, 'print_test_output'),
            patch.object(csp_qual, '_capture_agfhc_rundeck') as capture,
            patch.object(csp_qual, 'update_test_result'),
            patch.object(csp_qual, 'fail_test') as fail,
            patch.object(csp_qual, 'timed_stage') as timed,
        ):
            timed.return_value.__enter__ = MagicMock(return_value=None)
            timed.return_value.__exit__ = MagicMock(return_value=False)
            csp_qual._run_agfhc_recipe(orch, config, '-r hbm', 3600, 'hbm', 'out', {}, {}, MagicMock())
        return scan, results, capture, fail

    def test_configured_recipe_timeout_replaces_the_default(self):
        orch = MagicMock()
        orch.orchestrator_type = 'baremetal'
        orch.sudo_prefix.return_value = ''
        orch.exec.return_value = {'host1': 'return code AGFHC_SUCCESS\n'}
        config = {'path': '/opt/amd/agfhc', 'log_dir': '/tmp/l', 'recipe_timeouts': {'hbm': 7200}}
        self._run_recipe(orch, config)
        self.assertEqual(orch.exec.call_args.kwargs['timeout'], 7200)

    def test_timeout_stops_agfhc_and_fails_with_a_timeout_message(self):
        orch = MagicMock()
        orch.orchestrator_type = 'baremetal'
        orch.sudo_prefix.return_value = 'sudo -n '
        orch.exec.side_effect = [
            {'host1': 'ABORT: Timeout Error in Host: host1\n', 'host2': 'return code AGFHC_SUCCESS\n'},
            {'host1': '', 'host2': ''},
        ]
        config = {'path': '/opt/amd/agfhc', 'log_dir': '/tmp/l'}
        scan, results, capture, fail = self._run_recipe(orch, config)
        stop_cmd = orch.exec.call_args_list[1].args[0]
        self.assertTrue(stop_cmd.startswith('sudo -n bash -c '))
        self.assertIn('pgrep -f', stop_cmd)
        fail.assert_called_once()
        message = fail.call_args.args[0]
        self.assertIn('TIMEOUT', message)
        self.assertIn('host1', message)
        self.assertIn('agfhc.recipe_timeouts.hbm', message)
        self.assertEqual(list(scan.call_args.args[0]), ['host2'])
        self.assertEqual(list(results.call_args.args[1]), ['host2'])
        self.assertEqual(list(capture.call_args.args[3]), ['host1', 'host2'])

    def test_failed_cleanup_is_logged_not_raised(self):
        orch = MagicMock()
        orch.orchestrator_type = 'baremetal'
        orch.sudo_prefix.return_value = ''
        orch.exec.side_effect = [
            {'host1': 'ABORT: Timeout Error in Host: host1\n'},
            RuntimeError('ssh dropped'),
        ]
        config = {'path': '/opt/amd/agfhc', 'log_dir': '/tmp/l'}
        with patch.object(csp_qual.log, 'warning') as warn:
            _scan, _results, _capture, fail = self._run_recipe(orch, config)
        warn.assert_called_once()
        fail.assert_called_once()

    def test_clean_run_does_not_stop_agfhc(self):
        orch = MagicMock()
        orch.orchestrator_type = 'baremetal'
        orch.sudo_prefix.return_value = ''
        orch.exec.return_value = {'host1': 'return code AGFHC_SUCCESS\n'}
        config = {'path': '/opt/amd/agfhc', 'log_dir': '/tmp/l'}
        scan, _results, _capture, fail = self._run_recipe(orch, config)
        orch.exec.assert_called_once()
        fail.assert_not_called()
        self.assertEqual(list(scan.call_args.args[0]), ['host1'])

    def test_recipe_names_match_the_stages_the_suite_runs(self):
        recipe_tests = [
            csp_qual.test_all_lvl5,
            csp_qual.test_agfhc_hbm_lvl5,
            csp_qual.test_agfhc_minihpl,
            csp_qual.test_agfhc_xgmi_lvl1,
            csp_qual.test_agfhc_pcie_lvl2,
            csp_qual.test_agfhc_all_perf,
        ]
        stages = []
        with patch.object(csp_qual, '_run_agfhc_recipe') as run:
            for recipe_test in recipe_tests:
                recipe_test(MagicMock(), {}, {}, {}, MagicMock())
                stages.append(run.call_args.args[4])
        self.assertEqual(sorted(stages), sorted(RECIPE_NAMES))

    def _write_config(self, agfhc_section):
        handle = tempfile.NamedTemporaryFile('w', suffix='.json', delete=False)
        self.addCleanup(os.unlink, handle.name)
        json.dump({'agfhc': agfhc_section}, handle)
        handle.close()
        return handle.name

    def test_config_load_rejects_a_misspelled_recipe_before_any_recipe_runs(self):
        path = self._write_config({'path': '/opt/amd/agfhc', 'recipe_timeouts': {'hbm_lvl_5': 3600}})
        with self.assertRaises(ValueError) as ctx:
            csp_qual._load_agfhc_config(path, {})
        self.assertIn('hbm_lvl_5', str(ctx.exception))

    def test_config_load_rejects_a_non_mapping_recipe_timeouts(self):
        path = self._write_config({'path': '/opt/amd/agfhc', 'recipe_timeouts': [3600]})
        with self.assertRaises(ValueError):
            csp_qual._load_agfhc_config(path, {})

    def test_config_load_rejects_a_bad_value_for_a_later_recipe(self):
        path = self._write_config({'path': '/opt/amd/agfhc', 'recipe_timeouts': {'all_perf': 10}})
        with self.assertRaises(ValueError) as ctx:
            csp_qual._load_agfhc_config(path, {})
        self.assertIn('agfhc.recipe_timeouts.all_perf', str(ctx.exception))

    def test_config_load_accepts_valid_recipe_timeouts(self):
        path = self._write_config({'path': '/opt/amd/agfhc', 'recipe_timeouts': {'hbm_lvl5': 43200}})
        config = csp_qual._load_agfhc_config(path, {})
        self.assertEqual(config['recipe_timeouts'], {'hbm_lvl5': 43200})

    def _interrupted_orch(self, first_call):
        orch = MagicMock()
        orch.orchestrator_type = 'baremetal'
        orch.sudo_prefix.return_value = ''
        orch.exec.side_effect = [first_call, {'host1': ''}]
        return orch

    def test_keyboard_interrupt_stops_agfhc_and_propagates(self):
        orch = self._interrupted_orch(KeyboardInterrupt())
        config = {'path': '/opt/amd/agfhc', 'log_dir': '/tmp/l'}
        with self.assertRaises(KeyboardInterrupt):
            self._run_recipe(orch, config)
        self.assertEqual(orch.exec.call_count, 2)
        self.assertIn('pgrep -f', orch.exec.call_args_list[1].args[0])

    def test_transport_error_stops_agfhc_and_propagates(self):
        orch = self._interrupted_orch(RuntimeError('orchestrator lost'))
        config = {'path': '/opt/amd/agfhc', 'log_dir': '/tmp/l'}
        with self.assertRaises(RuntimeError):
            self._run_recipe(orch, config)
        self.assertIn('pgrep -f', orch.exec.call_args_list[1].args[0])

    def _with_sigterm_handler(self, handler):
        previous = signal.signal(signal.SIGTERM, handler)
        self.addCleanup(signal.signal, signal.SIGTERM, previous)

    def test_sigterm_stops_agfhc_and_the_handler_is_restored(self):
        self._with_sigterm_handler(signal.SIG_DFL)
        previous = signal.getsignal(signal.SIGTERM)
        orch = MagicMock()
        orch.orchestrator_type = 'baremetal'
        orch.sudo_prefix.return_value = ''
        calls = []

        def exec_side_effect(cmd, **_kwargs):
            calls.append(cmd)
            if len(calls) == 1:
                os.kill(os.getpid(), signal.SIGTERM)
            return {'host1': ''}

        orch.exec.side_effect = exec_side_effect
        config = {'path': '/opt/amd/agfhc', 'log_dir': '/tmp/l'}
        with self.assertRaises(SystemExit):
            self._run_recipe(orch, config)
        self.assertEqual(len(calls), 2)
        self.assertIn('pgrep -f', calls[1])
        self.assertIs(signal.getsignal(signal.SIGTERM), previous)

    def test_handler_is_restored_after_a_clean_run(self):
        self._with_sigterm_handler(signal.SIG_DFL)
        previous = signal.getsignal(signal.SIGTERM)
        orch = MagicMock()
        orch.orchestrator_type = 'baremetal'
        orch.sudo_prefix.return_value = ''
        orch.exec.return_value = {'host1': 'return code AGFHC_SUCCESS\n'}
        self._run_recipe(orch, {'path': '/opt/amd/agfhc', 'log_dir': '/tmp/l'})
        self.assertIs(signal.getsignal(signal.SIGTERM), previous)

    def test_a_non_default_sigterm_handler_is_kept_during_a_recipe(self):
        class RunnerStop(KeyboardInterrupt):
            pass

        def runner_handler(_signum, _frame):
            raise RunnerStop()

        seen = []

        def clean_exec(_cmd, **_kwargs):
            seen.append(signal.getsignal(signal.SIGTERM))
            return {'host1': 'return code AGFHC_SUCCESS\n'}

        config = {'path': '/opt/amd/agfhc', 'log_dir': '/tmp/l'}
        for handler in (runner_handler, signal.SIG_IGN):
            with self.subTest(handler=handler, stop='none'):
                self._with_sigterm_handler(handler)
                seen.clear()
                orch = MagicMock()
                orch.orchestrator_type = 'baremetal'
                orch.sudo_prefix.return_value = ''
                orch.exec.side_effect = clean_exec
                self._run_recipe(orch, config)
                self.assertEqual(seen, [handler])
                self.assertIs(signal.getsignal(signal.SIGTERM), handler)

        with self.subTest(handler=runner_handler, stop='sigterm mid-recipe'):
            self._with_sigterm_handler(runner_handler)
            calls = []
            orch = MagicMock()
            orch.orchestrator_type = 'baremetal'
            orch.sudo_prefix.return_value = ''

            def stopped_exec(cmd, **_kwargs):
                calls.append(cmd)
                if len(calls) == 1:
                    os.kill(os.getpid(), signal.SIGTERM)
                return {'host1': ''}

            orch.exec.side_effect = stopped_exec
            with self.assertRaises(RunnerStop):
                self._run_recipe(orch, config)
            self.assertEqual(len(calls), 2)
            self.assertIn('pgrep -f', calls[1])
            self.assertIs(signal.getsignal(signal.SIGTERM), runner_handler)

    def test_version_check_quotes_log_dir_for_ls(self):
        orch = MagicMock()
        orch.orchestrator_type = 'baremetal'
        orch.sudo_prefix.return_value = ''
        calls = []

        def exec_cmd(cmd, timeout=None, **_kwargs):
            calls.append(cmd)
            if 'test -w' in cmd:
                return {'host1': 'writable'}
            if 'agfhc' in cmd and '-v' in cmd:
                return {'host1': 'agfhc version: 1.0'}
            return {'host1': ''}

        orch.exec.side_effect = exec_cmd
        with (
            patch.object(csp_qual.time, 'sleep'),
            patch.object(csp_qual, 'update_test_result'),
            patch.object(csp_qual, '_capture_agfhc_rundeck'),
            patch.object(csp_qual, 'timed_stage') as timed,
        ):
            timed.return_value.__enter__ = MagicMock(return_value=None)
            timed.return_value.__exit__ = MagicMock(return_value=False)
            csp_qual.test_version_check(
                orch,
                {'path': '/opt/amd/agfhc', 'log_dir': '/tmp/$logs'},
                {},
                {},
                MagicMock(),
            )
        self.assertTrue(any("ls -ld '/tmp/$logs'" in cmd for cmd in calls))

    def test_log_dir_probe_returns_early(self):
        orch = MagicMock()
        orch.orchestrator_type = 'baremetal'
        orch.sudo_prefix.return_value = ''
        orch.exec.side_effect = [
            {'host1': ''},
            {'host1': 'not-writable'},
        ]
        with (
            patch.object(csp_qual, 'fail_test') as fail,
            patch.object(csp_qual, 'update_test_result') as update,
            patch.object(csp_qual, 'timed_stage') as timed,
        ):
            csp_qual.test_version_check(
                orch,
                {'path': '/opt/amd/agfhc', 'log_dir': '/root/agfhc_logs'},
                {},
                {},
                MagicMock(),
            )
        fail.assert_called_once()
        self.assertIn('/root/agfhc_logs', fail.call_args.args[0])
        update.assert_called_once()
        timed.assert_not_called()


class TestInstallAgfhcPayloadSudo(unittest.TestCase):
    def test_container_install_omits_payload_sudo(self):
        orch = MagicMock()
        orch.orchestrator_type = 'container'
        orch.sudo_prefix.return_value = 'sudo -n '
        self.assertEqual(install_agfhc._payload_sudo_prefix(orch), '')

    def test_baremetal_install_uses_sudo_prefix(self):
        orch = MagicMock()
        orch.orchestrator_type = 'baremetal'
        orch.sudo_prefix.return_value = 'sudo -n '
        self.assertEqual(install_agfhc._payload_sudo_prefix(orch), 'sudo -n ')

    def test_unwritable_output_dir_returns_before_install(self):
        orch = MagicMock()
        orch.orchestrator_type = 'baremetal'
        orch.sudo_prefix.return_value = 'sudo -n '
        calls = []

        def exec_cmd(cmd, timeout=None, **_kwargs):
            calls.append(cmd)
            if 'test -w' in cmd:
                return {'host1': 'not-writable'}
            return {'host1': 'ok'}

        orch.exec.side_effect = exec_cmd
        config = {
            'install_dir': '/home/user/INSTALL/agfhc/',
            'package_tar_ball': '/home/user/PACKAGES/agfhc.tar.bz2',
            'path': '/home/user/INSTALL/agfhc/prefix/agfhc',
        }
        with (
            patch.object(install_agfhc.time, 'sleep'),
            patch.object(install_agfhc, 'fail_test') as fail,
            patch.object(install_agfhc, 'update_test_result') as update,
        ):
            install_agfhc.test_install_agfhc(orch, config)
        update.assert_called_once()
        fail.assert_called_once()
        self.assertIn('/home/user/INSTALL/agfhc/prefix', fail.call_args.args[0])
        self.assertFalse(any('./install' in cmd for cmd in calls))
        self.assertTrue(any('test -w' in cmd for cmd in calls))


if __name__ == '__main__':
    unittest.main()
