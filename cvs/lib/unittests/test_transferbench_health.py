"""Unit tests for health TransferBench helpers (AIMVT-314)."""

import importlib.util
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import MagicMock, patch

from cvs.core.runtimes.docker import DockerRuntime
from cvs.lib import utils_lib

_TB_PATH = Path(__file__).resolve().parents[2] / 'tests' / 'health' / 'transferbench_cvs.py'
_SPEC = importlib.util.spec_from_file_location('transferbench_cvs_under_test', _TB_PATH)
tb = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(tb)

HELIOS_R_P2P_ABORT = """\
NUM_CPU_DEVICES = 38
Transfer 0: DST 0: CPU 2 on rank 0 cannot allocate memory due to process memory policy/cpuset
"""

HELIOS_R_P2P_SUCCESS = """\
NUM_CPU_DEVICES = 2
Averages (During UniDir): 1.1 2.2 3.3 40.5
Averages (During BiDir): 1.1 2.2 3.3 50.5
"""

P2P_EXPECT = {
    'avg_gpu_to_gpu_p2p_unidir_bw': '33.9',
    'avg_gpu_to_gpu_p2p_bidir_bw': '43.9',
}


class TestTransferBenchEnvAndCommand(unittest.TestCase):
    def test_config_num_cpu_devices_wins(self):
        env = tb.resolve_configured_tb_env({'num_cpu_devices': 2, 'env': {'FOO': 'bar'}})
        self.assertEqual(env['NUM_CPU_DEVICES'], '2')
        self.assertEqual(env['FOO'], 'bar')

    def test_env_num_cpu_devices_without_knob(self):
        env = tb.resolve_configured_tb_env({'env': {'NUM_CPU_DEVICES': '2'}})
        self.assertEqual(env['NUM_CPU_DEVICES'], '2')

    def test_run_transferbench_passes_orch_sudo_prefix(self):
        orch = MagicMock()
        orch.orchestrator_type = 'baremetal'
        orch.sudo_prefix.return_value = 'sudo -n '
        orch.exec.return_value = {'nodeA': 'ok'}
        with patch.object(tb, 'detect_rocm_path', return_value='/opt/rocm'):
            tb.run_transferbench(
                orch, {'path': '/tb', 'rocm_path': '/opt/rocm', 'num_cpu_devices': 2}, 'p2p', timeout=30
            )
        cmd = orch.exec.call_args_list[0].args[0]
        self.assertTrue(cmd.startswith('sudo -n bash -c '))
        stop_cmd = orch.exec.call_args_list[-1].args[0]
        self.assertTrue(stop_cmd.startswith('sudo -n bash -c '))
        self.assertIn('pkill -TERM -x TransferBench', stop_cmd)

    def test_run_transferbench_container_sudo_stays_on_docker_exec(self):
        captured = []

        class _Host:
            def exec(self, cmd, timeout=None, detailed=False, print_console=True):
                captured.append(cmd)
                return {'host1': 'ok'}

        class _Orch:
            orchestrator_type = 'container'
            hosts = ('host1',)
            all = _Host()

            def sudo_prefix(self):
                return 'sudo -n '

            def exec(self, cmd, hosts=None, timeout=None, detailed=False, print_console=True):
                return DockerRuntime(MagicMock(), self).exec('cvs_health', cmd, hosts, timeout, detailed, print_console)

        with patch.object(tb, 'detect_rocm_path', return_value='/opt/rocm'):
            tb.run_transferbench(
                _Orch(), {'path': '/tb', 'rocm_path': '/opt/rocm', 'num_cpu_devices': 2}, 'p2p', timeout=30
            )
        self.assertEqual(len(captured), 2)
        rendered = captured[0]
        self.assertTrue(rendered.startswith('sudo -n docker exec cvs_health bash -c '))
        payload = rendered.split(' bash -c ', 1)[1]
        self.assertNotIn('sudo', payload)
        self.assertIn('TransferBench', payload)
        stop_rendered = captured[1]
        self.assertTrue(stop_rendered.startswith('sudo -n docker exec cvs_health bash -c '))
        stop_payload = stop_rendered.split(' bash -c ', 1)[1]
        self.assertNotIn('sudo', stop_payload)
        self.assertIn('pkill -TERM -x TransferBench', stop_payload)

    def test_auto_detect_when_hosts_agree(self):
        orch = MagicMock()
        orch.exec.return_value = {'nodeA': '2\n', 'nodeB': '2\n'}
        env = tb.resolve_runtime_tb_env(orch, {})
        self.assertEqual(env['NUM_CPU_DEVICES'], '2')
        orch.exec.assert_called_once()

    def test_config_skips_auto_detect(self):
        orch = MagicMock()
        env = tb.resolve_runtime_tb_env(orch, {'num_cpu_devices': 2})
        self.assertEqual(env['NUM_CPU_DEVICES'], '2')
        orch.exec.assert_not_called()

    def test_disagreeing_hosts_do_not_auto_set(self):
        orch = MagicMock()
        orch.exec.return_value = {'nodeA': '2\n', 'nodeB': '4\n'}
        env = tb.resolve_runtime_tb_env(orch, {})
        self.assertNotIn('NUM_CPU_DEVICES', env)


class TestBuildTransferBenchStopCommand(unittest.TestCase):
    def test_baremetal_prefix_wraps_bash(self):
        cmd = tb.build_transferbench_stop_command('sudo -n ')
        self.assertTrue(cmd.startswith('sudo -n bash -c '))

    def test_container_has_no_sudo(self):
        cmd = tb.build_transferbench_stop_command()
        self.assertTrue(cmd.startswith('bash -c '))
        self.assertNotIn('sudo', cmd)

    def test_uses_exact_name_match_not_full_cmdline(self):
        cmd = tb.build_transferbench_stop_command()
        self.assertIn('pgrep -x TransferBench', cmd)
        self.assertIn('pkill -TERM -x TransferBench', cmd)
        self.assertIn('pkill -KILL -x TransferBench', cmd)
        self.assertNotIn('-f', cmd)

    def test_grace_seconds_rendered(self):
        self.assertIn('seq 7', tb.build_transferbench_stop_command(grace_seconds=7))

    def test_invalid_grace_rejected(self):
        for value in (-1, '5; rm -rf /', True):
            with self.subTest(value=value), self.assertRaises(ValueError):
                tb.build_transferbench_stop_command(grace_seconds=value)


class TestStopTransferBench(unittest.TestCase):
    def setUp(self):
        self.orch = MagicMock()
        self.orch.orchestrator_type = 'baremetal'
        self.orch.sudo_prefix.return_value = 'sudo -n '

    def test_reports_nothing_when_clean(self):
        self.orch.exec.return_value = {'n1': '', 'n2': ''}
        with patch.object(tb.log, 'warning') as warning:
            self.assertEqual(tb.stop_transferbench(self.orch), {})
        self.orch.exec.assert_called_once()
        self.assertEqual(
            self.orch.exec.call_args.kwargs,
            {'timeout': tb._TB_STOP_GRACE_SECONDS + tb._TB_STOP_EXEC_BUFFER, 'print_console': False},
        )
        warning.assert_not_called()

    def test_classifies_terminated_and_killed(self):
        self.orch.exec.return_value = {
            'n1': 'CVS_TB_STRAY: 123 \n',
            'n2': 'CVS_TB_STRAY: 9 \nCVS_TB_KILLED\n',
            'n3': '',
        }
        with self.assertLogs(tb.log, 'WARNING') as captured:
            stopped = tb.stop_transferbench(self.orch)
        self.assertEqual(stopped, {'n1': 'terminated', 'n2': 'killed'})
        self.assertEqual(len(captured.records), 1)
        self.assertIn("{'n1': 'terminated', 'n2': 'killed'}", captured.records[0].getMessage())

    def test_accepts_detailed_dict_output(self):
        self.orch.exec.return_value = {'n1': {'output': 'CVS_TB_KILLED', 'exit_code': 0}}
        with patch.object(tb.log, 'warning'):
            self.assertEqual(tb.stop_transferbench(self.orch), {'n1': 'killed'})

    def test_exec_exception_is_swallowed(self):
        self.orch.exec.side_effect = RuntimeError('ssh')
        with self.assertLogs(tb.log, 'WARNING') as captured:
            self.assertEqual(tb.stop_transferbench(self.orch), {})
        self.assertIn('ssh', captured.records[0].getMessage())

    def test_sudo_prefix_exception_is_swallowed(self):
        self.orch.sudo_prefix.side_effect = RuntimeError('sudo unavailable')
        with self.assertLogs(tb.log, 'WARNING') as captured:
            self.assertEqual(tb.stop_transferbench(self.orch), {})
        self.orch.exec.assert_not_called()
        self.assertIn('sudo unavailable', captured.records[0].getMessage())

    def test_container_has_no_payload_sudo(self):
        self.orch.orchestrator_type = 'container'
        self.orch.exec.return_value = {}
        self.assertEqual(tb.stop_transferbench(self.orch), {})
        self.assertTrue(self.orch.exec.call_args.args[0].startswith('bash -c '))
        self.orch.sudo_prefix.assert_not_called()


class TestRunTransferBenchCleanup(unittest.TestCase):
    def setUp(self):
        self.orch = MagicMock()
        self.orch.orchestrator_type = 'baremetal'
        self.orch.sudo_prefix.return_value = 'sudo -n '
        self.config = {'path': '/tb', 'rocm_path': '/opt/rocm', 'num_cpu_devices': 2}

    def test_stop_runs_after_success(self):
        result = {'n1': 'ok'}
        self.orch.exec.return_value = result
        with (
            patch.object(tb, 'detect_rocm_path', return_value='/opt/rocm'),
            patch.object(tb, 'stop_transferbench') as stop,
        ):
            self.assertIs(tb.run_transferbench(self.orch, self.config, 'p2p', timeout=30), result)
        stop.assert_called_once_with(self.orch)

    def test_stop_runs_when_exec_raises(self):
        self.orch.exec.side_effect = RuntimeError('boom')
        with (
            patch.object(tb, 'detect_rocm_path', return_value='/opt/rocm'),
            patch.object(tb, 'stop_transferbench') as stop,
        ):
            with self.assertRaises(RuntimeError):
                tb.run_transferbench(self.orch, self.config, 'p2p', timeout=30)
        stop.assert_called_once_with(self.orch)

    def test_stop_runs_on_keyboard_interrupt(self):
        self.orch.exec.side_effect = KeyboardInterrupt
        with (
            patch.object(tb, 'detect_rocm_path', return_value='/opt/rocm'),
            patch.object(tb, 'stop_transferbench') as stop,
        ):
            with self.assertRaises(KeyboardInterrupt):
                tb.run_transferbench(self.orch, self.config, 'p2p', timeout=30)
        stop.assert_called_once_with(self.orch)

    def test_stop_not_inside_timed_stage(self):
        order = []

        @contextmanager
        def stage(*_args):
            order.append('enter')
            try:
                yield
            finally:
                order.append('exit')

        with (
            patch.object(tb, 'detect_rocm_path', return_value='/opt/rocm'),
            patch.object(tb, 'timed_stage', side_effect=stage),
            patch.object(tb, 'stop_transferbench', side_effect=lambda _orch: order.append('stop')),
        ):
            tb.run_transferbench(self.orch, self.config, 'p2p', timeout=30)
        self.assertEqual(order, ['enter', 'exit', 'stop'])


class TestParseTbP2pBw(unittest.TestCase):
    def test_helios_r_abort_fail_tests_without_attributeerror(self):
        with patch.object(tb, 'fail_test') as fail_test:
            tb.parse_tb_p2p_bw({'nodeA': HELIOS_R_P2P_ABORT}, P2P_EXPECT)
        fail_test.assert_called_once()
        message = fail_test.call_args.args[0]
        self.assertIn('UniDir averages not found', message)
        self.assertIn('NUM_CPU_DEVICES', message)
        self.assertIn('cannot allocate memory', message)

    def test_success_fixture_does_not_fail(self):
        with patch.object(tb, 'fail_test') as fail_test:
            tb.parse_tb_p2p_bw({'nodeA': HELIOS_R_P2P_SUCCESS}, P2P_EXPECT)
        fail_test.assert_not_called()


class TestScanTestResultsNumaAbort(unittest.TestCase):
    @patch('cvs.lib.utils_lib.fail_test')
    def test_cpuset_allocation_abort_is_a_failure(self, mock_fail_test):
        from cvs.lib import utils_lib

        utils_lib.scan_test_results({'nodeA': HELIOS_R_P2P_ABORT})
        mock_fail_test.assert_called()
        self.assertIn('allocate', mock_fail_test.call_args.args[0].lower())


class TestResolveA2aSweepTimeout(unittest.TestCase):
    def test_default_derivation_is_1500(self):
        self.assertEqual(tb.resolve_a2asweep_timeout({}), 1500)

    def test_explicit_timeout_wins(self):
        self.assertEqual(tb.resolve_a2asweep_timeout({'a2asweep_timeout': 1800}), 1800)
        self.assertEqual(tb.resolve_a2asweep_timeout({'a2asweep_timeout': '1200'}), 1200)

    def test_custom_combos_sec_buffer_derivation(self):
        cfg = {
            'a2asweep_combos': 30,
            'a2asweep_sec_per_combo': 40,
            'a2asweep_timeout_buffer': 100,
        }
        self.assertEqual(tb.resolve_a2asweep_timeout(cfg), 30 * 40 + 100)

    def test_floor_at_former_ten_minute_minimum(self):
        cfg = {
            'a2asweep_combos': 1,
            'a2asweep_sec_per_combo': 1,
            'a2asweep_timeout_buffer': 1,
        }
        self.assertEqual(tb.resolve_a2asweep_timeout(cfg), 600)
        self.assertEqual(tb.resolve_a2asweep_timeout({'a2asweep_timeout': 100}), 600)


A2A_RTOTAL_OK = "│  RTotal │ 326.11   325.01   326.48   324.77   324.87   326.37   324.68   326.75 │\n"
A2A_EXPECT_MIN = {'gpu_to_gpu_a2a_per_link_min': '32.9'}


class TestParseTbA2aBw(unittest.TestCase):
    def test_per_link_average_helper(self):
        # Eight GPUs at 326 → mean(326/7) ≈ 46.57
        avg = tb.a2a_per_link_average(['326'] * 8)
        self.assertAlmostEqual(avg, 326.0 / 7.0, places=5)

    def test_min_above_guide_bar_passes(self):
        with patch.object(tb, 'fail_test') as fail_test:
            tb.parse_tb_a2a_bw({'nodeA': A2A_RTOTAL_OK}, A2A_EXPECT_MIN)
        fail_test.assert_not_called()

    def test_legacy_avg_alias_passes(self):
        with patch.object(tb, 'fail_test') as fail_test:
            tb.parse_tb_a2a_bw({'nodeA': A2A_RTOTAL_OK}, {'gpu_to_gpu_a2a_avg': '32.9'})
        fail_test.assert_not_called()

    def test_min_below_guide_bar_fails(self):
        with patch.object(tb, 'fail_test') as fail_test:
            tb.parse_tb_a2a_bw({'nodeA': A2A_RTOTAL_OK}, {'gpu_to_gpu_a2a_per_link_min': '50.0'})
        fail_test.assert_called()
        self.assertIn('min per-link', fail_test.call_args.args[0])

    def test_one_slow_gpu_fails_even_if_mean_clears(self):
        # Seven GPUs at 400 (~57.1/link) and one at 100 (~14.3/link): mean ~51.8 clears 32.9, min does not.
        mixed = "│  RTotal │ 400.0   400.0   400.0   400.0   400.0   400.0   400.0   100.0 │\n"
        with patch.object(tb, 'fail_test') as fail_test:
            tb.parse_tb_a2a_bw({'nodeA': mixed}, A2A_EXPECT_MIN)
        fail_test.assert_called()
        self.assertIn('min per-link', fail_test.call_args.args[0])

    def test_missing_per_link_min_key_fails(self):
        with patch.object(tb, 'fail_test') as fail_test:
            tb.parse_tb_a2a_bw({'nodeA': A2A_RTOTAL_OK}, {'gpu_to_gpu_a2a_rtotal': '320.0'})
        fail_test.assert_called()
        self.assertIn('gpu_to_gpu_a2a_per_link_min', fail_test.call_args.args[0])


HEALTHCHECK_ONE_FAIL = """\
Testing HBM performance [READ]             ........PASS
Testing bidirectional host<->device copies ........PASS
Testing all-to-all XGMI copies             ........FAIL (56 test(s))
"""

HEALTHCHECK_ALL_PASS = HEALTHCHECK_ONE_FAIL.replace('FAIL (56 test(s))', 'PASS')

# VERBOSE=1 prints the verdict on its own line, so no "Testing ....FAIL" line exists.
HEALTHCHECK_VERBOSE_FAIL = """\
Testing all-to-all XGMI copies
   GPU 00 to GPU 01: : Measured  40.17 Limit  43.65
FAIL (56 test(s))
"""


class TestParseTbHealthcheck(unittest.TestCase):
    def test_all_pass_does_not_fail(self):
        with patch.object(tb, 'fail_test') as fail_test:
            tb.parse_tb_healthcheck({'nodeA': {'output': HEALTHCHECK_ALL_PASS, 'exit_code': 0}}, ['nodeA'])
        fail_test.assert_not_called()

    def test_failed_subtest_is_named(self):
        with patch.object(tb, 'fail_test') as fail_test:
            tb.parse_tb_healthcheck({'nodeA': {'output': HEALTHCHECK_ONE_FAIL, 'exit_code': 2}}, ['nodeA'])
        fail_test.assert_called_once()
        message = fail_test.call_args.args[0]
        self.assertIn('all-to-all XGMI copies', message)
        self.assertIn('56 test(s)', message)
        self.assertIn('nodeA', message)

    def test_nonzero_exit_without_fail_line_fails(self):
        with patch.object(tb, 'fail_test') as fail_test:
            tb.parse_tb_healthcheck({'nodeA': {'output': HEALTHCHECK_VERBOSE_FAIL, 'exit_code': 2}}, ['nodeA'])
        fail_test.assert_called_once()
        self.assertIn('exited with code 2', fail_test.call_args.args[0])

    def test_expected_host_without_result_fails(self):
        with patch.object(tb, 'fail_test') as fail_test:
            tb.parse_tb_healthcheck({'nodeA': {'output': HEALTHCHECK_ALL_PASS, 'exit_code': 0}}, ['nodeA', 'nodeB'])
        fail_test.assert_called_once()
        self.assertIn('no result for node nodeB', fail_test.call_args.args[0])

    def test_no_results_fails_every_expected_host(self):
        with patch.object(tb, 'fail_test') as fail_test:
            tb.parse_tb_healthcheck({}, ['nodeA', 'nodeB'])
        self.assertEqual(fail_test.call_count, 2)

    def test_generic_scan_misses_healthcheck_failure(self):
        with patch('cvs.lib.utils_lib.fail_test') as fail_test:
            utils_lib.scan_test_results({'nodeA': HEALTHCHECK_ONE_FAIL})
        fail_test.assert_not_called()

    def test_run_transferbench_requests_detailed_results(self):
        orch = MagicMock()
        orch.orchestrator_type = 'baremetal'
        orch.sudo_prefix.return_value = 'sudo -n '
        with patch.object(tb, 'detect_rocm_path', return_value='/opt/rocm'):
            tb.run_transferbench(
                orch,
                {'path': '/tb', 'rocm_path': '/opt/rocm', 'num_cpu_devices': 2},
                'healthcheck',
                timeout=30,
                detailed=True,
            )
        self.assertTrue(orch.exec.call_args_list[0].kwargs['detailed'])
        self.assertFalse(orch.exec.call_args_list[0].kwargs['print_console'])


if __name__ == '__main__':
    unittest.main()
