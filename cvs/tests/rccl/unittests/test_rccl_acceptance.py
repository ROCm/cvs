'''Unit tests for the RCCL acceptance sweep suite loop.'''

import json
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from cvs.lib import acceptance_profile, globals
from cvs.tests.rccl import rccl_acceptance


class _Subtests:
    def __init__(self):
        self.failures = []

    @contextmanager
    def test(self, **kwargs):
        try:
            yield
        except AssertionError as exc:
            self.failures.append(str(exc))


class _Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def _rows(name, bus_bws):
    return [{'name': name, 'size': 1 << i, 'type': 'float', 'inPlace': 1, 'busBw': bw} for i, bw in enumerate(bus_bws)]


def _config(duration_s, collectives=('all_reduce_perf', 'all_gather_perf'), gate_min_size=0):
    return {
        'profile': 'acceptance',
        'acceptance': {
            'duration_s': str(duration_s),
            'monotonic_tolerance_pct': '1.0',
            'monotonic_gate_min_size': str(gate_min_size),
        },
        'mpi_params': {'no_of_nodes': '2'},
        'rccl_test_params': {'rccl_collective': list(collectives)},
        'cvs_params': {'rccl_result_file': '/shared/run/rccl_result_file.json'},
    }


class TestRcclAcceptanceSweep(unittest.TestCase):
    def setUp(self):
        errors = patch.object(globals, 'error_list', [])
        errors.start()
        self.addCleanup(errors.stop)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.clock = _Clock()

    def _run(self, config, run_s=100.0, rows=None, expect_fail=False, env=None, sudo_status=None):
        """Run the sweep with a fake clock: every collective takes ``run_s`` seconds."""
        rows_by_collective = rows or {}
        jobs = []

        def from_config(orch, collective, cfg, node_list, vpc_node_list):
            job = SimpleNamespace(verdicts=[], config=cfg, collective=collective)

            def run_perf():
                self.clock.now += run_s
                result = rows_by_collective.get(collective, _rows(collective, [1.0, 2.0, 3.0]))
                return result(len(jobs)) if callable(result) else result

            job.run_perf = run_perf
            jobs.append(job)
            return job

        request = SimpleNamespace(
            node=SimpleNamespace(nodeid='rccl_acceptance.py::test_rccl_acceptance_sweep', stash={})
        )
        subtests = _Subtests()
        res_dict, verdicts = {}, []
        with (
            patch('time.monotonic', self.clock),
            patch.dict('os.environ', env or {}, clear=False),
            patch.object(
                rccl_acceptance,
                'get_passwordless_sudo_status',
                return_value={'n0': False} if sudo_status is None else sudo_status,
            ),
            patch.object(rccl_acceptance, 'rccl_res_dict', res_dict),
            patch.object(rccl_acceptance, 'rccl_verdicts', verdicts),
            patch.object(rccl_acceptance.rccl_lib.RcclJob, 'from_config', side_effect=from_config),
            patch.object(rccl_acceptance, 'RunLayout') as layout,
        ):
            layout.get.return_value.run_dir = Path(self.tmp.name)
            args = (MagicMock(), ['n0', 'n1'], ['v0', 'v1'], config, request, subtests)
            if expect_fail:
                with self.assertRaises(pytest.fail.Exception):
                    rccl_acceptance.test_rccl_acceptance_sweep(*args)
            else:
                rccl_acceptance.test_rccl_acceptance_sweep(*args)
        summary = json.loads((Path(self.tmp.name) / rccl_acceptance.SUMMARY_FILE).read_text(encoding='utf-8'))
        return jobs, summary, subtests, res_dict, verdicts

    def test_cycles_until_duration_and_stops_before_overrunning(self):
        jobs, summary, subtests, res_dict, _ = self._run(_config(450), run_s=100.0)
        # 2 collectives x 100 s: cycles 0 and 1 fill 400 s; at 400 s the next 100 s run does not fit 450 s.
        self.assertEqual(
            [(j.collective, j.config['cvs_params']['rccl_result_file']) for j in jobs][:2],
            [
                ('all_reduce_perf', '/shared/run/rccl_result_file_cycle000.json'),
                ('all_gather_perf', '/shared/run/rccl_result_file_cycle000.json'),
            ],
        )
        self.assertEqual(len(jobs), 4)
        self.assertEqual(
            jobs[-1].config['cvs_params']['rccl_result_file'], '/shared/run/rccl_result_file_cycle001.json'
        )
        self.assertEqual(summary['cycles_started'], 2)
        self.assertEqual(summary['failed_runs'], 0)
        self.assertEqual(summary['stopped_reason'], 'duration reached')
        self.assertEqual(summary['elapsed_s'], 400.0)
        self.assertEqual(subtests.failures, [])
        self.assertEqual(len(res_dict['all_reduce_perf']), 6)

    def test_first_cycle_runs_every_collective_even_past_duration(self):
        jobs, summary, _, _, _ = self._run(_config(50), run_s=100.0)
        self.assertEqual([j.collective for j in jobs], ['all_reduce_perf', 'all_gather_perf'])
        self.assertEqual(summary['cycles_started'], 1)

    def test_falling_bus_bandwidth_fails_but_sweep_continues(self):
        rows = {'all_gather_perf': _rows('all_gather_perf', [10.0, 20.0, 5.0])}
        jobs, summary, subtests, _, verdicts = self._run(_config(300), run_s=100.0, rows=rows, expect_fail=True)
        self.assertEqual(len(jobs), 3)
        self.assertEqual(summary['failed_runs'], 1)
        self.assertEqual(len(subtests.failures), 1)
        self.assertIn('all_gather_perf float in-place: bus bandwidth fell to 5.00 GB/s', subtests.failures[0])
        self.assertEqual(sum(1 for v in verdicts if v['status'] == 'fail'), 1)

    def test_dips_below_gate_are_recorded_without_failing(self):
        rows = {'all_gather_perf': _rows('all_gather_perf', [10.0, 20.0, 5.0])}
        jobs, summary, subtests, _, verdicts = self._run(_config(300, gate_min_size=8), run_s=100.0, rows=rows)
        self.assertEqual(summary['failed_runs'], 0)
        self.assertEqual(subtests.failures, [])
        self.assertEqual([v['status'] for v in verdicts if v['check'] == 'busbw_monotonic'], ['pass'] * len(jobs))
        dips = [run['recorded_dips'] for run in summary['runs'] if run['collective'] == 'all_gather_perf']
        self.assertTrue(dips[0])
        self.assertIn('all_gather_perf float in-place: bus bandwidth fell to 5.00 GB/s at 4 bytes', dips[0][0])

    def test_empty_results_stop_the_sweep(self):
        rows = {'all_gather_perf': []}
        jobs, summary, _, _, _ = self._run(_config(1000), run_s=10.0, rows=rows)
        self.assertEqual([j.collective for j in jobs], ['all_reduce_perf', 'all_gather_perf'])
        self.assertEqual(summary['stopped_reason'], 'all_gather_perf produced no results in cycle 0')

    def test_duration_override_shortens_and_is_recorded(self):
        env = {acceptance_profile.DURATION_OVERRIDE_ENV: '150'}
        jobs, summary, _, _, _ = self._run(_config(36000), run_s=100.0, env=env)
        self.assertEqual(len(jobs), 2)
        self.assertEqual(summary['target_duration_s'], 150)
        self.assertTrue(summary['duration_overridden'])

    def test_sudo_warning_does_not_log_remote_node_identifiers(self):
        with patch.object(rccl_acceptance.log, 'warning') as warning:
            self._run(_config(50), run_s=100.0, sudo_status={'node with confidential connection details': False})
        warning.assert_called_once()
        self.assertIn('passwordless sudo is unavailable', warning.call_args.args[0])
        self.assertNotIn('confidential connection details', str(warning.call_args))


class TestCycleConfig(unittest.TestCase):
    def test_cycle_config_sets_result_file_and_shares_nothing(self):
        config = _config(36000)
        cycle_config = rccl_acceptance._cycle_config(config, '/shared/run/rccl_result_file.json', 2)
        self.assertEqual(cycle_config['cvs_params']['rccl_result_file'], '/shared/run/rccl_result_file_cycle002.json')
        self.assertEqual(config['cvs_params']['rccl_result_file'], '/shared/run/rccl_result_file.json')
        for key in ('mpi_params', 'rccl_test_params', 'acceptance', 'cvs_params'):
            self.assertIsNot(cycle_config[key], config[key])


class TestAcceptanceConfigFixture(unittest.TestCase):
    def test_conflict_fails_the_fixture(self):
        config = _config(36000)
        config['rccl_test_params']['end_msg_size'] = '8g'
        with self.assertRaises(pytest.fail.Exception) as ctx:
            rccl_acceptance.acceptance_config.__wrapped__(config, ['n0', 'n1'])
        self.assertIn('rccl_test_params.end_msg_size', str(ctx.exception))

    def test_pins_full_cluster(self):
        config = _config(36000)
        config['acceptance'].pop('duration_s')
        config['mpi_params'].pop('no_of_nodes')
        config['rccl_test_params'].pop('rccl_collective')
        pinned = rccl_acceptance.acceptance_config.__wrapped__(config, ['n0', 'n1', 'n2'])
        self.assertEqual(pinned['mpi_params']['no_of_nodes'], '3')


if __name__ == '__main__':
    unittest.main()
