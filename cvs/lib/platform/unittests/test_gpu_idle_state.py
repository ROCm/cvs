'''Unit tests for the GPU idle state check.'''

import json
import unittest
from unittest.mock import MagicMock

from cvs.lib.platform.gpu_idle_state import (
    GpuIdleStateCheck,
    foreign_processes,
    gpu_entries,
    load_json,
    sample_metrics,
    split_blocks,
)
from cvs.parsers.schemas import HostIdleStateConfig


def _gpu(index, gfx=0, umc=0, used=300, total=196592, hotspot=30, mem=40, edge=28):
    def value(number):
        return number if number == 'N/A' else {'value': number, 'unit': '%'}

    return {
        'gpu': index,
        'usage': {'gfx_activity': value(gfx), 'umc_activity': value(umc), 'mm_activity': 'N/A'},
        'mem_usage': {'total_vram': {'value': total, 'unit': 'MB'}, 'used_vram': {'value': used, 'unit': 'MB'}},
        'temperature': {'edge': value(edge), 'hotspot': value(hotspot), 'mem': value(mem)},
    }


def _output(samples, processes=None, wrap=True):
    '''``samples`` is a list of per-sample GPU lists. ``processes`` is a JSON-able value, or None to omit.'''
    lines = []
    for number, gpus in enumerate(samples, start=1):
        data = {'gpu_data': gpus} if wrap else gpus
        lines += [f'SAMPLE_BEGIN={number}', json.dumps(data, indent=4), f'SAMPLE_END={number}']
    if processes is not None:
        lines += ['PROCESS_BEGIN=', json.dumps(processes, indent=4), 'PROCESS_END=']
    return '\n'.join(lines) + '\n'


NO_PROCESSES = [{'gpu': 0, 'process_list': [{'process_info': 'No running processes detected'}]}]


def _check(orch=None, **settings):
    return GpuIdleStateCheck(orch or MagicMock(), HostIdleStateConfig.model_validate(settings))


def _evaluate(output, **settings):
    return _check(**settings).evaluate_node('n1', output)


class TestParsing(unittest.TestCase):
    def test_split_blocks_keeps_each_sample_and_the_process_list(self):
        blocks = split_blocks(_output([[_gpu(0)], [_gpu(0)]], NO_PROCESSES))
        self.assertEqual(sorted(blocks), ['process', 'sample:1', 'sample:2'])

    def test_load_json_skips_warning_lines_before_the_document(self):
        self.assertEqual(load_json('WARNING: x\n{"a": 1}\ntrailing'), {'a': 1})
        self.assertIsNone(load_json('no json here'))
        self.assertIsNone(load_json('{broken'))

    def test_gpu_entries_accepts_a_wrapper_or_a_list(self):
        self.assertEqual(len(gpu_entries({'gpu_data': [{'gpu': 0}, {'gpu': 1}]})), 2)
        self.assertEqual(len(gpu_entries([{'gpu': 0}])), 1)
        self.assertEqual(gpu_entries('text'), [])

    def test_sample_metrics_reads_values_and_skips_na(self):
        metrics = sample_metrics(_gpu(0, gfx=3, used=19659.2, total=196592, hotspot='N/A'))
        self.assertEqual(metrics['gfx'], 3)
        self.assertAlmostEqual(metrics['vram_pct'], 10.0)
        self.assertIsNone(metrics['hotspot'])
        self.assertEqual(metrics['mem'], 40)

    def test_foreign_processes_ignores_the_no_process_marker_and_basenames(self):
        data = [
            {'gpu': 0, 'process_list': [{'process_info': 'No running processes detected'}]},
            {'gpu': 1, 'process_list': [{'process_info': {'name': '/usr/bin/gpuagent', 'pid': 9}}]},
            {'gpu': 2, 'process_list': [{'process_info': {'name': 'python3', 'pid': 4242}}]},
        ]
        self.assertEqual(foreign_processes(data, {'gpuagent'}), [(2, 'python3', 4242)])


class TestIdleVerdict(unittest.TestCase):
    def test_idle_node_passes_and_records_the_readings(self):
        found = _evaluate(_output([[_gpu(0), _gpu(1)]] * 3, NO_PROCESSES))
        self.assertEqual((found['mismatches'], found['errors']), ([], []))
        self.assertEqual(sorted(found['details']['gpus']), ['0', '1'])
        self.assertEqual(found['details']['gpus']['0']['hotspot_max'], 30)

    def test_utilization_uses_the_lowest_sample(self):
        samples = [[_gpu(0, gfx=2)], [_gpu(0, gfx=90)], [_gpu(0, gfx=1)]]
        self.assertEqual(_evaluate(_output(samples, NO_PROCESSES))['mismatches'], [])

    def test_busy_gpu_in_every_sample_fails_naming_the_gpu_and_the_samples(self):
        samples = [[_gpu(3, gfx=88)], [_gpu(3, gfx=91)], [_gpu(3, gfx=95)]]
        found = _evaluate(_output(samples, NO_PROCESSES))
        self.assertEqual(found['mismatches'], ['GPU 3 GFX utilization is 88%, limit 5% (lowest of 3 samples)'])

    def test_memory_utilization_and_vram_have_their_own_limits(self):
        samples = [[_gpu(0, umc=40, used=98296)]] * 2
        found = _evaluate(_output(samples, NO_PROCESSES))
        self.assertEqual(
            found['mismatches'],
            [
                'GPU 0 memory utilization is 40%, limit 5% (lowest of 2 samples)',
                'GPU 0 VRAM used is 50%, limit 5% (lowest of 2 samples)',
            ],
        )

    def test_limits_are_configurable(self):
        samples = [[_gpu(0, gfx=10)]]
        self.assertEqual(_evaluate(_output(samples, NO_PROCESSES), gfx_util_max_pct=10)['mismatches'], [])

    def test_temperature_uses_the_highest_sample(self):
        samples = [[_gpu(0, hotspot=40)], [_gpu(0, hotspot=91)], [_gpu(0, hotspot=40)]]
        found = _evaluate(_output(samples, NO_PROCESSES))
        self.assertEqual(found['mismatches'], ['GPU 0 hotspot temperature is 91 C, limit 85 C (highest of 3 samples)'])

    def test_sensor_reporting_na_is_skipped(self):
        found = _evaluate(_output([[_gpu(0, mem='N/A')]] * 2, NO_PROCESSES))
        self.assertEqual(found['mismatches'], [])
        self.assertNotIn('mem_max', found['details']['gpus']['0'])

    def test_null_temperature_limit_ignores_that_sensor(self):
        samples = [[_gpu(0, edge=99)]]
        limits = {'hotspot': 85, 'mem': 85, 'edge': None}
        self.assertEqual(_evaluate(_output(samples, NO_PROCESSES), temp_max_c=limits)['mismatches'], [])
        self.assertEqual(_evaluate(_output(samples, NO_PROCESSES), temp_max_c=None)['mismatches'], [])
        self.assertEqual(len(_evaluate(_output(samples, NO_PROCESSES))['mismatches']), 1)

    def test_list_output_without_the_wrapper_is_read(self):
        found = _evaluate(_output([[_gpu(0, gfx=70)]], NO_PROCESSES, wrap=False))
        self.assertEqual(len(found['mismatches']), 1)


class TestProcesses(unittest.TestCase):
    def _processes(self, name, pid=4242):
        return [{'gpu': 1, 'process_list': [{'process_info': {'name': name, 'pid': pid}}]}]

    def test_foreign_process_fails_even_when_utilization_passes(self):
        found = _evaluate(_output([[_gpu(0), _gpu(1)]], self._processes('python3')))
        self.assertEqual(found['mismatches'], ['GPU 1 has process python3 (pid 4242) that is not in allowed_procs'])

    def test_listed_daemons_are_allowed(self):
        for name in ('gpuagent', 'rocm-smi-daemon', 'amd-smi', 'dcgm-exporter'):
            found = _evaluate(_output([[_gpu(0), _gpu(1)]], self._processes(name)))
            self.assertEqual(found['mismatches'], [], name)

    def test_allowed_procs_is_configurable(self):
        found = _evaluate(_output([[_gpu(0), _gpu(1)]], self._processes('python3')), allowed_procs='python3, other')
        self.assertEqual(found['mismatches'], [])

    def test_turning_the_process_guard_off_skips_the_process_step(self):
        check = _check(fail_on_gpu_processes=False)
        self.assertNotIn('process --json', check.build_command())
        found = check.evaluate_node('n1', _output([[_gpu(0), _gpu(1)]], self._processes('python3')))
        self.assertEqual(found['mismatches'], [])

    def test_missing_process_output_is_an_error(self):
        found = _evaluate(_output([[_gpu(0)]]))
        self.assertEqual(found['errors'], ['amd-smi process output is missing, so GPU processes could not be checked'])

    def test_process_output_that_is_not_json_is_an_error(self):
        output = _output([[_gpu(0)]]) + 'PROCESS_BEGIN=\nboom\nPROCESS_END=\n'
        found = _evaluate(output)
        self.assertEqual(len(found['errors']), 1)
        self.assertIn('did not return JSON', found['errors'][0])


class TestUnreadable(unittest.TestCase):
    def test_missing_amd_smi_is_an_error(self):
        found = _evaluate('AMD_SMI_MISSING=1\n')
        self.assertEqual(
            found['errors'], ['amd-smi was not found in PATH or /opt/rocm/bin, so GPU state cannot be read']
        )

    def test_metric_output_that_is_not_json_is_an_error_with_the_first_line(self):
        output = 'SAMPLE_BEGIN=1\nError: driver not loaded\nSAMPLE_END=1\n'
        found = _evaluate(output)
        self.assertEqual(found['errors'], ['amd-smi metric did not report any GPU: Error: driver not loaded'])

    def test_no_samples_at_all_is_an_error(self):
        self.assertEqual(_evaluate('')['errors'], ['amd-smi metric did not report any GPU'])

    def test_one_unreadable_sample_does_not_hide_the_rest(self):
        output = 'SAMPLE_BEGIN=1\nboom\nSAMPLE_END=1\n' + _output([[_gpu(0, gfx=70)]], NO_PROCESSES).replace(
            'SAMPLE_BEGIN=1', 'SAMPLE_BEGIN=2'
        ).replace('SAMPLE_END=1', 'SAMPLE_END=2')
        found = _evaluate(output)
        self.assertEqual(found['mismatches'], ['GPU 0 GFX utilization is 70%, limit 5% (lowest of 1 samples)'])


class TestCommand(unittest.TestCase):
    def test_metric_query_names_its_groups_so_the_xgmi_counters_are_not_cleared(self):
        command = _check().build_command()
        self.assertIn('metric --usage --mem-usage --temperature --json', command)
        self.assertNotIn('metric --json', command)
        self.assertNotIn('metric 2', command)

    def test_command_falls_back_to_the_rocm_binary_and_samples_n_times(self):
        command = _check(samples=5, interval_sec=1.5).build_command()
        self.assertIn('/opt/rocm/bin/amd-smi', command)
        self.assertIn('seq 1 5', command)
        self.assertIn('sleep 1.5', command)

    def test_probe_timeout_grows_with_the_sampling_time(self):
        self.assertEqual(_check(samples=3, interval_sec=2).probe_timeout, 126)
        self.assertEqual(_check(samples=10, interval_sec=5).probe_timeout, 170)

    def test_run_passes_the_longer_timeout_to_the_probe(self):
        orch = MagicMock()
        orch.all.exec.return_value = {'n1': _output([[_gpu(0)]], NO_PROCESSES)}
        _check(orch, samples=3, interval_sec=2).run()
        self.assertEqual(orch.all.exec.call_args.kwargs['timeout'], 126)

    def test_warn_mode_keeps_the_node_passing(self):
        orch = MagicMock()
        orch.all.exec.return_value = {'n1': _output([[_gpu(0, gfx=70)]], NO_PROCESSES)}
        result = _check(orch, on_mismatch='warn').run()['n1']
        self.assertEqual(result['status'], 'PASS')
        self.assertEqual(len(result['warnings']), 1)


if __name__ == '__main__':
    unittest.main()
