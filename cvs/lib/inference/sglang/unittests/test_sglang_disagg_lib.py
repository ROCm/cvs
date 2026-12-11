'''Unit tests for cvs/lib/inference/sglang/sglang_disagg_lib.py.'''

import unittest
from unittest import mock

from cvs.lib.inference.sglang import sglang_disagg_lib
from cvs.lib.inference.sglang.sglang_common import SGLANG_CLI_LATEST
from cvs.lib.inference.sglang.sglang_disagg_lib import SglangDisaggPD
from cvs.lib.inference.sglang.sglang_parsing import reported_metrics
from cvs.lib.inference.sglang.unittests._fixtures import BENCH_LOG, CELL, perf_cell, sglang_config


def _orch():
    orch = mock.Mock(hosts=['n0', 'n1'], head_node='n0')
    orch.exec_on_host.return_value = {'n0': 'Mon Nov  9 12:00'}
    orch.exec.return_value = {}
    return orch


class TestCommands(unittest.TestCase):
    def setUp(self):
        cell = CELL.format(tp=4, pp=1)
        self.config = sglang_config(
            'disaggregated',
            server={'tp': 4, 'engine_args': {'mem_fraction_static': 0.6, 'log_level': 'debug'}},
            env={'NCCL_IB_HCA': 'rdma9'},
            sweeps={cell: {'num_prompts': 7, 'random_range_ratio': 0.5}},
            runs=[cell],
            sglang={'model_num_params': 1e9, 'peak_gpu_tflops': 100},
        )
        self.orch = _orch()
        self.im = SglangDisaggPD(self.config, orch=self.orch)
        self.im._sglang_cli = dict(SGLANG_CLI_LATEST)

    def _launches(self, config=None):
        im = self.im if config is None else SglangDisaggPD(config, orch=_orch())
        im._sglang_cli = dict(SGLANG_CLI_LATEST)
        with (
            mock.patch.object(sglang_disagg_lib, 'stage_and_start_launch_script') as stage,
            mock.patch.object(sglang_disagg_lib.time, 'sleep'),
        ):
            im.launch_prefill_servers()
            im.launch_decode_servers()
        return [call.args[3] for call in stage.call_args_list]

    def test_env_scripts_and_launches_read_the_config(self):
        with mock.patch.object(sglang_disagg_lib.time, 'sleep'):
            self.im.setup_prefill_container_env()
            self.im.setup_decode_container_env()
        prefill_env, decode_env = (
            call.args[0] for call in self.orch.exec.call_args_list if 'env_script' in call.args[0]
        )
        self.assertIn('export MASTER_PREFILL_ADDR=n0\nexport MASTER_PREFILL_PORT=40001\n', prefill_env)
        self.assertIn('export MASTER_DECODE_ADDR=n1\nexport MASTER_DECODE_PORT=40002\n', decode_env)
        prefill, decode = self._launches()
        for body, port, coordinator in ((prefill, '30001', 'n0:40001'), (decode, '30002', 'n1:40002')):
            for flag in (
                f'--port {port} ',
                f'--dist-init-addr {coordinator} ',
                '--disaggregation-ib-device rdma9 ',
                '--tp-size 4 ',
                '--mem-fraction-static 0.6 ',
            ):
                self.assertIn(flag, body)
            self.assertTrue(body.endswith('    --log-level debug\n'))

    def test_long_context_flags_reach_prefill_and_only_the_context_length_reaches_decode(self):
        config = sglang_config('disaggregated', server={'prefill_engine_args': {'chunked_prefill_size': 8192}})
        prefill, decode = self._launches(config)
        for body in (prefill, decode):
            self.assertIn('    --context-length 131072 \\\n', body)
        self.assertIn('    --chunked-prefill-size 8192 \\\n', prefill)
        self.assertNotIn('--chunked-prefill-size', decode)

    def test_cell_client_command_and_mfu(self):
        self.im.poll_for_inference_completion = mock.Mock()
        self.im.inference_results_dict = {
            'n0': {
                'benchmark_duration': '10',
                'total_input_tokens': '1000',
                'total_generated_tokens': '1000',
                'success_rate': '0.990000',
                'output_throughput_per_gpu': '12.500000',
            }
        }
        with mock.patch.object(sglang_disagg_lib.time, 'sleep'):
            self.im.benchserv_test_random(perf_cell(self.config))
        client = next(call.args[0] for call in self.orch.exec.call_args_list if '--dataset-name random' in call.args[0])
        for flag in (
            '--num-prompts 7 ',
            '--random-range-ratio 0.5 ',
            '--max-concurrency 32 ',
            '--host 127.0.0.1 --port 8010 ',
        ):
            self.assertIn(flag, client)
        self.assertEqual(self.im.inference_results_dict['n0']['mfu'], '0.001500')
        derived = next(
            call.args[0] for call in self.orch.exec.call_args_list if 'Derived Benchmark Results' in call.args[0]
        )
        self.assertIn('=>  0.990000', derived)
        self.assertIn('(tok/s/GPU): 12.500000', derived)


class TestParsedMetrics(unittest.TestCase):
    def test_parsed_metrics_are_the_ones_sglang_reports_in_this_mode(self):
        im = SglangDisaggPD(sglang_config('disaggregated'), orch=mock.Mock(hosts=['n0', 'n1']))
        im._bench_num_prompts = 100
        parsed = im.get_inference_results_dict({'n0': BENCH_LOG})['n0']
        self.assertEqual(set(parsed) | {'mfu'}, reported_metrics('disaggregated'))


if __name__ == '__main__':
    unittest.main()
