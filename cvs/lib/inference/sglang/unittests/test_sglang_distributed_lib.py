'''Unit tests for cvs/lib/inference/sglang/sglang_distributed_lib.py.'''

import unittest
from unittest import mock

from cvs.lib.inference.sglang import sglang_distributed_lib
from cvs.lib.inference.sglang.sglang_common import SGLANG_CLI_LATEST
from cvs.lib.inference.sglang.sglang_distributed_lib import SglangDistributed
from cvs.lib.inference.sglang.sglang_parsing import reported_metrics
from cvs.lib.inference.sglang.unittests._fixtures import BENCH_LOG, CELL, perf_cell, sglang_config


class TestHosts(unittest.TestCase):
    def test_config_without_hosts_fails(self):
        orch = mock.Mock(hosts=[])
        with self.assertRaisesRegex(ValueError, 'requires a config loaded with a cluster.json node_dict'):
            SglangDistributed(sglang_config('distributed', hosts=[]), orch=orch)


class TestCommands(unittest.TestCase):
    def setUp(self):
        cell = CELL.format(tp=2, pp=2)
        self.config = sglang_config(
            'distributed',
            server={
                'tp': 2,
                'pp': 2,
                'engine_args': {'attention_backend': 'aiter', 'mem_fraction_static': 0.6, 'log_level': 'debug'},
            },
            env={'NCCL_IB_HCA': 'rdma9'},
            sweeps={cell: {'num_prompts': 7, 'random_range_ratio': 0.5}},
            runs=[cell],
            sglang={'model_num_params': 1e9, 'peak_gpu_tflops': 100},
        )
        self.orch = mock.Mock(hosts=['n0', 'n1'])
        self.orch.exec_on_host.return_value = {'n0': 'Mon Nov  9 12:00'}
        self.orch.exec.return_value = {}
        self.im = SglangDistributed(self.config, orch=self.orch)
        self.im._sglang_cli = dict(SGLANG_CLI_LATEST)

    def test_env_script_and_launch_read_the_config(self):
        env = self.im._server_env_body()
        for line in ('export NCCL_IB_HCA=rdma9\n', 'export TP=2\n', 'export PP=2\n'):
            self.assertIn(line, env)
        with (
            mock.patch.object(sglang_distributed_lib, 'stage_and_start_launch_script') as stage,
            mock.patch.object(sglang_distributed_lib.time, 'sleep'),
        ):
            self.im.launch_server()
        rank0, rank1 = (call.args[3] for call in stage.call_args_list)
        for body in (rank0, rank1):
            for flag in (
                '--port 8010 ',
                '--tp-size 2 ',
                '--pp-size 2 ',
                '--dist-init-addr n0:41000 ',
                '--mem-fraction-static 0.6 ',
                '--attention-backend aiter ',
            ):
                self.assertIn(flag, body)
            self.assertTrue(body.endswith('    --log-level debug\n'))
        self.assertIn('--node-rank 1 ', rank1)

    def test_cell_client_command_and_mfu(self):
        self.im.poll_for_inference_completion = mock.Mock()
        self.im.inference_results_dict = {
            'n0': {'benchmark_duration': '10', 'total_input_tokens': '1000', 'total_generated_tokens': '1000'}
        }
        with mock.patch.object(sglang_distributed_lib.time, 'sleep'):
            self.im.benchserv_test_random(perf_cell(self.config))
        client = self.orch.exec.call_args.args[0]
        self.assertEqual(self.orch.exec.call_args.kwargs['hosts'], ['n0'])
        for flag in ('--num-prompts 7 ', '--random-range-ratio 0.5 ', '--max-concurrency 32 ', '--port 8010 '):
            self.assertIn(flag, client)
        self.assertEqual(self.im.inference_results_dict['n0']['mfu'], '0.003000')


class TestParsedMetrics(unittest.TestCase):
    def test_parsed_metrics_are_the_ones_sglang_reports_in_this_mode(self):
        im = SglangDistributed(sglang_config('distributed'), orch=mock.Mock(hosts=['n0', 'n1']))
        im._bench_num_prompts = 100
        parsed = im.get_inference_results_dict({'n0': BENCH_LOG})['n0']
        self.assertEqual(set(parsed) | {'mfu'}, reported_metrics('distributed'))


if __name__ == '__main__':
    unittest.main()
