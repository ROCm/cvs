'''Unit tests for cvs/lib/inference/sglang/sglang_single_lib.py.'''

import copy
import unittest
from unittest import mock

from cvs.lib.inference.sglang import sglang_single_lib
from cvs.lib.inference.sglang.sglang_common import SGLANG_CLI_LATEST
from cvs.lib.inference.sglang.sglang_single_lib import SglangSingle
from cvs.lib.inference.sglang.sglang_parsing import reported_metrics
from cvs.lib.inference.sglang.unittests._fixtures import BENCH_LOG, CELL, perf_cell, sglang_config

_RESULTS = {'n0': {'benchmark_duration': '10', 'total_input_tokens': '1000', 'total_generated_tokens': '1000'}}
_SERVER = {'engine_args': {'attention_backend': 'aiter', 'mem_fraction_static': 0.6, 'log_level': 'debug'}}


def _orch():
    orch = mock.Mock(hosts=['n0'])
    orch.exec_on_host.return_value = {'n0': 'Mon Nov  9 12:00'}
    orch.exec.side_effect = lambda cmd, hosts=None, **_kwargs: {host: {'exit_code': 0} for host in hosts or ['n0']}
    return orch


class TestHosts(unittest.TestCase):
    def test_config_without_hosts_fails(self):
        with self.assertRaisesRegex(ValueError, 'requires a config loaded with a cluster.json node_dict'):
            SglangSingle(sglang_config('single', hosts=[]), orch=_orch())


class TestCommands(unittest.TestCase):
    def setUp(self):
        cell = CELL.format(tp=8, pp=1)
        self.config = sglang_config(
            'single',
            server=_SERVER,
            env={'NCCL_DEBUG': 'INFO', 'EXTRA': '1'},
            sweeps={cell: {'num_prompts': 7, 'random_range_ratio': 0.5}},
            runs=[cell],
            enforce_thresholds=False,
            sglang={'model_num_params': 1e9, 'peak_gpu_tflops': 100},
        )
        self.orch = _orch()
        self.im = SglangSingle(self.config, orch=self.orch)
        self.im._sglang_cli = dict(SGLANG_CLI_LATEST)

    def test_env_script_and_launch_read_the_config(self):
        with (
            mock.patch.object(sglang_single_lib, 'stage_and_start_launch_script') as stage,
            mock.patch.object(sglang_single_lib.time, 'sleep'),
        ):
            self.im.setup_server_container_env()
            self.im.launch_server()
        env = self.orch.exec.call_args_list[-1].args[0]
        for line in ('export NCCL_DEBUG=INFO', 'export TP=8', 'export EXTRA=1', 'export MODEL=/root/models/m'):
            self.assertIn(line, env)
        body = stage.call_args.args[3]
        for line in ('--port 8010 ', '--tp-size 8 ', '--mem-fraction-static 0.6 ', '--attention-backend aiter '):
            self.assertIn(line, body)
        self.assertTrue(body.endswith('    --log-level debug\n'))

    def test_cell_client_command_mfu_and_gating(self):
        self.im.poll_for_inference_completion = mock.Mock()
        self.im.inference_results_dict = copy.deepcopy(_RESULTS)
        with mock.patch.object(sglang_single_lib.time, 'sleep'):
            self.im.benchserv_test_random(perf_cell(self.config))
        client = self.orch.exec_cmd_list.call_args.args[0][0]
        for flag in (
            '--num-prompts 7 ',
            '--random-range-ratio 0.5 ',
            '--max-concurrency 32 ',
            '--random-input-len 1024 ',
            '--random-output-len 256 ',
            '--host 127.0.0.1 --port 8010 ',
        ):
            self.assertIn(flag, client)
        self.assertEqual(self.im.inference_results_dict['n0']['mfu'], '0.001500')
        with mock.patch.object(
            sglang_single_lib, 'verify_inference_results_subtests_common', return_value=(True, '')
        ) as verify:
            self.im.verify_inference_results_subtests(mock.Mock(), 'bench_serv', {})
        self.assertIs(verify.call_args.kwargs['enforce_thresholds'], False)


class TestParsedMetrics(unittest.TestCase):
    def test_parsed_metrics_are_the_ones_sglang_reports_in_this_mode(self):
        im = SglangSingle(sglang_config('single'), orch=mock.Mock(hosts=['n0', 'n1']))
        im._bench_num_prompts = 100
        parsed = im.get_inference_results_dict({'n0': BENCH_LOG})['n0']
        self.assertEqual(set(parsed) | {'mfu'}, reported_metrics('single'))


if __name__ == '__main__':
    unittest.main()
