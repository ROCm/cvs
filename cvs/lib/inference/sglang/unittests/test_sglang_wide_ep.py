'''Unit tests for cvs/lib/inference/sglang/sglang_wide_ep_lib.py.'''

import unittest
from unittest import mock

from cvs.lib.inference.sglang.sglang_common import SGLANG_CLI_LATEST
from cvs.lib.inference.sglang.sglang_distributed_lib import SglangDistributed
from cvs.lib.inference.sglang.unittests._sglang_configs import sglang_config
from cvs.lib.inference.sglang.sglang_wide_ep_lib import SglangWideEP, distributed_controller_class

_STAGE = 'cvs.lib.inference.sglang.sglang_distributed_lib.stage_and_start_launch_script'
_SLEEP = 'cvs.lib.inference.sglang.sglang_distributed_lib.time.sleep'
_OK = 'WIDE_EP_PREFLIGHT={"gpus": 8, "mori": "0.1", "model_found": true}'


def _config(**server):
    fields = {
        'model': '/root/models/DeepSeek-V4.1-Flash',
        'tp': 16,
        'ep': True,
        'dp': 16,
        'engine_args': {'attention_backend': 'aiter', 'moe_a2a_backend': 'mori', 'mem_fraction_static': 0.7},
        **server,
    }
    return sglang_config('distributed', server=fields, hosts=['node-a', 'node-b'])


def _plain_config():
    return _config(ep=False, dp=1)


def _orch(dp_form='attn-dp-size'):
    orch = mock.Mock()
    orch.hosts = ['node-a', 'node-b']
    orch.exec_on_host.return_value = {'node-a': 'Mon Nov  9 12:00'}
    orch.exec.return_value = {'node-a': f'WIDE_EP_DP_ATTENTION={dp_form}\n'}
    return orch


def _controller(cls, config, orch=None):
    obj = cls(config, orch=orch or _orch())
    obj._sglang_cli = dict(SGLANG_CLI_LATEST)
    return obj


def _launch_bodies(obj):
    with mock.patch(_SLEEP), mock.patch(_STAGE) as stage:
        obj.launch_server()
    return [call.args[3] for call in stage.call_args_list]


class TestDistributedControllerClass(unittest.TestCase):
    def test_ep_selects_wide_ep_and_plain_selects_distributed(self):
        self.assertIs(distributed_controller_class(_config()), SglangWideEP)
        self.assertIs(distributed_controller_class(_plain_config()), SglangDistributed)


class TestLaunchFlags(unittest.TestCase):
    def test_wide_ep_launch_passes_expert_parallel_flags_on_every_rank(self):
        obj = _controller(SglangWideEP, _config())

        rank0, rank1 = _launch_bodies(obj)

        for body in (rank0, rank1):
            self.assertIn('--tp-size 16', body)
            self.assertIn('--pp-size 1', body)
            self.assertIn('--ep-size 16', body)
            self.assertIn('--attn-dp-size 16', body)
            self.assertNotIn('--dp-size', body)
            self.assertNotIn('--enable-dp-attention', body)
            self.assertIn('--deepep-mode normal', body)
            self.assertIn('--moe-a2a-backend mori', body)
            self.assertIn('--attention-backend aiter', body)
        self.assertIn('--node-rank 0', rank0)
        self.assertIn('--node-rank 1', rank1)

    def test_image_without_attn_dp_size_gets_dp_size_with_enable_dp_attention(self):
        obj = _controller(SglangWideEP, _config(), _orch(dp_form='enable-dp-attention'))

        for body in _launch_bodies(obj):
            self.assertIn('--dp-size 16', body)
            self.assertIn('--enable-dp-attention', body)
            self.assertNotIn('--attn-dp-size', body)

    def test_dp_attention_form_is_probed_once_per_run(self):
        obj = _controller(SglangWideEP, _config())

        _launch_bodies(obj)
        _launch_bodies(obj)

        probes = [c for c in obj.orch.exec.call_args_list if 'launch_server --help' in c.args[0]]
        self.assertEqual(len(probes), 1)
        self.assertEqual(probes[0].kwargs['hosts'], ['node-a'])

    def test_launch_fails_when_the_image_help_names_neither_dp_flag(self):
        orch = _orch()
        orch.exec.return_value = {'node-a': 'WIDE_EP_DP_ATTENTION=unknown\n'}
        obj = _controller(SglangWideEP, _config(), orch)

        with self.assertRaisesRegex(RuntimeError, 'could not find --attn-dp-size or --enable-dp-attention'):
            _launch_bodies(obj)

    def test_plain_distributed_launch_has_no_expert_parallel_flags(self):
        obj = _controller(SglangDistributed, _plain_config())

        for body in _launch_bodies(obj):
            self.assertIn('--tp-size 16', body)
            for flag in ('--ep-size', '--dp-size', '--enable-dp-attention', '--deepep-mode'):
                self.assertNotIn(flag, body)

    def test_deepep_mode_from_config_reaches_the_launch(self):
        obj = _controller(SglangWideEP, _config(engine_args={'deepep_mode': 'low_latency', 'moe_a2a_backend': 'mori'}))
        self.assertIn('--deepep-mode low_latency', _launch_bodies(obj)[0])

    def test_server_env_exports_expert_parallel_sizes(self):
        body = _controller(SglangWideEP, _config())._server_env_body()
        self.assertIn('export EP=16\n', body)
        self.assertIn('export ATTN_DP=16\n', body)
        self.assertIn('export TP=16\n', body)

    def test_plain_distributed_env_has_no_expert_parallel_exports(self):
        body = _controller(SglangDistributed, _plain_config())._server_env_body()
        self.assertNotIn('export EP=', body)
        self.assertNotIn('export ATTN_DP=', body)


class TestPreflight(unittest.TestCase):
    def _obj(self, out_dict, **server):
        obj = _controller(SglangWideEP, _config(**server))
        obj.orch.exec = mock.Mock(return_value=out_dict)
        return obj

    def test_runs_in_the_container_on_every_server_node(self):
        obj = self._obj({'node-a': _OK, 'node-b': _OK})

        self.assertEqual(obj.wide_ep_preflight_failures(), [])

        cmd = obj.orch.exec.call_args.args[0]
        self.assertIn('/root/models/DeepSeek-V4.1-Flash', cmd)
        self.assertTrue(cmd.split('2>&1')[0].rstrip().endswith('1'))
        self.assertEqual(obj.orch.exec.call_args.kwargs['hosts'], ['node-a', 'node-b'])

    def test_reports_mori_missing_on_one_node(self):
        bad = 'WIDE_EP_PREFLIGHT={"gpus": 8, "mori_error": "ImportError: libmori.so", "model_found": true}'
        failures = self._obj({'node-a': _OK, 'node-b': bad}).wide_ep_preflight_failures()
        self.assertEqual(len(failures), 1)
        self.assertIn('node-b: MoRI is not importable', failures[0])

    def test_reports_a_node_the_orchestrator_returned_nothing_for(self):
        failures = self._obj({'node-a': _OK}).wide_ep_preflight_failures()
        self.assertEqual(failures, ['node-b: no preflight output from the orchestrator'])

    def test_skips_mori_when_another_a2a_backend_is_selected(self):
        probe = 'WIDE_EP_PREFLIGHT={"gpus": 8, "model_found": true}'
        obj = self._obj({'node-a': probe, 'node-b': probe}, engine_args={'moe_a2a_backend': 'mooncake'})

        self.assertEqual(obj.wide_ep_preflight_failures(), [])
        self.assertTrue(obj.orch.exec.call_args.args[0].split('2>&1')[0].rstrip().endswith('0'))


class TestGpuCounts(unittest.TestCase):
    def test_records_expert_and_attention_dp(self):
        obj = _controller(SglangWideEP, _config())
        topo = {
            'groups': {'server': {'per_node': {'node-a': 8, 'node-b': 8}, 'total': 16}},
            'total_occupied_gpus': 16,
        }
        with mock.patch(
            'cvs.lib.inference.sglang.sglang_distributed_lib.collect_sglang_gpu_topology',
            return_value=topo,
        ):
            result = obj.sglang_distributed_gpu_counts()

        self.assertEqual(result['configured_tp'], 16)
        self.assertEqual(result['configured_pp'], 1)
        self.assertEqual(result['configured_ep'], 16)
        self.assertEqual(result['configured_attn_dp'], 16)
        self.assertEqual(result['total_occupied_gpus'], 16)


if __name__ == '__main__':
    unittest.main()
