'''Unit tests for cvs/lib/inference/sglang/sglang_common.py.'''

import unittest
from unittest import mock

import pytest

from cvs.lib import globals as cvs_globals
from cvs.lib.inference.sglang import sglang_common
from cvs.lib.inference.sglang.sglang_disagg_lib import SglangDisaggPD
from cvs.lib.inference.sglang.sglang_distributed_lib import SglangDistributed
from cvs.lib.inference.sglang.sglang_single_lib import SglangSingle
from cvs.unittests.support import TMP


def _orch_with_token_file():
    orch = mock.Mock()

    def _exec(cmd, **kwargs):
        hosts = kwargs.get('hosts') or ['n0']
        return {host: {'exit_code': 0, 'output': ''} for host in hosts}

    orch.exec.side_effect = _exec
    return orch


_SAMPLE_BENCH_LOG = """
Successful requests: 100
Benchmark duration (s): 120.5
Total input tokens: 819200
Total generated tokens: 51200
Request throughput (req/s): 0.833333
Output token throughput (tok/s): 426.666667
Mean TTFT (ms): 45.5
Median TTFT (ms): 40.0
P99 TTFT (ms): 120.0
Mean TPOT (ms): 12.5
Median TPOT (ms): 12.9
P99 TPOT (ms): 18.0
Mean ITL (ms): 11.0
Median ITL (ms): 10.5
P99 ITL (ms): 16.0
Mean E2E Latency (ms): 250.0
Median E2E Latency (ms): 240.0
P90 E2E Latency (ms): 300.0
P95 E2E Latency (ms): 320.0
P99 E2E Latency (ms): 350.0
Serving Benchmark Result
"""


# Records only pytest.fail(); an AssertionError escapes, since bare asserts are stripped under python -O.
class _FakeSubtests:
    def __init__(self):
        self.failures = []

    class _Ctx:
        def __init__(self, outer):
            self._outer = outer

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            if exc_type is not None and issubclass(exc_type, pytest.fail.Exception):
                self._outer.failures.append(exc)
                return True
            return False

    def test(self, **kwargs):
        return self._Ctx(self)


class TestSglangCommonHelpers(unittest.TestCase):
    def test_hsa_force_fine_grain_pcie_uses_config_or_defaults_to_one(self):
        self.assertEqual(sglang_common.hsa_force_fine_grain_pcie(None), '1')
        self.assertEqual(sglang_common.hsa_force_fine_grain_pcie({}), '1')
        self.assertEqual(
            sglang_common.hsa_force_fine_grain_pcie({'hsa_force_fine_grain_pcie': '  '}),
            '1',
        )
        self.assertEqual(
            sglang_common.hsa_force_fine_grain_pcie({'hsa_force_fine_grain_pcie': '0'}),
            '0',
        )
        self.assertEqual(
            sglang_common.hsa_force_fine_grain_pcie(
                {'container_config': {'env_dict': {'HSA_FORCE_FINE_GRAIN_PCIE': '0'}}}
            ),
            '0',
        )
        self.assertEqual(
            sglang_common.hsa_force_fine_grain_pcie(
                {
                    'hsa_force_fine_grain_pcie': '1',
                    'container_config': {'env_dict': {'HSA_FORCE_FINE_GRAIN_PCIE': '0'}},
                }
            ),
            '1',
        )

    def test_env_scripts_export_configured_hsa_force_fine_grain_pcie(self):
        inf_dict = {
            'nccl_debug': 'ERROR',
            'nccl_ib_hca': 'rdma0',
            'nccl_ib_gid_index': '1',
            'nccl_socket_ifname': 'eno0',
            'gloo_socket_ifname': 'eno0',
            'hsa_force_fine_grain_pcie': '0',
            'prefill_coordinator_addr': '10.0.0.1',
            'prefill_coordinator_port': '40001',
            'decode_coordinator_addr': '10.0.0.2',
            'decode_coordinator_port': '40002',
        }
        bp_dict = {
            'model': '/root/models/m',
            'tensor_parallelism': '8',
            'pipeline_parallelism': '1',
        }

        distributed = SglangDistributed.__new__(SglangDistributed)
        distributed.inf_dict = dict(inf_dict)
        distributed.bp_dict = dict(bp_dict)
        self.assertIn('export HSA_FORCE_FINE_GRAIN_PCIE=0\n', distributed._server_env_body())
        distributed.inf_dict.pop('hsa_force_fine_grain_pcie')
        self.assertIn('export HSA_FORCE_FINE_GRAIN_PCIE=1\n', distributed._server_env_body())

        single = SglangSingle.__new__(SglangSingle)
        single.inf_dict = dict(inf_dict)
        single.bp_dict = dict(bp_dict)
        single.execution_hosts = ['n0']
        single.orch = mock.Mock()
        single_cmds = []
        single._container_exec = lambda cmd, **kwargs: single_cmds.append(cmd) or {}

        disagg = SglangDisaggPD.__new__(SglangDisaggPD)
        disagg.inf_dict = dict(inf_dict)
        disagg.bp_dict = dict(bp_dict)
        disagg.orch = mock.Mock()
        disagg.prefill_node_list = ['prefill0']
        disagg.decode_node_list = ['decode0']
        disagg.proxy_node = ['proxy0']
        disagg.benchmark_serv_node = ['bench0']
        disagg_cmds = []
        disagg._container_exec = lambda cmd, **kwargs: disagg_cmds.append(cmd) or {}

        single_sleep = 'cvs.lib.inference.sglang.sglang_single_lib.time.sleep'
        disagg_sleep = 'cvs.lib.inference.sglang.sglang_disagg_lib.time.sleep'
        with mock.patch(single_sleep), mock.patch(disagg_sleep):
            single.setup_server_container_env()
            disagg.setup_prefill_container_env()
            disagg.setup_decode_container_env()
            disagg.setup_proxy_router_container_env()
            disagg.setup_benchmark_serv_container_env()

        self.assertEqual(len(single_cmds), 1)
        self.assertIn('export HSA_FORCE_FINE_GRAIN_PCIE=0\n', single_cmds[0])
        self.assertEqual(len(disagg_cmds), 4)
        for cmd in disagg_cmds:
            self.assertIn('export HSA_FORCE_FINE_GRAIN_PCIE=0\n', cmd)

    def test_env_scripts_read_hf_token_from_file(self):
        hf_value = 'hf_secret_value'
        cred_file = '/home/user/.hf_token'
        inf_dict = {
            'nccl_debug': 'ERROR',
            'nccl_ib_hca': 'rdma0',
            'nccl_ib_gid_index': '1',
            'nccl_socket_ifname': 'eno0',
            'gloo_socket_ifname': 'eno0',
            'hsa_force_fine_grain_pcie': '1',
            'hf_token_file': cred_file,
            'prefill_coordinator_addr': '10.0.0.1',
            'prefill_coordinator_port': '40001',
            'decode_coordinator_addr': '10.0.0.2',
            'decode_coordinator_port': '40002',
        }
        bp_dict = {
            'model': 'org/model',
            'tensor_parallelism': '8',
            'pipeline_parallelism': '1',
            'add_export_env': [f'HF_TOKEN={hf_value}', 'FOO=bar'],
        }

        distributed = SglangDistributed.__new__(SglangDistributed)
        distributed.inf_dict = dict(inf_dict)
        distributed.bp_dict = dict(bp_dict)
        body = distributed._server_env_body()
        self.assertNotIn(hf_value, body)
        self.assertIn('if [ ! -s /home/user/.hf_token ]; then ', body)
        self.assertIn('exit 1', body)
        self.assertIn("export HF_TOKEN=\"$(tr -d '[:space:]' < /home/user/.hf_token)\"", body)
        self.assertNotIn('else export HF_TOKEN=', body)
        self.assertIn('export FOO=bar', body)
        self.assertNotIn('export HF_TOKEN=hf_', body)

        single = SglangSingle.__new__(SglangSingle)
        single.inf_dict = dict(inf_dict)
        single.bp_dict = dict(bp_dict)
        single.orch = _orch_with_token_file()
        single.execution_hosts = ['n0']
        single_cmds = []
        single._container_exec = lambda cmd, **kwargs: single_cmds.append(cmd) or {}

        disagg = SglangDisaggPD.__new__(SglangDisaggPD)
        disagg.inf_dict = dict(inf_dict)
        disagg.bp_dict = dict(bp_dict)
        disagg.orch = _orch_with_token_file()
        disagg.prefill_node_list = ['prefill0']
        disagg.decode_node_list = ['decode0']
        disagg.proxy_node = ['proxy0']
        disagg.benchmark_serv_node = ['bench0']
        disagg_cmds = []
        disagg._container_exec = lambda cmd, **kwargs: disagg_cmds.append(cmd) or {}

        single_sleep = 'cvs.lib.inference.sglang.sglang_single_lib.time.sleep'
        disagg_sleep = 'cvs.lib.inference.sglang.sglang_disagg_lib.time.sleep'
        with mock.patch(single_sleep), mock.patch(disagg_sleep):
            single.setup_server_container_env()
            disagg.setup_prefill_container_env()
            disagg.setup_decode_container_env()
            disagg.setup_proxy_router_container_env()
            disagg.setup_benchmark_serv_container_env()

        for cmd in single_cmds + disagg_cmds:
            self.assertNotIn(hf_value, cmd)
            self.assertNotIn('export HF_TOKEN=hf_', cmd)
            self.assertIn('/home/user/.hf_token', cmd)
            self.assertIn('tr -d', cmd)

    def test_local_model_keeps_optional_token_export(self):
        line = sglang_common.hf_token_export_line('/home/user/.hf_token', '/root/models/DeepSeek-R1')
        self.assertIn('else export HF_TOKEN=; fi\n', line)
        self.assertNotIn('exit 1', line)

    def test_downloaded_model_fails_when_token_file_is_not_configured(self):
        line = sglang_common.hf_token_export_line('', 'meta-llama/Llama-3.1-70B-Instruct')
        self.assertIn('exit 1', line)
        self.assertNotIn('export HF_TOKEN=', line)

    def test_require_hf_token_skips_local_models(self):
        orch = mock.Mock()
        sglang_common.require_hf_token_on_nodes(orch, '/home/user/.hf_token', '/root/models/m', hosts=['n0'])
        orch.exec.assert_not_called()

    def test_require_hf_token_fails_when_the_file_is_missing_on_a_node(self):
        orch = mock.Mock()
        orch.exec.return_value = {
            'n0': {'exit_code': 0, 'output': ''},
            'n1': {'exit_code': 1, 'output': ''},
        }
        cvs_globals.error_list = []
        sglang_common.require_hf_token_on_nodes(
            orch,
            '/home/user/.hf_token',
            'meta-llama/Llama-3.1-70B-Instruct',
            hosts=['n0', 'n1'],
        )
        self.assertTrue(any('n1' in msg and 'missing or empty' in msg for msg in cvs_globals.error_list))
        orch.exec.assert_called_once()
        args, kwargs = orch.exec.call_args
        self.assertIn('test -s', args[0])
        self.assertEqual(kwargs.get('hosts'), ['n0', 'n1'])
        self.assertTrue(kwargs.get('detailed'))

    def test_require_hf_token_passes_when_the_file_is_on_the_nodes(self):
        orch = mock.Mock()
        orch.exec.return_value = {'n0': {'exit_code': 0, 'output': ''}}
        cvs_globals.error_list = []
        sglang_common.require_hf_token_on_nodes(orch, '/home/user/.hf_token', 'org/model', hosts=['n0'])
        self.assertEqual(cvs_globals.error_list, [])

    def _cleanup_orch(self, hosts):
        handle = mock.Mock()
        handle.host_list = list(hosts)
        orch = mock.Mock()
        orch.hosts = list(hosts)
        orch.head = handle
        orch.all = handle
        return orch, handle

    def test_log_cleanup_uses_passwordless_sudo_when_available(self):
        orch, handle = self._cleanup_orch(['n0'])
        with mock.patch(
            'cvs.lib.inference.sglang.sglang_common.get_passwordless_sudo_status',
            return_value={'n0': True},
        ):
            sglang_common.cleanup_sglang_log_dir(orch, '/logs/sglang')

        handle.exec.assert_called_once_with(
            'sudo -n rm -rf /logs/sglang && mkdir -p /logs/sglang',
            timeout=60,
        )
        handle.exec_cmd_list.assert_not_called()

    def test_log_cleanup_skips_sudo_when_passwordless_sudo_is_unavailable(self):
        orch, handle = self._cleanup_orch(['n0', 'n1'])
        with (
            mock.patch(
                'cvs.lib.inference.sglang.sglang_common.get_passwordless_sudo_status',
                return_value={'n0': False, 'n1': False},
            ),
            self.assertLogs(level='INFO') as logs,
        ):
            sglang_common.cleanup_sglang_log_dir(orch, '/logs/sglang')

        handle.exec.assert_called_once_with(
            'rm -rf /logs/sglang && mkdir -p /logs/sglang',
            timeout=60,
        )
        handle.exec_cmd_list.assert_not_called()
        self.assertIn(
            'Passwordless sudo unavailable on 2 host(s); log cleanup will not use sudo',
            '\n'.join(logs.output),
        )

    def test_first_output(self):
        self.assertEqual(sglang_common.first_output({'a': 'x'}), 'x')
        self.assertEqual(sglang_common.first_output({}), '')

    def test_normalize_hosts(self):
        self.assertEqual(sglang_common.normalize_hosts(None), [])
        self.assertEqual(sglang_common.normalize_hosts('host1'), ['host1'])

    def test_launch_script_start_cmd_quotes_paths_and_nohups_with_bash(self):
        cmd = sglang_common.launch_script_start_cmd(
            f'{TMP}/server_launch_script.sh',
            'python3 -m sglang.launch_server --host 0.0.0.0\n',
            f'{TMP}/server_env_script.sh',
            '/logs/node a/server.log',
        )
        self.assertTrue(cmd.startswith('bash -c '))
        self.assertIn('cat > /tmp/server_launch_script.sh', cmd)
        self.assertIn('python3 -m sglang.launch_server --host 0.0.0.0', cmd)
        self.assertIn('chmod 755 /tmp/server_launch_script.sh', cmd)
        self.assertIn('/logs/node a', cmd)
        self.assertIn('source /tmp/server_env_script.sh', cmd)
        self.assertIn('nohup bash /tmp/server_launch_script.sh', cmd)
        self.assertIn('2>&1 &', cmd)

    def test_stage_and_start_launch_script_execs_on_normalized_hosts(self):
        seen = {}

        def exec_in_container(cmd, hosts=None):
            seen['cmd'] = cmd
            seen['hosts'] = hosts
            return {'n0': ''}

        sglang_common.stage_and_start_launch_script(
            exec_in_container,
            'n0',
            f'{TMP}/prefill_launch_script.sh',
            'export NNODES=1\n',
            f'{TMP}/prefill_env_script.sh',
            '/logs/prefill_node0/prefill_server.log',
        )
        self.assertEqual(seen['hosts'], ['n0'])
        self.assertIn('nohup bash /tmp/prefill_launch_script.sh', seen['cmd'])

    def test_resolve_single_execution_hosts_uses_first_cluster_node(self):
        hosts = sglang_common.resolve_single_execution_hosts(
            {
                'node_dict': {
                    'node-a': {'mgmt_ip': 'node-a'},
                    'node-b': {'mgmt_ip': 'node-b'},
                }
            }
        )
        self.assertEqual(hosts, ['node-a'])

    def test_resolve_single_execution_hosts_rejects_empty_cluster(self):
        with self.assertRaisesRegex(ValueError, 'at least one host'):
            sglang_common.resolve_single_execution_hosts({'node_dict': {}})

    def test_resolve_distributed_execution_hosts_takes_first_nnodes(self):
        cluster = {
            'node_dict': {
                'node-a': {'mgmt_ip': 'node-a'},
                'node-b': {'mgmt_ip': 'node-b'},
                'node-c': {'mgmt_ip': 'node-c'},
            }
        }
        hosts = sglang_common.resolve_distributed_execution_hosts(cluster, {'nnodes': 2})
        self.assertEqual(hosts, ['node-a', 'node-b'])

    def test_resolve_distributed_execution_hosts_ignores_pinned_server_list(self):
        cluster = {
            'node_dict': {
                'node-a': {'mgmt_ip': 'node-a'},
                'node-b': {'mgmt_ip': 'node-b'},
            }
        }
        hosts = sglang_common.resolve_distributed_execution_hosts(
            cluster,
            {
                'nnodes': 2,
                'server_node_list': ['node-b', 'node-a'],
                'benchmark_serv_node': 'node-b',
            },
        )
        self.assertEqual(hosts, ['node-a', 'node-b'])

    def test_resolve_distributed_execution_hosts_rejects_nnodes_less_than_2(self):
        with self.assertRaisesRegex(ValueError, 'nnodes >= 2'):
            sglang_common.resolve_distributed_execution_hosts(
                {'node_dict': {'node-a': {}, 'node-b': {}}},
                {'nnodes': 1},
            )

    def test_resolve_distributed_execution_hosts_rejects_nnodes_larger_than_cluster(self):
        with self.assertRaisesRegex(ValueError, 'requests 4 nodes'):
            sglang_common.resolve_distributed_execution_hosts(
                {'node_dict': {'node-a': {}, 'node-b': {}}},
                {'nnodes': 4},
            )

    def test_assign_disagg_pd_roles_two_nodes(self):
        roles = sglang_common.assign_disagg_pd_roles(['n0', 'n1', 'n2'], 2)
        self.assertEqual(roles['prefill_node_list'], ['n0'])
        self.assertEqual(roles['decode_node_list'], ['n1'])
        self.assertEqual(roles['proxy_router_node'], 'n0')
        self.assertEqual(roles['benchmark_serv_node'], 'n0')
        self.assertEqual(roles['prefill_coordinator_addr'], 'n0')
        self.assertEqual(roles['decode_coordinator_addr'], 'n1')

    def test_assign_disagg_pd_roles_four_and_six_nodes(self):
        four = sglang_common.assign_disagg_pd_roles(['n0', 'n1', 'n2', 'n3'], 4)
        self.assertEqual(four['prefill_node_list'], ['n0', 'n2'])
        self.assertEqual(four['decode_node_list'], ['n1', 'n3'])
        six = sglang_common.assign_disagg_pd_roles(['n0', 'n1', 'n2', 'n3', 'n4', 'n5'], 6)
        self.assertEqual(six['prefill_node_list'], ['n0', 'n2', 'n3'])
        self.assertEqual(six['decode_node_list'], ['n1', 'n4', 'n5'])

    def test_assign_disagg_pd_roles_rejects_odd_and_too_small(self):
        with self.assertRaisesRegex(ValueError, 'even nnodes'):
            sglang_common.assign_disagg_pd_roles(['n0', 'n1', 'n2'], 3)
        with self.assertRaisesRegex(ValueError, 'nnodes >= 2'):
            sglang_common.assign_disagg_pd_roles(['n0', 'n1'], 1)
        with self.assertRaisesRegex(ValueError, 'at least 2 cluster.json hosts'):
            sglang_common.assign_disagg_pd_roles(['n0'], 2)
        with self.assertRaisesRegex(ValueError, 'requests 4 nodes'):
            sglang_common.assign_disagg_pd_roles(['n0', 'n1'], 4)

    def test_resolve_disagg_execution_roles_rejects_cluster_smaller_than_two(self):
        with self.assertRaisesRegex(ValueError, 'at least 2 cluster.json hosts'):
            sglang_common.resolve_disagg_execution_roles(
                {'node_dict': {'n0': {}}},
                {'nnodes': 2},
            )

    def test_disagg_bind_roles_requires_stamped_pd_lists(self):
        from cvs.lib.inference.sglang.sglang_disagg_lib import SglangDisaggPD

        obj = SglangDisaggPD.__new__(SglangDisaggPD)
        obj.inf_dict = {'_execution_hosts': ['n0', 'n1'], 'nnodes': 2}
        with self.assertRaisesRegex(ValueError, 'load_variant\\(\\) to stamp PD roles'):
            obj._bind_roles()

    def test_disagg_bind_roles_consumes_stamped_lists(self):
        from cvs.lib.inference.sglang.sglang_disagg_lib import SglangDisaggPD

        obj = SglangDisaggPD.__new__(SglangDisaggPD)
        obj.inf_dict = {
            'prefill_node_list': ['n0'],
            'decode_node_list': ['n1'],
            'proxy_router_node': 'n0',
            'benchmark_serv_node': 'n0',
        }
        obj._bind_roles()
        self.assertEqual(obj.prefill_node_list, ['n0'])
        self.assertEqual(obj.decode_node_list, ['n1'])
        self.assertEqual(obj.proxy_node, ['n0'])
        self.assertEqual(obj.benchmark_serv_node, ['n0'])

    def _proxy_router_launch(self, cli):
        obj = SglangDisaggPD.__new__(SglangDisaggPD)
        obj.inf_dict = {
            'prefill_coordinator_addr': '10.0.0.1',
            'prefill_serv_port': '30001',
            'decode_coordinator_addr': '10.0.0.2',
            'decode_serv_port': '30002',
            'proxy_router_serv_port': '8000',
            'log_dir': '/logs/sglang',
        }
        obj.bp_dict = {'model': '/root/models/DeepSeek-R1-0528'}
        obj.log_dir = '/logs/sglang'
        obj.prefill_node_list = ['proxy0']
        obj.proxy_node = ['proxy0']
        obj._sglang_cli = cli

        with (
            mock.patch('cvs.lib.inference.sglang.sglang_disagg_lib.stage_and_start_launch_script') as stage,
            mock.patch('cvs.lib.inference.sglang.sglang_disagg_lib.time.sleep'),
        ):
            obj.launch_proxy_router()

        stage.assert_called_once()
        self.assertEqual(stage.call_args.args[1], ['proxy0'])
        self.assertEqual(stage.call_args.args[2], '/tmp/proxy_router_launch_script.sh')
        self.assertEqual(stage.call_args.args[5], '/logs/sglang/proxy_router_node/proxy_router.log')
        return stage.call_args.args[3]

    def test_proxy_router_launches_sgl_router_on_newer_images(self):
        self.assertEqual(
            self._proxy_router_launch(dict(sglang_common.SGLANG_CLI_LATEST)),
            "sgl-router \\\n"
            "    --model-id /root/models/DeepSeek-R1-0528 \\\n"
            "    --no-tokenizer \\\n"
            "    --worker-urls http://10.0.0.1:30001 http://10.0.0.2:30002 \\\n"
            "    --host 0.0.0.0 \\\n"
            "    --port 8000\n",
        )

    def test_proxy_router_launches_sglang_router_module_on_older_images(self):
        self.assertEqual(
            self._proxy_router_launch({**sglang_common.SGLANG_CLI_LATEST, 'sgl_router': False}),
            "python3 -m sglang_router.launch_router \\\n"
            "    --pd-disaggregation \\\n"
            "    --prefill http://10.0.0.1:30001 \\\n"
            "    --decode http://10.0.0.2:30002 \\\n"
            "    --host 0.0.0.0 \\\n"
            "    --port 8000 \\\n"
            "    --log-dir /logs/sglang\n",
        )

    def test_parse_sglang_cli_probe_reads_first_host_with_marker(self):
        out = {
            'n0': 'no marker here',
            'n1': 'noise\nCVS_SGLANG_CLI {"split_cuda_graph_flags": false, "sgl_router": false, '
            '"benchmark_serving_module": false}\n',
        }
        self.assertEqual(
            sglang_common.parse_sglang_cli_probe(out),
            {'split_cuda_graph_flags': False, 'sgl_router': False, 'benchmark_serving_module': False},
        )

    def test_parse_sglang_cli_probe_returns_none_without_usable_output(self):
        self.assertIsNone(sglang_common.parse_sglang_cli_probe({}))
        self.assertIsNone(sglang_common.parse_sglang_cli_probe({'n0': 'CVS_SGLANG_CLI {not json}'}))

    def test_probe_sglang_cli_falls_back_to_newest_layout_when_unreadable(self):
        exec_in_container = mock.Mock(return_value={'n0': 'Traceback'})
        cli = sglang_common.probe_sglang_cli(exec_in_container, ['n0'])
        self.assertEqual(cli, sglang_common.SGLANG_CLI_LATEST)
        self.assertIsNot(cli, sglang_common.SGLANG_CLI_LATEST)
        self.assertEqual(exec_in_container.call_args.kwargs['hosts'], ['n0'])

    def test_probe_sglang_cli_falls_back_to_newest_layout_when_exec_raises(self):
        exec_in_container = mock.Mock(side_effect=TimeoutError('ssh timed out'))
        cli = sglang_common.probe_sglang_cli(exec_in_container, ['n0'])
        self.assertEqual(cli, sglang_common.SGLANG_CLI_LATEST)
        self.assertIsNot(cli, sglang_common.SGLANG_CLI_LATEST)

    def test_parse_sglang_cli_config_maps_both_image_generations(self):
        newer = sglang_common.parse_sglang_cli_config(
            {
                'split_cuda_graph_flags': True,
                'router_binary': 'sgl-router',
                'benchmark_module': 'sglang.benchmark.serving',
            }
        )
        older = sglang_common.parse_sglang_cli_config(
            {
                'split_cuda_graph_flags': False,
                'router_binary': 'sglang_router.launch_router',
                'benchmark_module': 'sglang.bench_serving',
            }
        )
        self.assertEqual(newer, sglang_common.SGLANG_CLI_LATEST)
        self.assertEqual(
            older, {'split_cuda_graph_flags': False, 'sgl_router': False, 'benchmark_serving_module': False}
        )

    def test_parse_sglang_cli_config_rejects_bad_sections(self):
        valid = {
            'split_cuda_graph_flags': True,
            'router_binary': 'sgl-router',
            'benchmark_module': 'sglang.benchmark.serving',
        }
        cases = [
            ('not an object', ['sgl-router'], 'must be an object'),
            ('missing key', {'split_cuda_graph_flags': True}, 'missing'),
            ('unknown key', {**valid, 'extra': 1}, 'unknown'),
            ('string flag', {**valid, 'split_cuda_graph_flags': 'true'}, 'true or false'),
            ('bad router', {**valid, 'router_binary': 'router'}, 'router_binary must be one of'),
            ('bad benchmark', {**valid, 'benchmark_module': 'bench'}, 'benchmark_module must be one of'),
        ]
        for name, section, message in cases:
            with self.subTest(name):
                with self.assertRaisesRegex(ValueError, message):
                    sglang_common.parse_sglang_cli_config(section)

    def test_resolve_sglang_cli_uses_config_without_probing(self):
        owner = mock.Mock(spec=['_container_exec', 'inf_dict'])
        owner.inf_dict = {
            'sglang_cli': {
                'split_cuda_graph_flags': False,
                'router_binary': 'sglang_router.launch_router',
                'benchmark_module': 'sglang.bench_serving',
            }
        }
        cli = sglang_common.resolve_sglang_cli(owner, ['n0'])
        self.assertEqual(cli, {'split_cuda_graph_flags': False, 'sgl_router': False, 'benchmark_serving_module': False})
        self.assertIs(sglang_common.resolve_sglang_cli(owner, ['n0']), cli)
        owner._container_exec.assert_not_called()

    def test_resolve_sglang_cli_rejects_invalid_config_instead_of_probing(self):
        owner = mock.Mock(spec=['_container_exec', 'inf_dict'])
        owner.inf_dict = {'sglang_cli': {'split_cuda_graph_flags': True}}
        with self.assertRaisesRegex(ValueError, 'sglang_cli requires'):
            sglang_common.resolve_sglang_cli(owner, ['n0'])
        owner._container_exec.assert_not_called()

    def test_resolve_sglang_cli_probes_when_config_has_no_section(self):
        owner = mock.Mock(spec=['_container_exec', 'inf_dict'])
        owner.inf_dict = {}
        owner._container_exec.return_value = {
            'n0': 'CVS_SGLANG_CLI {"split_cuda_graph_flags": false, "sgl_router": false, '
            '"benchmark_serving_module": false}'
        }
        cli = sglang_common.resolve_sglang_cli(owner, ['n0'])
        self.assertFalse(cli['sgl_router'])
        owner._container_exec.assert_called_once()

    def test_resolve_sglang_cli_caches_the_fallback_after_a_failed_probe(self):
        owner = mock.Mock(spec=['_container_exec'])
        owner._container_exec.side_effect = RuntimeError('no containers running')
        first = sglang_common.resolve_sglang_cli(owner, ['n0'])
        second = sglang_common.resolve_sglang_cli(owner, ['n0'])
        self.assertEqual(first, sglang_common.SGLANG_CLI_LATEST)
        self.assertIs(first, second)
        owner._container_exec.assert_called_once()

    def test_resolve_sglang_cli_reuses_a_cached_value_that_is_falsy(self):
        owner = mock.Mock(spec=['_container_exec'])
        owner._sglang_cli = {}
        self.assertEqual(sglang_common.resolve_sglang_cli(owner, ['n0']), {})
        owner._container_exec.assert_not_called()

    def test_resolve_sglang_cli_probes_once_per_owner(self):
        owner = mock.Mock(spec=['_container_exec'])
        owner._container_exec.return_value = {
            'n0': 'CVS_SGLANG_CLI {"split_cuda_graph_flags": false, "sgl_router": true, '
            '"benchmark_serving_module": false}'
        }
        first = sglang_common.resolve_sglang_cli(owner, ['n0'])
        second = sglang_common.resolve_sglang_cli(owner, ['n0'])
        self.assertIs(first, second)
        owner._container_exec.assert_called_once()

    def test_disagg_probes_the_first_prefill_node_once_for_every_role(self):
        obj = SglangDisaggPD.__new__(SglangDisaggPD)
        obj.prefill_node_list = ['p0', 'p1']
        obj.decode_node_list = ['d0']
        obj.proxy_node = ['p0']
        obj.benchmark_serv_node = ['p0']
        obj.orch = mock.Mock()
        obj.orch.exec.return_value = {
            'p0': 'CVS_SGLANG_CLI {"split_cuda_graph_flags": false, "sgl_router": false, '
            '"benchmark_serving_module": false}'
        }

        clis = [obj._resolve_cli() for _ in range(4)]

        obj.orch.exec.assert_called_once()
        self.assertEqual(obj.orch.exec.call_args.kwargs['hosts'], ['p0'])
        self.assertTrue(all(cli is clis[0] for cli in clis))
        self.assertFalse(clis[0]['sgl_router'])

    def test_cli_helpers_select_flags_for_each_image_generation(self):
        latest = dict(sglang_common.SGLANG_CLI_LATEST)
        older = {'split_cuda_graph_flags': False, 'sgl_router': False, 'benchmark_serving_module': False}
        self.assertEqual(
            sglang_common.cuda_graph_flags(latest), '--disable-decode-cuda-graph --disable-prefill-cuda-graph'
        )
        self.assertEqual(sglang_common.cuda_graph_flags(older), '--disable-cuda-graph')
        self.assertEqual(sglang_common.benchmark_serving_module(latest), 'sglang.benchmark.serving')
        self.assertEqual(sglang_common.benchmark_serving_module(older), 'sglang.bench_serving')
        self.assertEqual(sglang_common.random_length_flags(latest), ('--random-input-len', '--random-output-len'))
        self.assertEqual(sglang_common.random_length_flags(older), ('--random-input', '--random-output'))

    def _single_commands(self, cli):
        obj = SglangSingle.__new__(SglangSingle)
        obj.execution_hosts = ['n0']
        obj.log_dir = '/logs'
        obj.inf_dict = {'proxy_router_serv_port': '8000', 'log_level': 'info'}
        obj.bp_dict = {
            'model': 'm',
            'tensor_parallelism': '8',
            'memory_fraction': '0.85',
            'max_concurrency': '64',
            'inference_tests': {
                'bench_serv_random': {
                    'backend': 'sglang',
                    'num_prompts': '10',
                    'input_length': '1024',
                    'output_length': '256',
                    'random_range_ratio': '1.0',
                }
            },
        }
        obj._sglang_cli = cli
        obj.inference_results_dict = {}
        obj._container_exec_per_host = mock.Mock()
        obj.poll_for_inference_completion = mock.Mock()
        obj.verify_inference_results = mock.Mock()

        with (
            mock.patch('cvs.lib.inference.sglang.sglang_single_lib.stage_and_start_launch_script') as stage,
            mock.patch('cvs.lib.inference.sglang.sglang_single_lib.time.sleep'),
        ):
            obj.launch_server()
            obj.benchserv_test_random(verify=False)

        bench_cmd = obj._container_exec_per_host.call_args.args[0]('n0')
        return stage.call_args.args[3], bench_cmd

    def test_single_uses_newer_image_commands(self):
        launch, bench = self._single_commands(dict(sglang_common.SGLANG_CLI_LATEST))
        self.assertIn('--disable-decode-cuda-graph --disable-prefill-cuda-graph', launch)
        self.assertNotIn('--disable-cuda-graph', launch)
        self.assertIn('python3 -m sglang.benchmark.serving', bench)
        self.assertIn('--random-input-len 1024', bench)
        self.assertIn('--random-output-len 256', bench)

    def test_single_uses_older_image_commands(self):
        older = {'split_cuda_graph_flags': False, 'sgl_router': False, 'benchmark_serving_module': False}
        launch, bench = self._single_commands(older)
        self.assertIn('--disable-radix-cache --disable-cuda-graph', launch)
        self.assertIn('python3 -m sglang.bench_serving', bench)
        self.assertIn('--random-input 1024', bench)
        self.assertIn('--random-output 256', bench)

    def test_single_host_exec_uses_exec_on_host_first_node_only(self):
        from cvs.lib.inference.sglang.sglang_single_lib import SglangSingle

        obj = SglangSingle.__new__(SglangSingle)
        obj.execution_hosts = ['node-a']
        obj.orch = mock.Mock()
        obj.orch.exec_on_host.return_value = {'node-a': 'ok'}
        out = obj._host_exec('amd-smi', timeout=30)
        self.assertEqual(out, {'node-a': 'ok'})
        obj.orch.exec_on_host.assert_called_once_with('amd-smi', hosts=['node-a'], timeout=30)

    def test_distributed_host_exec_defaults_to_rank0(self):
        from cvs.lib.inference.sglang.sglang_distributed_lib import SglangDistributed

        obj = SglangDistributed.__new__(SglangDistributed)
        obj.benchmark_serv_node = 'rank0'
        obj.orch = mock.Mock()
        obj._host_exec('date')
        obj.orch.exec_on_host.assert_called_once_with('date', hosts=['rank0'], timeout=None)
        obj.orch.exec_on_host.reset_mock()
        obj._host_exec('amd-smi', hosts=['n0', 'n1'], timeout=15)
        obj.orch.exec_on_host.assert_called_once_with('amd-smi', hosts=['n0', 'n1'], timeout=15)

    def test_disagg_host_exec_defaults_to_head(self):
        from cvs.lib.inference.sglang.sglang_disagg_lib import SglangDisaggPD

        obj = SglangDisaggPD.__new__(SglangDisaggPD)
        obj.orch = mock.Mock()
        obj.orch.head_node = 'n0'
        obj._host_exec('dmesg')
        obj.orch.exec_on_host.assert_called_once_with('dmesg', hosts=['n0'], timeout=None)

    def test_add_cli_flags_block_includes_activated_long_context_flags(self):
        block = sglang_common.add_cli_flags_block(
            {
                'add_flags': ['--attention-backend aiter'],
                'lng_ctx_activate': True,
                'context_length': '262144',
                'chunked_prefill_size': '8192',
                'max_prefill_tokens': '8192',
            },
            indent='',
        )

        self.assertEqual(
            block.splitlines(),
            [
                '--attention-backend aiter \\',
                '--context-length 262144 \\',
                '--chunked-prefill-size 8192 \\',
                '--max-prefill-tokens 8192 \\',
            ],
        )

    def test_add_cli_flags_block_accepts_string_true(self):
        block = sglang_common.add_cli_flags_block(
            {
                'lng_ctx_activate': 'true',
                'context_length': '262144',
                'chunked_prefill_size': '8192',
            },
            indent='',
        )

        self.assertIn('--context-length 262144 \\', block.splitlines())

    def test_add_cli_flags_block_omits_long_context_flags_when_disabled(self):
        block = sglang_common.add_cli_flags_block(
            {
                'add_flags': ['--attention-backend aiter'],
                'lng_ctx_activate': False,
                'context_length': '262144',
                'chunked_prefill_size': '8192',
            },
            indent='',
        )

        self.assertEqual(block, '--attention-backend aiter \\')

    def test_add_cli_flags_block_omits_chunked_prefill_for_decode(self):
        block = sglang_common.add_cli_flags_block(
            {
                'add_flags': ['--attention-backend aiter'],
                'lng_ctx_activate': True,
                'context_length': '262144',
                'chunked_prefill_size': '8192',
                'max_prefill_tokens': '8192',
            },
            indent='',
            include_chunked_prefill=False,
        )

        self.assertEqual(
            block.splitlines(),
            [
                '--attention-backend aiter \\',
                '--context-length 262144 \\',
            ],
        )

    def test_add_cli_flags_block_requires_long_context_parameters(self):
        with self.assertRaisesRegex(ValueError, 'chunked_prefill_size'):
            sglang_common.add_cli_flags_block(
                {
                    'lng_ctx_activate': True,
                    'context_length': '262144',
                }
            )

    def test_thresholds_from_expected_latency(self):
        specs = sglang_common.thresholds_from_expected({'mean_ttft_ms': 100.0})
        self.assertEqual(specs['mean_ttft_ms']['kind'], 'max_ms')

    def test_perf_enforce_thresholds_defaults_true(self):
        self.assertTrue(sglang_common.perf_enforce_thresholds({}))

    def test_perf_enforce_thresholds_reads_bench_serv_random(self):
        bp = {
            'inference_tests': {
                'bench_serv_random': {'enforce_thresholds': False},
            }
        }
        self.assertFalse(sglang_common.perf_enforce_thresholds(bp))

    def test_node_threshold_actuals_filters_metrics(self):
        inference = {'node1': {'mean_ttft_ms': '50.0', 'other': '1'}}
        thresholds = {'mean_ttft_ms': {'kind': 'max_ms', 'value': 100.0}}
        actuals = sglang_common.node_threshold_actuals(inference, 'node1', thresholds)
        self.assertEqual(actuals, {'mean_ttft_ms': 50.0})

    def test_metric_threshold_violation_missing_metric(self):
        violation = sglang_common.metric_threshold_violation(
            'mean_ttft_ms',
            {},
            {'kind': 'max_ms', 'value': 100.0},
        )
        self.assertIn('missing from actuals', violation)

    def test_metric_threshold_violation_passes_within_threshold(self):
        violation = sglang_common.metric_threshold_violation(
            'mean_ttft_ms',
            {'mean_ttft_ms': 50.0},
            {'kind': 'max_ms', 'value': 100.0},
        )
        self.assertIsNone(violation)

    def test_parse_inference_bench_results_basic(self):
        parsed = sglang_common.parse_inference_bench_results(
            {'node1': _SAMPLE_BENCH_LOG},
            bench_num_prompts=100,
        )
        node = parsed['node1']
        self.assertEqual(node['successful_requests'], '100')
        self.assertEqual(node['benchmark_duration'], '120.5')
        self.assertEqual(node['median_tpot_ms'], '12.9')
        self.assertEqual(node['success_rate'], '1.000000')

    def test_parser_emits_shared_names(self):
        from cvs.lib.inference.sglang.sglang_parsing import reported_metrics

        single = {
            'successful_requests',
            'total_requests',
            'benchmark_duration',
            'total_input_tokens',
            'total_generated_tokens',
            'request_throughput',
            'output_throughput',
            'success_rate',
            *(f'{stat}_{name}_ms' for name in ('ttft', 'tpot', 'e2el') for stat in ('mean', 'median', 'p99')),
        }
        disagg_only = {
            'output_throughput_per_gpu',
            'mean_itl_ms',
            'median_itl_ms',
            'p99_itl_ms',
            'p90_e2el_ms',
            'p95_e2el_ms',
        }
        for mode, kwargs, expected in (
            ('single', {}, single),
            (
                'disaggregated',
                {'num_gpus_for_per_gpu_throughput': 16, 'include_itl': True, 'include_extended_e2e_percentiles': True},
                single | disagg_only,
            ),
        ):
            with self.subTest(mode=mode):
                node = sglang_common.parse_inference_bench_results(
                    {'node1': _SAMPLE_BENCH_LOG}, bench_num_prompts=100, **kwargs
                )['node1']
                self.assertEqual(set(node), expected)
                self.assertEqual(reported_metrics(mode), expected | {'mfu'})
        self.assertEqual(reported_metrics('distributed'), reported_metrics('single'))

    def test_parse_inference_bench_results_reads_padded_bench_serving_output(self):
        log = "\n".join(
            [
                "============ Serving Benchmark Result ============",
                "Successful requests:                     100       ",
                "Benchmark duration (s):                  120.50    ",
                "Total input tokens:                      819200    ",
                "Total generated tokens:                  51200     ",
                "Total generated tokens (retokenized):    51100     ",
                "Request throughput (req/s):              0.83      ",
                "Output token throughput (tok/s):         426.67    ",
                "Mean E2E Latency (ms):                   250.00    ",
                "Mean TTFT (ms):                          45.50     ",
                "Mean TPOT (ms):                          12.50     ",
                "Mean ITL (ms):                           11.00     ",
                "==================================================",
            ]
        )
        node = sglang_common.parse_inference_bench_results({'n1': log}, include_itl=True)['n1']
        self.assertEqual(node['successful_requests'], '100')
        self.assertEqual(node['total_generated_tokens'], '51200')
        self.assertEqual(node['output_throughput'], '426.67')
        self.assertEqual(node['mean_e2el_ms'], '250.00')
        self.assertEqual(node['mean_itl_ms'], '11.00')

    def test_parse_inference_bench_results_disagg_extras(self):
        parsed = sglang_common.parse_inference_bench_results(
            {'node1': _SAMPLE_BENCH_LOG},
            num_gpus_for_per_gpu_throughput=16,
            include_itl=True,
            include_extended_e2e_percentiles=True,
        )
        node = parsed['node1']
        self.assertEqual(node['mean_itl_ms'], '11.0')
        self.assertEqual(node['p90_e2el_ms'], '300.0')
        self.assertEqual(node['output_throughput_per_gpu'], '26.666667')

    def test_finalize_inference_verification(self):
        host_exec = mock.Mock(return_value={'head': 'Mon Aug 12 18:00'})
        with mock.patch.object(sglang_common.time, 'sleep'):
            end = sglang_common.finalize_inference_verification(host_exec)
        host_exec.assert_called_once()
        self.assertEqual(end, {'head': 'Mon Aug 12 18:00'})

    def test_verify_inference_results_passes(self):
        host_exec = mock.Mock(return_value={'head': 'time'})
        with mock.patch.object(sglang_common.time, 'sleep'):
            end = sglang_common.verify_inference_results(
                {'node1': {'mean_ttft_ms': '50.0'}},
                {'mean_ttft_ms': 100.0},
                host_exec,
            )
        self.assertEqual(end, {'head': 'time'})

    def test_verify_inference_results_subtests(self):
        host_exec = mock.Mock(return_value={'head': 'time'})
        lifecycle = mock.Mock()
        lifecycle.perf_metric_rows = {}
        with mock.patch.object(sglang_common.time, 'sleep'):
            passed, end = sglang_common.verify_inference_results_subtests(
                {'node1': {'mean_ttft_ms': '50.0'}},
                {'mean_ttft_ms': 100.0},
                host_exec,
                _FakeSubtests(),
                'bench_serv',
                lifecycle=lifecycle,
                report_nodeid='test::node',
            )
        self.assertTrue(passed)
        self.assertEqual(end, {'head': 'time'})
        self.assertEqual(lifecycle.perf_metric_rows['test::node'][0]['status'], 'pass')

    def test_verify_inference_results_subtests_gates_violation(self):
        host_exec = mock.Mock(return_value={'head': 'time'})
        lifecycle = mock.Mock()
        lifecycle.perf_metric_rows = {}
        subtests = _FakeSubtests()
        with mock.patch.object(sglang_common.time, 'sleep'):
            passed, _end = sglang_common.verify_inference_results_subtests(
                {'node1': {'mean_ttft_ms': '500.0', 'p99_ttft_ms': '10.0'}},
                {'mean_ttft_ms': 100.0, 'p99_ttft_ms': 100.0},
                host_exec,
                subtests,
                'bench_serv',
                lifecycle=lifecycle,
                report_nodeid='nid',
            )
        self.assertFalse(passed)
        rows = {r['metric']: r['status'] for r in lifecycle.perf_metric_rows['nid']}
        self.assertEqual(rows, {'mean_ttft_ms': 'fail', 'p99_ttft_ms': 'pass'})
        self.assertEqual([str(exc) for exc in subtests.failures], ['mean_ttft_ms: actual 500.0 ms > max 100.0 ms'])

    def test_verify_inference_results_subtests_record_only_passes_on_violation(self):
        host_exec = mock.Mock(return_value={'head': 'time'})
        lifecycle = mock.Mock()
        lifecycle.perf_metric_rows = {}
        subtests = _FakeSubtests()
        with mock.patch.object(sglang_common.time, 'sleep'):
            passed, _end = sglang_common.verify_inference_results_subtests(
                {'node1': {'mean_ttft_ms': '500.0', 'p99_ttft_ms': '10.0'}},
                {'mean_ttft_ms': 100.0, 'p99_ttft_ms': 100.0},
                host_exec,
                subtests,
                'bench_serv',
                lifecycle=lifecycle,
                report_nodeid='nid',
                enforce_thresholds=False,
            )
        self.assertTrue(passed)
        rows = {r['metric']: r['status'] for r in lifecycle.perf_metric_rows['nid']}
        self.assertEqual(rows, {'mean_ttft_ms': 'pass', 'p99_ttft_ms': 'pass'})
        self.assertEqual(subtests.failures, [])

    def test_verify_inference_results_subtests_record_only_fails_without_results(self):
        host_exec = mock.Mock(return_value={'head': 'time'})
        lifecycle = mock.Mock()
        lifecycle.perf_metric_rows = {}
        subtests = _FakeSubtests()
        with mock.patch.object(sglang_common.time, 'sleep'):
            passed, _end = sglang_common.verify_inference_results_subtests(
                {},
                {'mean_ttft_ms': 100.0},
                host_exec,
                subtests,
                'bench_serv',
                lifecycle=lifecycle,
                report_nodeid='nid',
                enforce_thresholds=False,
            )
        self.assertFalse(passed)
        self.assertEqual(subtests.failures, [])

    def test_poll_for_inference_completion_success(self):
        log_text = {'bench': _SAMPLE_BENCH_LOG}

        def fetch_log_tail():
            return log_text

        with mock.patch.object(sglang_common.time, 'sleep'):
            result = sglang_common.poll_for_inference_completion(
                fetch_log_tail,
                sglang_common.parse_inference_bench_results,
                iterations=2,
                waittime_between_iters=0,
            )
        self.assertEqual(result['status'], 'success')
        self.assertIn('bench', result['results'])

    def test_poll_for_inference_completion_uses_config_iteration_cap(self):
        calls = {'n': 0}

        def fetch_log_tail():
            calls['n'] += 1
            return {'bench': 'still running'}

        with mock.patch.object(sglang_common.time, 'sleep'):
            result = sglang_common.poll_for_inference_completion(
                fetch_log_tail,
                sglang_common.parse_inference_bench_results,
                iterations=50,
                waittime_between_iters=0,
                total_timeout=None,
                inference_poll_iterations='2',
            )
        self.assertEqual(calls['n'], 2)
        self.assertEqual(result['status'], 'stuck_in_progress')

    def test_scan_sglang_error_logs_clean(self):
        commands = []

        def execute(host, command):
            commands.append((host, command))
            return {host: '__CVS_LOG_SCANNED__\n'}

        with mock.patch.object(sglang_common, 'fail_test') as fail:
            clean = sglang_common.scan_sglang_error_logs(
                [('node1', '/logs/server.log', 'server')],
                execute,
            )

        self.assertTrue(clean)
        fail.assert_not_called()
        self.assertIn('grep -niE -C 2', commands[0][1])
        self.assertIn('/logs/server.log', commands[0][1])
        self.assertIn('__CVS_LOG_SCANNED__', commands[0][1])
        self.assertNotIn('|| true', commands[0][1])

    def test_scan_sglang_error_logs_reports_error_and_missing_log(self):
        outputs = {
            'node1': '42-RuntimeError: worker failed\n__CVS_LOG_SCANNED__\n',
            'node2': '__CVS_MISSING_LOG__:/logs/benchmark.log\n',
        }

        def execute(host, _command):
            return {host: outputs[host]}

        with mock.patch.object(sglang_common, 'fail_test') as fail:
            clean = sglang_common.scan_sglang_error_logs(
                [
                    ('node1', '/logs/server.log', 'server'),
                    ('node2', '/logs/benchmark.log', 'benchmark'),
                ],
                execute,
            )

        self.assertFalse(clean)
        self.assertEqual(fail.call_count, 2)
        messages = ' '.join(call.args[0] for call in fail.call_args_list)
        self.assertIn('application exception', messages)
        self.assertIn('is missing', messages)

    def test_scan_sglang_error_logs_fails_when_log_was_not_read(self):
        unread = [
            '',
            'ABORT: Host Unreachable',
            'grep: /logs/server.log: Permission denied',
        ]
        for output in unread:
            with self.subTest(output=output or 'empty'):
                with mock.patch.object(sglang_common, 'fail_test') as fail:
                    clean = sglang_common.scan_sglang_error_logs(
                        [('node1', '/logs/server.log', 'server')],
                        lambda host, _command: {host: output},
                    )
                self.assertFalse(clean)
                fail.assert_called_once()
                self.assertIn('was not read', fail.call_args.args[0])

    def test_scan_sglang_error_logs_ignores_only_matching_line(self):
        output = '10:RuntimeError: expected shutdown noise\n11:RuntimeError: real worker failure\n__CVS_LOG_SCANNED__\n'

        with mock.patch.object(sglang_common, 'fail_test') as fail:
            clean = sglang_common.scan_sglang_error_logs(
                [('node1', '/logs/server.log', 'server')],
                lambda host, _command: {host: output},
                error_patterns={'runtime': r'RuntimeError'},
                ignore_error_patterns={'shutdown': r'expected shutdown noise'},
            )

        self.assertFalse(clean)
        fail.assert_called_once()

    def test_log_sglang_log_matches_writes_hits_without_fail_test(self):
        output = '88:Mooncake TransferEngine: QP failed\n__CVS_LOG_SCANNED__\n'

        with mock.patch.object(sglang_common, 'fail_test') as fail:
            with mock.patch.object(sglang_common.log, 'info') as info:
                sglang_common.log_sglang_log_matches(
                    [('prefill', '/logs/prefill_server.log', 'prefill node 0')],
                    lambda host, _command: {host: output},
                    sglang_common.SGLANG_KV_TRANSFER_PATTERNS,
                    heading='KV / PD transfer log matches',
                )

        fail.assert_not_called()
        logged = ' '.join(str(call) for call in info.call_args_list)
        self.assertIn('Mooncake TransferEngine', logged)
        self.assertIn('prefill node 0', logged)

    def test_single_log_scan_targets_server_only(self):
        from cvs.lib.inference.sglang.sglang_single_lib import SglangSingle

        obj = SglangSingle.__new__(SglangSingle)
        obj.execution_hosts = ['node1']
        obj.log_dir = '/logs'
        obj._container_exec = mock.Mock(return_value={'node1': '__CVS_LOG_SCANNED__\n'})

        self.assertTrue(obj.scan_for_inference_errors())
        commands = [call.args[0] for call in obj._container_exec.call_args_list]
        self.assertTrue(any('/logs/node1/server.log' in command for command in commands))
        self.assertFalse(any('benchmark_results.log' in command for command in commands))

    def test_single_openai_logs_server_error_lines(self):
        from cvs.lib.inference.sglang.sglang_single_lib import SglangSingle

        obj = SglangSingle.__new__(SglangSingle)
        obj.execution_hosts = ['node1']
        obj.log_dir = '/logs'
        obj._container_exec = mock.Mock(return_value={'node1': '42:RuntimeError: worker failed\n__CVS_LOG_SCANNED__\n'})

        with mock.patch.object(sglang_common.log, 'info'):
            obj.log_server_error_logs()

        commands = [call.args[0] for call in obj._container_exec.call_args_list]
        self.assertTrue(any('/logs/node1/server.log' in command for command in commands))
        self.assertFalse(any('benchmark_results.log' in command for command in commands))

    def test_distributed_log_scan_targets_every_rank_server(self):
        from cvs.lib.inference.sglang.sglang_distributed_lib import SglangDistributed

        obj = SglangDistributed.__new__(SglangDistributed)
        obj.server_node_list = ['node1', 'node2']
        obj.log_dir = '/logs'
        obj._container_exec = mock.Mock(side_effect=lambda _cmd, hosts, timeout: {hosts[0]: '__CVS_LOG_SCANNED__\n'})

        self.assertTrue(obj.scan_for_inference_errors())
        commands = [call.args[0] for call in obj._container_exec.call_args_list]
        self.assertTrue(any('/logs/server_node0/server.log' in command for command in commands))
        self.assertTrue(any('/logs/server_node1/server.log' in command for command in commands))
        self.assertFalse(any('benchmark_results.log' in command for command in commands))

    def test_distributed_openai_logs_every_rank_server_error_lines(self):
        from cvs.lib.inference.sglang.sglang_distributed_lib import SglangDistributed

        obj = SglangDistributed.__new__(SglangDistributed)
        obj.server_node_list = ['node1', 'node2']
        obj.log_dir = '/logs'
        obj._container_exec = mock.Mock(
            side_effect=lambda _cmd, hosts, timeout: {hosts[0]: '42:NCCL ERROR: boom\n__CVS_LOG_SCANNED__\n'}
        )

        with mock.patch.object(sglang_common.log, 'info'):
            obj.log_server_error_logs()

        commands = [call.args[0] for call in obj._container_exec.call_args_list]
        self.assertTrue(any('/logs/server_node0/server.log' in command for command in commands))
        self.assertTrue(any('/logs/server_node1/server.log' in command for command in commands))
        self.assertFalse(any('benchmark_results.log' in command for command in commands))

    def test_disagg_log_scan_targets_prefill_and_decode_servers(self):
        from cvs.lib.inference.sglang.sglang_disagg_lib import SglangDisaggPD

        obj = SglangDisaggPD.__new__(SglangDisaggPD)
        obj.prefill_node_list = ['prefill']
        obj.decode_node_list = ['decode']
        obj.log_dir = '/logs'
        obj._container_exec = mock.Mock(side_effect=lambda _cmd, hosts, timeout: {hosts[0]: '__CVS_LOG_SCANNED__\n'})

        self.assertTrue(obj.scan_for_inference_errors())
        commands = [call.args[0] for call in obj._container_exec.call_args_list]
        self.assertTrue(any('/logs/prefill_node0/prefill_server.log' in command for command in commands))
        self.assertTrue(any('/logs/decode_node0/decode_server.log' in command for command in commands))
        self.assertFalse(any('proxy_router.log' in command for command in commands))
        self.assertFalse(any('benchmark_results.log' in command for command in commands))

    def test_disagg_openai_logs_kv_transfer_from_pd_and_router(self):
        from cvs.lib.inference.sglang.sglang_disagg_lib import SglangDisaggPD

        obj = SglangDisaggPD.__new__(SglangDisaggPD)
        obj.prefill_node_list = ['prefill']
        obj.decode_node_list = ['decode']
        obj.proxy_node = ['router']
        obj.log_dir = '/logs'
        obj._container_exec = mock.Mock(
            side_effect=lambda _cmd, hosts, timeout: {hosts[0]: '10:kv_transfer timeout\n__CVS_LOG_SCANNED__\n'}
        )

        with mock.patch.object(sglang_common.log, 'info'):
            obj.log_kv_transfer_logs()

        commands = [call.args[0] for call in obj._container_exec.call_args_list]
        self.assertTrue(any('/logs/prefill_node0/prefill_server.log' in command for command in commands))
        self.assertTrue(any('/logs/decode_node0/decode_server.log' in command for command in commands))
        self.assertTrue(any('/logs/proxy_router_node/proxy_router.log' in command for command in commands))

    def test_openai_completions_5xx_or_hang_uses_completions_not_chat(self):
        chat_5xx = {
            'model_endpoint': (200, {'data': [{'id': 'm'}]}),
            'chat_completion_endpoint': (500, {'error': 'chat boom'}),
            'completion_endpoint': (200, {'choices': [{'text': 'Paris'}]}),
        }
        self.assertFalse(sglang_common.openai_completions_5xx_or_hang(chat_5xx))

        completions_5xx = {
            'model_endpoint': (200, {'data': [{'id': 'm'}]}),
            'chat_completion_endpoint': (200, {'choices': [{'message': {'content': 'OK'}}]}),
            'completion_endpoint': (503, {'error': 'No decode workers'}),
        }
        self.assertTrue(sglang_common.openai_completions_5xx_or_hang(completions_5xx))

        completions_4xx = {
            'model_endpoint': (200, {'data': [{'id': 'm'}]}),
            'chat_completion_endpoint': (200, {'choices': [{'message': {'content': 'OK'}}]}),
            'completion_endpoint': (400, {'error': 'bad request'}),
        }
        self.assertFalse(sglang_common.openai_completions_5xx_or_hang(completions_4xx))

        self.assertTrue(sglang_common.openai_completions_5xx_or_hang({}, probe_err='timeout'))

    def test_openai_completions_missing_probe_key_fails_test(self):
        missing = {'chat_completion_endpoint': (200, {})}
        with mock.patch.object(sglang_common, 'fail_test') as fail:
            hung = sglang_common.openai_completions_5xx_or_hang(missing)
        self.assertTrue(hung)
        fail.assert_called_once()
        self.assertIn('completion_endpoint', fail.call_args.args[0])


class TestWideEPEnabled(unittest.TestCase):
    def test_missing_or_empty_flag_is_false(self):
        self.assertFalse(sglang_common.wide_ep_enabled({}))
        self.assertFalse(sglang_common.wide_ep_enabled({'enable_wideEP': None}))
        self.assertFalse(sglang_common.wide_ep_enabled({'enable_wideEP': ''}))

    def test_accepts_booleans_and_true_false_strings(self):
        for value in (True, 'true', 'True', ' TRUE '):
            with self.subTest(value=value):
                self.assertTrue(sglang_common.wide_ep_enabled({'enable_wideEP': value}))
        for value in (False, 'false', 'False'):
            with self.subTest(value=value):
                self.assertFalse(sglang_common.wide_ep_enabled({'enable_wideEP': value}))

    def test_rejects_any_other_value(self):
        for value in ('yes', '1', 1, 'enabled'):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, 'enable_wideEP must be true or false'):
                sglang_common.wide_ep_enabled({'enable_wideEP': value})


class TestValidateWideEPLayout(unittest.TestCase):
    _VALID = {
        'tensor_parallelism': '16',
        'pipeline_parallelism': '1',
        'expert_parallelism': '16',
        'attn_data_parallelism': '16',
    }

    def test_accepts_matching_expert_and_attention_sizes(self):
        sglang_common.validate_wide_ep_layout(dict(self._VALID))

    def test_rejects_missing_key_before_checking_sizes(self):
        params = dict(self._VALID)
        del params['attn_data_parallelism']
        with self.assertRaisesRegex(ValueError, 'enable_wideEP requires attn_data_parallelism'):
            sglang_common.validate_wide_ep_layout(params)

    def test_rejects_blank_value_as_missing(self):
        params = dict(self._VALID, expert_parallelism='')
        with self.assertRaisesRegex(ValueError, 'requires expert_parallelism'):
            sglang_common.validate_wide_ep_layout(params)

    def test_rejects_pipeline_parallel(self):
        with self.assertRaisesRegex(ValueError, 'pipeline_parallelism 1, got 2'):
            sglang_common.validate_wide_ep_layout(dict(self._VALID, pipeline_parallelism='2'))

    def test_rejects_expert_size_that_differs_from_tensor_parallel(self):
        with self.assertRaisesRegex(ValueError, 'expert_parallelism == tensor_parallelism'):
            sglang_common.validate_wide_ep_layout(dict(self._VALID, expert_parallelism='8', attn_data_parallelism='8'))

    def test_rejects_attention_dp_that_differs_from_expert_size(self):
        with self.assertRaisesRegex(ValueError, 'attn_data_parallelism == expert_parallelism'):
            sglang_common.validate_wide_ep_layout(dict(self._VALID, attn_data_parallelism='8'))

    def test_rejects_tensor_parallel_that_does_not_split_across_nnodes(self):
        with self.assertRaisesRegex(ValueError, 'tensor_parallelism=16 nnodes=3'):
            sglang_common.validate_wide_ep_layout(dict(self._VALID), nnodes=3)

    def test_rejects_fewer_than_two_nnodes(self):
        for nnodes in (0, 1, '0', '1'):
            with self.subTest(nnodes=nnodes), self.assertRaisesRegex(ValueError, 'nnodes >= 2'):
                sglang_common.validate_wide_ep_layout(dict(self._VALID), nnodes=nnodes)

    def test_reads_nnodes_from_params_when_not_passed(self):
        with self.assertRaisesRegex(ValueError, 'split evenly across nnodes'):
            sglang_common.validate_wide_ep_layout(dict(self._VALID, nnodes='3'))
        sglang_common.validate_wide_ep_layout(dict(self._VALID, nnodes='2'))

    def test_rejects_unknown_deepep_mode(self):
        with self.assertRaisesRegex(ValueError, 'deepep_mode in normal, low_latency, auto'):
            sglang_common.validate_wide_ep_layout(dict(self._VALID, deepep_mode='fast'))
        for mode in sglang_common.WIDE_EP_DEEPEP_MODES:
            sglang_common.validate_wide_ep_layout(dict(self._VALID, deepep_mode=mode))

    def test_rejects_add_flags_that_repeat_launcher_owned_flags(self):
        for flag in (
            '--ep-size 8',
            '--tp-size=8',
            '--enable-dp-attention',
            '--dp-size 8',
            '--nnodes 4',
            '--model-path /root/models/other',
        ):
            with self.subTest(flag=flag), self.assertRaisesRegex(ValueError, 'add_flags may not set'):
                sglang_common.validate_wide_ep_layout(dict(self._VALID, add_flags=['--moe-a2a-backend mori', flag]))

    def test_accepts_add_flags_the_launcher_does_not_own(self):
        sglang_common.validate_wide_ep_layout(
            dict(self._VALID, add_flags=['--attention-backend aiter', '--moe-a2a-backend mori'])
        )


class TestWideEPPreflight(unittest.TestCase):
    _MARKER = sglang_common.WIDE_EP_PREFLIGHT_MARKER
    _OK = 'noise\n' + _MARKER + '{"gpus": 8, "mori": "0.1", "model_found": true}\n'

    def _failures(self, out_dict, **overrides):
        kwargs = {'tp': 16, 'nnodes': 2, 'model': '/root/models/m', 'check_mori': True}
        kwargs.update(overrides)
        return sglang_common.wide_ep_preflight_failures(out_dict, **kwargs)

    def test_uses_mori_reads_the_a2a_backend_flag(self):
        mori = {'add_flags': ['--attention-backend aiter', '--moe-a2a-backend mori']}
        self.assertTrue(sglang_common.wide_ep_uses_mori(mori))
        self.assertTrue(sglang_common.wide_ep_uses_mori({'add_flags': ['--moe-a2a-backend=MORI']}))
        self.assertFalse(sglang_common.wide_ep_uses_mori({'add_flags': ['--moe-a2a-backend mooncake']}))
        self.assertFalse(sglang_common.wide_ep_uses_mori({'add_flags': ['--attention-backend aiter']}))
        self.assertFalse(sglang_common.wide_ep_uses_mori({}))

    def test_last_a2a_flag_wins(self):
        params = {'add_flags': ['--moe-a2a-backend mooncake', '--moe-a2a-backend mori']}
        self.assertTrue(sglang_common.wide_ep_uses_mori(params))

    def test_cmd_carries_model_and_mori_switch_as_arguments(self):
        cmd = sglang_common.wide_ep_preflight_cmd('/root/models/DeepSeek V4', True)
        self.assertTrue(cmd.startswith('cd / && python3 -c '))
        self.assertIn("'/root/models/DeepSeek V4' 1", cmd)
        self.assertIn(self._MARKER, cmd)
        self.assertTrue(sglang_common.wide_ep_preflight_cmd('/m', False).rstrip().endswith('0 2>&1'))

    def test_parse_reads_the_marker_line(self):
        self.assertEqual(
            sglang_common.parse_wide_ep_preflight(self._OK),
            {'gpus': 8, 'mori': '0.1', 'model_found': True},
        )

    def test_parse_returns_none_without_a_readable_marker(self):
        self.assertIsNone(sglang_common.parse_wide_ep_preflight(''))
        self.assertIsNone(sglang_common.parse_wide_ep_preflight(None))
        self.assertIsNone(sglang_common.parse_wide_ep_preflight('Traceback (most recent call last):'))
        self.assertIsNone(sglang_common.parse_wide_ep_preflight(self._MARKER + '{oops'))
        self.assertIsNone(sglang_common.parse_wide_ep_preflight(self._MARKER + '[1]'))

    def test_passes_when_every_node_has_gpus_mori_and_model(self):
        self.assertEqual(self._failures({'node-a': self._OK, 'node-b': self._OK}), [])

    def test_fails_when_mori_is_not_importable(self):
        bad = self._MARKER + '{"gpus": 8, "mori_error": "ImportError: no mori"}'
        failures = self._failures({'node-a': self._OK, 'node-b': bad})
        self.assertEqual(len(failures), 1)
        self.assertIn('node-b: MoRI is not importable', failures[0])
        self.assertIn('ImportError: no mori', failures[0])

    def test_skips_mori_when_not_required(self):
        probe = self._MARKER + '{"gpus": 8, "model_found": true}'
        self.assertEqual(self._failures({'node-a': probe}, check_mori=False), [])
        self.assertEqual(len(self._failures({'node-a': probe}, check_mori=True)), 1)

    def test_fails_when_a_node_has_too_few_gpus(self):
        failures = self._failures({'node-a': self._MARKER + '{"gpus": 4, "mori": "0.1"}'})
        self.assertEqual(len(failures), 1)
        self.assertIn('node-a: sees 4 GPUs', failures[0])
        self.assertIn('needs 8 per node', failures[0])

    def test_fails_when_gpus_cannot_be_counted(self):
        broken = self._MARKER + '{"gpus_error": "ImportError: torch", "mori": "0.1"}'
        self.assertIn('could not count GPUs', self._failures({'node-a': broken})[0])

    def test_fails_when_model_directory_is_missing(self):
        probe = self._MARKER + '{"gpus": 8, "mori": "0.1", "model_found": false}'
        failures = self._failures({'node-a': probe})
        self.assertEqual(len(failures), 1)
        self.assertIn('/root/models/m has no config.json', failures[0])

    def test_hugging_face_model_id_has_no_model_directory_probe(self):
        probe = self._MARKER + '{"gpus": 8, "mori": "0.1"}'
        self.assertEqual(self._failures({'node-a': probe}, model='org/model'), [])

    def test_fails_when_probe_prints_no_result(self):
        failures = self._failures({'node-a': 'python3: command not found'})
        self.assertEqual(len(failures), 1)
        self.assertIn('node-a: preflight probe printed no result', failures[0])
        self.assertIn('command not found', failures[0])


class TestWideEPDpAttention(unittest.TestCase):
    def test_parses_each_flag_form_from_any_node(self):
        self.assertEqual(
            sglang_common.parse_wide_ep_dp_attention({'node-a': 'noise\nWIDE_EP_DP_ATTENTION=attn-dp-size\n'}),
            'attn-dp-size',
        )
        self.assertEqual(
            sglang_common.parse_wide_ep_dp_attention(
                {'node-a': '', 'node-b': 'WIDE_EP_DP_ATTENTION=enable-dp-attention'}
            ),
            'enable-dp-attention',
        )

    def test_unknown_or_missing_output_parses_to_none(self):
        self.assertIsNone(sglang_common.parse_wide_ep_dp_attention({'node-a': 'WIDE_EP_DP_ATTENTION=unknown'}))
        self.assertIsNone(sglang_common.parse_wide_ep_dp_attention({'node-a': 'Traceback: no module'}))
        self.assertIsNone(sglang_common.parse_wide_ep_dp_attention({}))
        self.assertIsNone(sglang_common.parse_wide_ep_dp_attention(None))

    def test_attn_dp_size_form_is_a_single_flag(self):
        self.assertEqual(sglang_common.wide_ep_dp_attention_lines('attn-dp-size', '16'), '    --attn-dp-size 16 \\\n')

    def test_enable_dp_attention_form_pairs_dp_size_with_the_switch(self):
        self.assertEqual(
            sglang_common.wide_ep_dp_attention_lines('enable-dp-attention', '16'),
            '    --dp-size 16 \\\n    --enable-dp-attention \\\n',
        )

    def test_probe_command_checks_the_launch_server_help_text(self):
        cmd = sglang_common.WIDE_EP_DP_ATTENTION_CMD
        self.assertTrue(cmd.startswith('bash -c '))
        self.assertIn('launch_server --help', cmd)
        self.assertIn('attn-dp-size', cmd)
        self.assertIn('enable-dp-attention', cmd)


class TestSglangGpuTopology(unittest.TestCase):
    def test_topology_requests_only_the_mem_usage_section(self):
        """A bare `amd-smi metric` also reads --xgmi-err, which resets the xGMI error counters on MI200 and older."""
        host_exec = mock.Mock(return_value={'n0': '[]'})
        sglang_common.collect_sglang_gpu_topology(host_exec, {'server': ['n0']}, timeout=30)
        host_exec.assert_called_once_with(
            'amd-smi metric --mem-usage --json', hosts=['n0'], timeout=30, print_console=False
        )


if __name__ == '__main__':
    unittest.main()
