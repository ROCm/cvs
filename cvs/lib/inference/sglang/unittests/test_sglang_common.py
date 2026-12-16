'''Unit tests for cvs/lib/inference/sglang/sglang_common.py.'''

import json
import os
import shlex
import shutil
import subprocess  # nosec B404 - Popen gives the bash probe test real child PIDs to inspect
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

from cvs.lib import globals as cvs_globals
from cvs.lib.inference.sglang import sglang_common, sglang_config_loader
from cvs.lib.inference.sglang.sglang_disagg_lib import SglangDisaggPD
from cvs.lib.inference.sglang.sglang_distributed_lib import SglangDistributed
from cvs.lib.inference.sglang.sglang_single_lib import SglangSingle
from cvs.lib.inference.sglang.unittests._fixtures import perf_cell, sglang_config
from cvs.parsers.schemas import ServingServerParams
from cvs.unittests.support import TMP, run_trusted

_SINGLE_SLEEP = 'cvs.lib.inference.sglang.sglang_single_lib.time.sleep'
_DISAGG_SLEEP = 'cvs.lib.inference.sglang.sglang_disagg_lib.time.sleep'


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
    def test_latency_metric_matches_the_ms_suffix_only(self):
        for name in ('mean_ttft_ms', 'p99_e2el_ms', 'P95_QUEUE_TIME_MS', 'latency'):
            with self.subTest(name=name):
                self.assertTrue(sglang_common._is_sglang_latency_metric(name))
        for name in ('items_per_sec', 'msg_count', 'mfu', 'success_rate', 'ms'):
            with self.subTest(name=name):
                self.assertFalse(sglang_common._is_sglang_latency_metric(name))
        self.assertEqual(
            sglang_common.normalize_sglang_threshold_spec('items_per_sec', 5.0), {'kind': 'min', 'value': 5.0}
        )

    def test_hsa_force_fine_grain_pcie_uses_config_or_defaults_to_one(self):
        self.assertEqual(sglang_common.hsa_force_fine_grain_pcie({}), '1')
        self.assertEqual(sglang_common.hsa_force_fine_grain_pcie({'HSA_FORCE_FINE_GRAIN_PCIE': '  '}), '1')
        self.assertEqual(sglang_common.hsa_force_fine_grain_pcie({'HSA_FORCE_FINE_GRAIN_PCIE': ' 0 '}), '0')

    def _env_scripts(self, env, model='/root/models/m'):
        """Every env script the single and disaggregated controllers write, in order."""
        cmds = []
        single = SglangSingle(sglang_config('single', server={'model': model}, env=env), orch=_orch_with_token_file())
        disagg = SglangDisaggPD(
            sglang_config('disaggregated', server={'model': model}, env=env), orch=_orch_with_token_file()
        )
        for obj in (single, disagg):
            obj._container_exec = lambda cmd, **kwargs: cmds.append(cmd) or {}
        with mock.patch(_SINGLE_SLEEP), mock.patch(_DISAGG_SLEEP):
            single.setup_server_container_env()
            disagg.setup_prefill_container_env()
            disagg.setup_decode_container_env()
            disagg.setup_proxy_router_container_env()
            disagg.setup_benchmark_serv_container_env()
        return cmds

    def test_env_scripts_use_main_defaults(self):
        defaults = (
            'export NCCL_DEBUG=ERROR\n'
            'export NCCL_IB_HCA=rdma0,rdma1,rdma2,rdma3,rdma4,rdma5,rdma6,rdma7\n'
            'export NCCL_IB_GID_INDEX=1\n'
            'export NCCL_SOCKET_IFNAME=eno0\n'
            'export GLOO_SOCKET_IFNAME=eno0\n'
            'export GLOO_TCP_IFNAME=eno0\n'
            'export HSA_FORCE_FINE_GRAIN_PCIE=1\n'
        )
        self.assertEqual(sglang_common.network_env_exports({}), defaults)
        body = SglangDistributed(sglang_config('distributed'), orch=_orch_with_token_file())._server_env_body()
        self.assertIn(defaults, body)
        env = {'NCCL_IB_HCA': 'rdma9', 'GLOO_SOCKET_IFNAME': 'ens1', 'GLOO_TCP_IFNAME': 'ens2'}
        body = SglangDistributed(sglang_config('distributed', env=env), orch=_orch_with_token_file())._server_env_body()
        self.assertIn('export NCCL_IB_HCA=rdma9\n', body)
        self.assertIn('export GLOO_TCP_IFNAME=ens1\n', body)
        self.assertNotIn('ens2', body)

    def test_env_scripts_export_configured_hsa_force_fine_grain_pcie(self):
        cmds = self._env_scripts({'HSA_FORCE_FINE_GRAIN_PCIE': '0'})
        self.assertEqual(len(cmds), 5)
        for cmd in cmds:
            self.assertIn('export HSA_FORCE_FINE_GRAIN_PCIE=0\n', cmd)
            self.assertNotIn('export HSA_FORCE_FINE_GRAIN_PCIE=1', cmd)

    def test_env_scripts_read_hf_token_from_file(self):
        config = sglang_config('distributed', server={'model': 'org/model'}, env={'FOO': 'bar'})
        body = SglangDistributed(config, orch=_orch_with_token_file())._server_env_body()
        self.assertIn('if [ ! -s /home/u/.hf_token ]; then ', body)
        self.assertIn("export HF_TOKEN=\"$(tr -d '[:space:]' < /home/u/.hf_token)\"\n", body)
        self.assertNotIn('else export HF_TOKEN=', body)
        self.assertIn('export FOO=bar', body)
        cmds = self._env_scripts({'FOO': 'bar'}, model='org/model')
        self.assertEqual(len(cmds), 5)
        for cmd in cmds:
            self.assertIn('if [ ! -s /home/u/.hf_token ]; then ', cmd)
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
        self.assertIn('rm -f ', cmd)
        self.assertIn('cat > /tmp/server_launch_script.sh', cmd)
        self.assertIn('python3 -m sglang.launch_server --host 0.0.0.0', cmd)
        self.assertIn('chmod 755 /tmp/server_launch_script.sh', cmd)
        self.assertIn('/logs/node a', cmd)
        self.assertIn('source /tmp/server_env_script.sh', cmd)
        self.assertIn('nohup bash /tmp/server_launch_script.sh', cmd)
        self.assertIn('2>&1 &', cmd)
        self.assertIn('echo $! >', cmd)
        self.assertIn('|| true', cmd)
        self.assertIn('/logs/node a/server.log.pid', cmd)
        self.assertLess(cmd.index('rm -f '), cmd.index('nohup bash '))

    def test_dead_server_probe_and_tail(self):
        cmd = sglang_common.server_exit_check_cmd('/logs/s.log')
        self.assertIn('/logs/s.log.pid', cmd)
        self.assertIn('kill -0', cmd)
        self.assertIsNone(sglang_common.dead_server_tail('SGLANG_SERVER=alive'))
        self.assertIsNone(sglang_common.dead_server_tail('SGLANG_SERVER=none'))
        self.assertIsNone(sglang_common.dead_server_tail(''))
        self.assertEqual(
            sglang_common.dead_server_tail('SGLANG_SERVER=dead\nTraceback\nValueError: bad flag\n'),
            'Traceback\nValueError: bad flag',
        )

    @staticmethod
    def _exec_dead(cmd, **kwargs):
        """The log never shows the ready line; the PID probe reports the server exited."""
        hosts = kwargs.get('hosts') or ['h']
        text = 'SGLANG_SERVER=dead\nValueError: bad flag' if 'SGLANG_SERVER' in cmd else ''
        return {h: text for h in hosts}

    def test_single_poll_fails_fast_when_server_exited(self):
        obj = SglangSingle.__new__(SglangSingle)
        obj.execution_hosts = ['n0']
        obj.log_dir = '/logs'
        obj.orch = mock.Mock()
        obj.orch.exec_cmd_list.side_effect = lambda cmds, **kw: {'n0': self._exec_dead(cmds[0])['h']}
        with (
            mock.patch('cvs.lib.inference.sglang.sglang_single_lib.time.sleep') as sleep,
            mock.patch('cvs.lib.inference.sglang.sglang_single_lib.fail_test') as fail,
        ):
            obj.poll_for_server_ready()
        fail.assert_called_once()
        self.assertIn('ValueError: bad flag', fail.call_args.args[0])
        self.assertIn('n0', fail.call_args.args[0])
        sleep.assert_not_called()

    def test_distributed_poll_fails_fast_when_server_exited(self):
        obj = SglangDistributed.__new__(SglangDistributed)
        obj.log_dir = '/logs'
        obj.rank0_node = 'r0'
        obj.orch = mock.Mock()
        obj.orch.exec.side_effect = self._exec_dead
        with (
            mock.patch('cvs.lib.inference.sglang.sglang_distributed_lib.time.sleep') as sleep,
            mock.patch('cvs.lib.inference.sglang.sglang_distributed_lib.fail_test') as fail,
        ):
            obj.poll_for_server_ready()
        fail.assert_called_once()
        self.assertIn('ValueError: bad flag', fail.call_args.args[0])
        sleep.assert_not_called()

    def test_disagg_role_poll_fails_fast_when_server_exited(self):
        obj = SglangDisaggPD.__new__(SglangDisaggPD)
        obj.orch = mock.Mock()
        obj.orch.exec.side_effect = self._exec_dead
        with (
            mock.patch('cvs.lib.inference.sglang.sglang_disagg_lib.time.sleep') as sleep,
            mock.patch('cvs.lib.inference.sglang.sglang_disagg_lib.fail_test') as fail,
        ):
            obj._poll_role_log_ready('/logs/prefill_node0/prefill_server.log', ['p0'], 'Prefill node 0')
        fail.assert_called_once()
        self.assertIn('Prefill node 0', fail.call_args.args[0])
        self.assertIn('ValueError: bad flag', fail.call_args.args[0])
        sleep.assert_not_called()

    def test_disagg_poll_and_check_skips_decode_when_prefill_exited(self):
        obj = SglangDisaggPD.__new__(SglangDisaggPD)
        obj.config = sglang_config('disaggregated')
        obj.log_dir = '/logs'
        obj.prefill_node_list = ['p0']
        obj.decode_node_list = ['d0']
        obj.orch = mock.Mock()
        seen_hosts = []

        def fake_exec(cmd, **kwargs):
            seen_hosts.extend(kwargs.get('hosts') or [])
            return self._exec_dead(cmd, **kwargs)

        obj.orch.exec.side_effect = fake_exec
        with (
            mock.patch('cvs.lib.inference.sglang.sglang_disagg_lib.time.sleep') as sleep,
            mock.patch('cvs.lib.inference.sglang.sglang_disagg_lib.fail_test') as fail,
        ):
            obj.poll_and_check_server_ready()
        fail.assert_called_once()
        self.assertIn('Prefill node 0', fail.call_args.args[0])
        self.assertEqual(set(seen_hosts), {'p0'})
        sleep.assert_called_once_with(120)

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
        hosts = sglang_common.resolve_distributed_execution_hosts(cluster, 2)
        self.assertEqual(hosts, ['node-a', 'node-b'])

    def test_resolve_distributed_execution_hosts_rejects_nnodes_larger_than_cluster(self):
        with self.assertRaisesRegex(ValueError, 'requests 4 nodes'):
            sglang_common.resolve_distributed_execution_hosts(
                {'node_dict': {'node-a': {}, 'node-b': {}}},
                4,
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

    def _proxy_router_launch(self, cli):
        obj = SglangDisaggPD(
            sglang_config('disaggregated', server={'model': '/root/models/DeepSeek-R1-0528'}, hosts=['proxy0', 'n1']),
            orch=_orch_with_token_file(),
        )
        obj._sglang_cli = cli

        with (
            mock.patch('cvs.lib.inference.sglang.sglang_disagg_lib.stage_and_start_launch_script') as stage,
            mock.patch(_DISAGG_SLEEP),
        ):
            obj.launch_proxy_router()

        stage.assert_called_once()
        self.assertEqual(stage.call_args.args[1], ['proxy0'])
        self.assertEqual(stage.call_args.args[2], '/tmp/proxy_router_launch_script.sh')
        self.assertEqual(stage.call_args.args[5], '/logs/proxy_router_node/proxy_router.log')
        return stage.call_args.args[3]

    def test_proxy_router_launches_sgl_router_on_newer_images(self):
        self.assertEqual(
            self._proxy_router_launch(dict(sglang_common.SGLANG_CLI_LATEST)),
            "sgl-router \\\n"
            "    --model-id /root/models/DeepSeek-R1-0528 \\\n"
            "    --no-tokenizer \\\n"
            "    --worker-urls http://proxy0:30001 http://n1:30002 \\\n"
            "    --host 0.0.0.0 \\\n"
            "    --port 8010\n",
        )

    def test_proxy_router_launches_sglang_router_module_on_older_images(self):
        self.assertEqual(
            self._proxy_router_launch({**sglang_common.SGLANG_CLI_LATEST, 'sgl_router': False}),
            "python3 -m sglang_router.launch_router \\\n"
            "    --pd-disaggregation \\\n"
            "    --prefill http://proxy0:30001 \\\n"
            "    --decode http://n1:30002 \\\n"
            "    --host 0.0.0.0 \\\n"
            "    --port 8010 \\\n"
            "    --log-dir /logs\n",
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

    def test_resolve_sglang_cli_probes_the_container_once(self):
        owner = mock.Mock(spec=['_container_exec'])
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
        obj = SglangSingle(sglang_config('single', server={'model': 'm'}), orch=_orch_with_token_file())
        obj._sglang_cli = cli
        obj._container_exec_per_host = mock.Mock()
        obj.poll_for_inference_completion = mock.Mock()

        with (
            mock.patch('cvs.lib.inference.sglang.sglang_single_lib.stage_and_start_launch_script') as stage,
            mock.patch(_SINGLE_SLEEP),
        ):
            obj.launch_server()
            obj.benchserv_test_random(perf_cell(obj.config))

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

    def _long_context(self, **server):
        server = {'engine_args': {'attention_backend': 'aiter', 'mem_fraction_static': 0.5}, **server}
        return sglang_config('disaggregated', server=server)

    def test_server_flags_block_adds_long_context_flags_after_engine_args(self):
        config = self._long_context(
            max_model_length=262144, prefill_engine_args={'chunked_prefill_size': 8192, 'max_prefill_tokens': 8192}
        )
        self.assertEqual(
            sglang_common.server_flags_block(config, '').splitlines(),
            [
                '--attention-backend aiter \\',
                '--disaggregation-transfer-backend mooncake \\',
                '--context-length 262144 \\',
                '--chunked-prefill-size 8192 \\',
                '--max-prefill-tokens 8192 \\',
            ],
        )

    def test_server_flags_block_keeps_deepep_mode_without_ep(self):
        config = sglang_config('distributed', server={'engine_args': {'deepep_mode': 'normal'}})
        self.assertEqual(sglang_common.server_flags_block(config, ''), '--deepep-mode normal \\')

    def test_server_flags_block_omits_long_context_flags_when_inactive(self):
        self.assertEqual(
            sglang_common.server_flags_block(self._long_context(), '').splitlines(),
            ['--attention-backend aiter \\', '--disaggregation-transfer-backend mooncake \\'],
        )

    def test_server_flags_block_omits_chunked_prefill_for_decode_and_defaults_context(self):
        config = self._long_context(prefill_engine_args={'chunked_prefill_size': 8192})
        self.assertEqual(
            sglang_common.server_flags_block(
                config, '', include_chunked_prefill=False, default_context_length=131072
            ).splitlines(),
            [
                '--attention-backend aiter \\',
                '--disaggregation-transfer-backend mooncake \\',
                '--context-length 131072 \\',
            ],
        )

    def test_thresholds_from_expected_latency(self):
        specs = sglang_common.thresholds_from_expected({'mean_ttft_ms': 100.0})
        self.assertEqual(specs['mean_ttft_ms']['kind'], 'max_ms')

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


class TestServerReadySchedule(unittest.TestCase):
    def test_schedule_from_server_ready_s(self):
        cases = (
            (None, (120, 16)),
            (1920, (120, 16)),
            (300, (120, 3)),
            (60, (60, 2)),
        )
        for server_ready_s, expected in cases:
            with self.subTest(server_ready_s=server_ready_s):
                self.assertEqual(sglang_common.server_ready_schedule(server_ready_s), expected)

    def test_controllers_wait_and_poll_on_the_schedule(self):
        for cls, mode in ((SglangSingle, 'single'), (SglangDistributed, 'distributed')):
            with self.subTest(controller=cls.__name__):
                controller = cls.__new__(cls)
                controller.config = sglang_config(mode, timeouts={'server_ready_s': 300})
                with (
                    mock.patch.object(cls, 'poll_for_server_ready') as poll,
                    mock.patch.object(sglang_common.time, 'sleep') as sleep,
                ):
                    controller.poll_and_check_server_ready()
                sleep.assert_called_once_with(120)
                self.assertEqual(poll.call_args_list, [mock.call(3)])

    def test_disaggregated_decode_gets_the_polls_prefill_left(self):
        cases = (
            ({}, 5, 16),
            ({'server_ready_s': 1920}, 5, 11),
            ({'server_ready_s': 1920}, 15, 2),
            ({'server_ready_s': 1920}, None, 2),
        )
        for timeouts, prefill_ready_on, decode_iterations in cases:
            with self.subTest(timeouts=timeouts, prefill_ready_on=prefill_ready_on):
                controller = SglangDisaggPD.__new__(SglangDisaggPD)
                controller.config = sglang_config('disaggregated', timeouts=timeouts)
                with (
                    mock.patch.object(
                        SglangDisaggPD, 'poll_for_server_ready', side_effect=[prefill_ready_on, 1]
                    ) as poll,
                    mock.patch.object(sglang_common.time, 'sleep') as sleep,
                ):
                    controller.poll_and_check_server_ready()
                sleep.assert_called_once_with(120)
                self.assertEqual(
                    poll.call_args_list, [mock.call(0, 'prefill', 16), mock.call(0, 'decode', decode_iterations)]
                )

    def test_role_poll_reports_the_poll_it_was_ready_on(self):
        controller = SglangDisaggPD.__new__(SglangDisaggPD)
        outputs = iter(['', '', 'The server is fired up and ready to roll!'])
        # the dead-server probe runs between ready polls and must read alive, not eat a ready line
        controller._container_exec_text = (
            lambda cmd, hosts: 'SGLANG_SERVER=alive' if 'SGLANG_SERVER' in cmd else next(outputs)
        )
        with mock.patch.object(sglang_common.time, 'sleep'):
            self.assertEqual(controller._poll_role_log_ready('/l/p.log', ['n0'], 'Prefill node 0', 16), 3)
        controller._container_exec_text = lambda cmd, hosts: ''
        with (
            mock.patch.object(sglang_common.time, 'sleep'),
            mock.patch('cvs.lib.inference.sglang.sglang_disagg_lib.fail_test') as fail,
        ):
            self.assertIsNone(controller._poll_role_log_ready('/l/p.log', ['n0'], 'Prefill node 0', 3))
        fail.assert_called_once()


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
    def _server(self, **overrides):
        fields = {'model': 'm', 'tp': 16, 'ep': True, 'dp': 16, 'nnodes': 2, **overrides}
        return ServingServerParams(**fields)

    def test_accepts_a_layout_the_launcher_can_run(self):
        sglang_common.validate_wide_ep_layout(self._server())
        for mode in sglang_common.WIDE_EP_DEEPEP_MODES:
            sglang_common.validate_wide_ep_layout(self._server(engine_args={'deepep_mode': mode}))
        sglang_common.validate_wide_ep_layout(
            self._server(engine_args={'attention_backend': 'aiter', 'moe_a2a_backend': 'mori'})
        )

    def test_rejects_pipeline_parallel(self):
        with self.assertRaisesRegex(ValueError, 'requires server_params.pp 1'):
            sglang_common.validate_wide_ep_layout(self._server(pp=2))

    def test_rejects_tensor_parallel_that_does_not_split_across_nnodes(self):
        with self.assertRaisesRegex(ValueError, 'split evenly across server_params.nnodes'):
            sglang_common.validate_wide_ep_layout(self._server(nnodes=3))

    def test_rejects_unknown_deepep_mode(self):
        with self.assertRaisesRegex(ValueError, 'deepep_mode in normal, low_latency, auto'):
            sglang_common.validate_wide_ep_layout(self._server(engine_args={'deepep_mode': 'fast'}))

    def test_rejects_a_null_deepep_mode_the_launch_would_render(self):
        with self.assertRaisesRegex(ValueError, "deepep_mode in normal, low_latency, auto, got None"):
            sglang_common.validate_wide_ep_layout(self._server(engine_args={'deepep_mode': None}))

    def test_rejects_engine_args_the_launcher_sets(self):
        for name in sglang_common.WIDE_EP_LAUNCHER_ARGS:
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, f'engine_args may not set {name}'):
                sglang_common.validate_wide_ep_layout(self._server(engine_args={'moe_a2a_backend': 'mori', name: 8}))


class TestWideEPPreflight(unittest.TestCase):
    _MARKER = sglang_common.WIDE_EP_PREFLIGHT_MARKER
    _OK = 'noise\n' + _MARKER + '{"gpus": 8, "mori": "0.1", "model_found": true}\n'

    def _failures(self, out_dict, **overrides):
        kwargs = {'tp': 16, 'nnodes': 2, 'model': '/root/models/m', 'check_mori': True}
        kwargs.update(overrides)
        return sglang_common.wide_ep_preflight_failures(out_dict, **kwargs)

    def test_uses_mori_reads_the_a2a_backend_engine_arg(self):
        self.assertTrue(sglang_common.wide_ep_uses_mori({'attention_backend': 'aiter', 'moe_a2a_backend': 'mori'}))
        self.assertTrue(sglang_common.wide_ep_uses_mori({'moe_a2a_backend': 'MORI'}))
        self.assertFalse(sglang_common.wide_ep_uses_mori({'moe_a2a_backend': 'mooncake'}))
        self.assertFalse(sglang_common.wide_ep_uses_mori({}))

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


class TestRunLmEvalBenchmarkKinds(unittest.TestCase):
    BELOW_FLOOR_IN_OLD_BAND = "|hellaswag| 1|none | 0|acc_norm |up |0.6700|+- |0.0043|"
    ABOVE_FLOOR = "|hellaswag| 1|none | 0|acc_norm |up |0.7600|+- |0.0043|"

    @staticmethod
    def _config(enforce_thresholds=True):
        cell = "ISL=1024,OSL=256,TP=8,PP=1,CONC=32"
        thresholds = {
            cell: {},
            "accuracy": {
                "lm_eval": {
                    "lm_eval_hellaswag": {"hellaswag.acc_norm__none": {"kind": "min", "value": 0.70}},
                }
            },
        }
        config = {
            "enforce_thresholds": enforce_thresholds,
            "threshold_json": "thresholds.json",
            "paths": {
                "shared_fs": "/home/u",
                "models_dir": "/root/models",
                "log_dir": "/logs",
                "hf_token_file": "/home/u/.hf_token",
            },
            "container": {"name": "sglang_container", "image": "rocm/sgl-dev:tag", "env": {}},
            "server_params": {"model": "/root/models/m", "tp": 8, "pp": 1, "port": 8010, "master_port": 41000},
            "benchmark_params": {"num_prompts": 10, "random_range_ratio": 1.0},
            "sweeps": {cell: {}},
            "runs": [cell],
        }
        cluster = {"username": "u", "node_dict": {"n0": {}}, "head_node_dict": {"mgmt_ip": "n0"}}
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "thresholds.json").write_text(json.dumps(thresholds))
            path = Path(tmp) / "config.json"
            path.write_text(json.dumps(config))
            return sglang_config_loader.load_variant(path, cluster, "single", warn=False)

    def _run(self, output, config):
        with mock.patch.object(sglang_common.time, "sleep"), mock.patch.object(sglang_common, "fail_test") as fail:
            summary = sglang_common.run_lm_eval_benchmark_test(
                "lm_eval_hellaswag",
                config=config,
                router_serv_port="8000",
                client_host="0.0.0.0",
                log_dir="/logs",
                env_script="/tmp/env.sh",
                exec_bench=lambda cmd, timeout: {"node0": output},
            )
        return summary, fail

    def test_score_above_a_min_floor_passes(self):
        summary, fail = self._run(self.ABOVE_FLOOR, self._config(enforce_thresholds=True))
        fail.assert_not_called()
        self.assertTrue(summary["passed"])
        self.assertEqual(summary["actual"], 0.76)

    def test_score_below_a_min_floor_fails_even_within_old_tolerance_and_when_perf_unenforced(self):
        for enforce in (True, False):
            with self.subTest(enforce_thresholds=enforce):
                summary, fail = self._run(self.BELOW_FLOOR_IN_OLD_BAND, self._config(enforce_thresholds=enforce))
                fail.assert_called_once()
                self.assertFalse(summary["passed"])
                self.assertIn("< min", fail.call_args.args[0])

    def test_unparsable_output_fails(self):
        _summary, fail = self._run("lm-eval crashed before printing a table", self._config(enforce_thresholds=False))
        fail.assert_called()

    def test_unknown_kind_raises_value_error(self):
        bad_config = SimpleNamespace(
            server_params=SimpleNamespace(model="/root/models/m"),
            lm_eval_settings=lambda _key: {
                "expected_results": {"hellaswag": {"hellaswag.acc_norm__none": 0.70}},
                "expected_kinds": {"hellaswag": {"hellaswag.acc_norm__none": "mni"}},
            },
        )
        with self.assertRaisesRegex(ValueError, "accuracy kind 'mni'"):
            self._run(self.BELOW_FLOOR_IN_OLD_BAND, bad_config)


@unittest.skipUnless(sys.platform.startswith('linux'), 'the server probe reads /proc')
class TestServerExitProbeInBash(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.log_dir = os.path.join(self.tmp, 'node logs')
        os.makedirs(self.log_dir)
        self.log_path = os.path.join(self.log_dir, 'server.log')
        self.pid_path = sglang_common.server_pid_path(self.log_path)

    def _run(self, cmd):
        return run_trusted(shlex.split(cmd), capture_output=True, text=True, check=False)

    def _probe(self):
        proc = self._run(sglang_common.server_exit_check_cmd(self.log_path))
        self.assertEqual(proc.returncode, 0, proc.stderr)
        return proc.stdout

    def test_missing_empty_and_non_numeric_pid_files_report_none(self):
        self.assertEqual(self._probe().strip(), 'SGLANG_SERVER=none')
        for content in ('', '\n', 'not-a-pid\n', '123 abc\n'):
            with self.subTest(content=content):
                with open(self.pid_path, 'w', encoding='utf-8') as f:
                    f.write(content)
                out = self._probe()
                self.assertEqual(out.strip(), 'SGLANG_SERVER=none')
                self.assertIsNone(sglang_common.dead_server_tail(out))

    def test_live_process_reports_alive(self):
        proc = subprocess.Popen(['sleep', '60'])  # nosec B603 B607 - fixed argv; live child PID for probe
        self.addCleanup(lambda: (proc.terminate(), proc.wait()))
        with open(self.pid_path, 'w', encoding='utf-8') as f:
            f.write(f'{proc.pid}\n')
        out = self._probe()
        self.assertEqual(out.strip(), 'SGLANG_SERVER=alive')
        self.assertIsNone(sglang_common.dead_server_tail(out))

    def test_exited_process_reports_dead_with_log_tail_whether_reaped_or_zombie(self):
        with open(self.log_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(f'line-{i}' for i in range(40)) + '\n')
        for reap in (True, False):
            with self.subTest(reap=reap):
                proc = subprocess.Popen(['true'])  # nosec B603 B607 - fixed argv; exited child for probe
                self.addCleanup(proc.wait)
                if reap:
                    proc.wait()
                else:
                    os.waitid(os.P_PID, proc.pid, os.WEXITED | os.WNOWAIT)
                with open(self.pid_path, 'w', encoding='utf-8') as f:
                    f.write(f'{proc.pid}\n')
                out = self._probe()
                tail = sglang_common.dead_server_tail(out)
                self.assertIsNotNone(tail)
                lines = tail.splitlines()
                self.assertEqual(len(lines), 30)
                self.assertEqual(lines[0], 'line-10')
                self.assertEqual(lines[-1], 'line-39')

    def test_launch_script_start_cmd_replaces_stale_pid_and_exits_zero(self):
        script_path = os.path.join(self.tmp, 'launch.sh')
        env_path = os.path.join(self.tmp, 'env.sh')
        with open(env_path, 'w', encoding='utf-8') as f:
            f.write('export LAUNCH_TEST_VAR=1\n')
        with open(self.pid_path, 'w', encoding='utf-8') as f:
            f.write('stale-pid\n')
        cmd = sglang_common.launch_script_start_cmd(script_path, 'echo booted\n', env_path, self.log_path)
        res = self._run(cmd)
        self.assertEqual(res.returncode, 0, res.stderr)
        with open(self.pid_path, encoding='utf-8') as f:
            recorded = f.read().strip()
        self.assertTrue(recorded.isdigit(), f'expected numeric PID, got {recorded!r}')


class TestSglangServedModelName(unittest.TestCase):
    def test_uses_served_model_name_from_engine_args_or_falls_back_to_model_path(self):
        cfg_alias = sglang_config(
            'single',
            server={'model': '/models/DeepSeek-R1', 'engine_args': {'served_model_name': 'deepseek-r1'}},
        )
        self.assertEqual(sglang_common.sglang_served_model_name(cfg_alias), 'deepseek-r1')

        cfg_plain = sglang_config('single', server={'model': '/models/DeepSeek-R1'})
        self.assertEqual(sglang_common.sglang_served_model_name(cfg_plain), '/models/DeepSeek-R1')

        cfg_dist = sglang_config(
            'distributed',
            server={'model': '/models/DeepSeek-R1', 'engine_args': {'served_model_name': 'deepseek-dist'}},
        )
        self.assertEqual(sglang_common.sglang_served_model_name(cfg_dist), 'deepseek-dist')

    def test_lm_eval_uses_served_name_as_model_and_checkpoint_as_tokenizer(self):
        cfg = sglang_config(
            'single',
            server={'model': '/models/DeepSeek-R1', 'engine_args': {'served_model_name': 'deepseek-r1'}},
        )
        captured = []

        def fake_exec(cmd, timeout):
            captured.append(cmd)
            return {'n0': '|gsm8k|0|flexible-extract|0.85|exact_match|↑|0.85|±|0.01|'}

        with (
            mock.patch.object(
                type(cfg),
                'lm_eval_settings',
                return_value={
                    'expected_results': {'gsm8k': {'gsm8k.exact_match__flexible-extract': 0.85}},
                    'pip_install': False,
                },
            ),
            mock.patch('cvs.lib.inference.sglang.sglang_common.time.sleep'),
        ):
            sglang_common.run_lm_eval_benchmark_test(
                'lm_eval_gsm8k',
                config=cfg,
                router_serv_port='30000',
                client_host='127.0.0.1',
                log_dir='/tmp/logs',
                env_script='/tmp/server_env_script.sh',
                exec_bench=fake_exec,
            )
        self.assertEqual(len(captured), 1)
        self.assertIn('model=deepseek-r1,', captured[0])
        self.assertIn('tokenizer=/models/DeepSeek-R1', captured[0])


if __name__ == '__main__':
    unittest.main()
