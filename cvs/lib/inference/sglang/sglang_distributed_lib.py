'''
Copyright 2026 Advanced Micro Devices, Inc.
All rights reserved.

Multi-node unified SGLang inference controller (TP/PP across server nodes, no PD disagg).

Each host among the first ``nnodes`` entries in ``cluster.json`` runs
``sglang.launch_server`` with ``--nnodes`` / ``--node-rank`` / ``--dist-init-addr``.
Rank-0 is the master and the benchmark node. Smoke/bench/lm-eval target rank-0 HTTP
(``127.0.0.1`` on that node). HTTP defaults to port 8000; dist-init defaults to 40001.
'''

from __future__ import annotations

import os
import re
import shlex
import time

from cvs.lib import globals
from cvs.lib.inference.sglang.sglang_common import (
    add_cli_flags_block,
    add_export_env_block,
    benchmark_serving_module,
    cuda_graph_flags,
    hf_token_export_line,
    random_length_flags,
    resolve_sglang_cli,
    server_ready_schedule,
    require_hf_token_on_nodes,
    hsa_force_fine_grain_pcie,
    as_node_list,
    collect_sglang_gpu_topology,
    DEFAULT_SGLANG_DIST_INIT_PORT,
    DEFAULT_SGLANG_SERVE_PORT,
    first_output,
    format_sglang_gpu_topology_lines,
    log_sglang_log_matches,
    parse_inference_bench_results,
    perf_enforce_thresholds,
    poll_for_inference_completion as poll_for_inference_completion_common,
    resolve_distributed_client_host,
    run_lm_eval_benchmark_test as run_lm_eval_benchmark_test_common,
    scan_sglang_error_logs,
    SGLANG_ERROR_PATTERNS,
    stage_and_start_launch_script,
    verify_inference_results as verify_inference_results_common,
    verify_inference_results_subtests as verify_inference_results_subtests_common,
    verify_openai_compatible_endpoints as verify_openai_compatible_endpoints_common,
    _SERVER_READY_RE,
)
from cvs.lib.utils_lib import fail_test

log = globals.log


class SglangDistributed:
    """Unified multi-node SGLang serve + benchmark via ``ContainerOrchestrator``."""

    def __init__(
        self,
        model_name,
        inference_config_dict,
        benchmark_params_dict,
        orch=None,
        gpu_type='mi325',
        user_name=None,
        priv_key_file=None,
    ):
        if orch is None:
            raise ValueError("SglangDistributed requires orch= (ContainerOrchestrator)")

        self.orch = orch
        self.user_name = user_name
        self.priv_key_file = priv_key_file
        self.model_name = model_name
        self.gpu_type = gpu_type

        self.inf_dict = inference_config_dict
        self.bp_dict = benchmark_params_dict

        self.inference_results_dict = {}
        log.info("%s", self.gpu_type)

        self.home_dir = os.path.expanduser("~")
        self._apply_inf_defaults()
        self._apply_bp_defaults()

        self.server_node_list = self._resolve_server_nodes()
        self.nnodes = int(self.inf_dict.get('nnodes') or len(self.server_node_list))
        if self.nnodes != len(self.server_node_list):
            raise ValueError(
                f"sglang_distributed nnodes={self.nnodes} must match "
                f"server node count {len(self.server_node_list)} ({self.server_node_list!r})"
            )
        self.rank0_node = self.server_node_list[0]
        self.dist_init_addr = self._resolve_dist_init_addr()
        self.benchmark_serv_node = self.rank0_node
        self.inf_dict['server_node_list'] = list(self.server_node_list)
        self.inf_dict['benchmark_serv_node'] = self.benchmark_serv_node

        self.container_name = self.inf_dict['container_name']
        self.log_dir = self.inf_dict['log_dir']
        self.inference_poll_iterations = int(self.bp_dict['inference_poll_iterations'])
        self.inference_poll_total_timeout_sec = int(self.bp_dict['inference_poll_total_timeout_sec'])

        self.inference_start_time = self._host_exec('date +"%a %b %e %H:%M"')
        self.inference_end_time = None

        log.info('distributed inference_dict = %s', self.inf_dict)
        log.info('distributed benchmark_params_dict = %s', self.bp_dict)
        log.info(
            'distributed server_node_list=%s nnodes=%s rank0=%s client_host=%s '
            'router_serv_port=%s benchmark_serv_node=%s dist_init=%s',
            self.server_node_list,
            self.nnodes,
            self.rank0_node,
            self.client_host,
            self.router_serv_port,
            self.benchmark_serv_node,
            self.dist_init_addr,
        )

    def _resolve_server_nodes(self):
        hosts = list(self.inf_dict.get('_execution_hosts') or self.orch.hosts or [])
        if not hosts:
            raise ValueError("sglang_distributed requires orchestrator hosts from cluster.json")
        nnodes = int(self.inf_dict.get('nnodes') or 0)
        if nnodes < 2:
            raise ValueError(f"sglang_distributed requires nnodes >= 2, got {nnodes}")
        if nnodes > len(hosts):
            raise ValueError(f"sglang_distributed requests {nnodes} nodes but the cluster only has {len(hosts)}")
        return hosts[:nnodes]

    def _resolve_dist_init_addr(self):
        addr = self.inf_dict.get('dist_init_addr') or self.rank0_node
        port = self.inf_dict.get('dist_init_port') or DEFAULT_SGLANG_DIST_INIT_PORT
        return f"{addr}:{port}"

    @property
    def _head_host(self) -> str:
        return self.rank0_node

    def server_log_path(self, rank: int = 0) -> str:
        return f"{self.log_dir}/server_node{rank}/server.log"

    @property
    def router_serv_port(self) -> str:
        return str(self.inf_dict.get('proxy_router_serv_port') or DEFAULT_SGLANG_SERVE_PORT)

    @property
    def client_host(self) -> str:
        return resolve_distributed_client_host(
            self.inf_dict,
            rank0_node=self.rank0_node,
            benchmark_serv_node=self.benchmark_serv_node,
        )

    def _container_exec(
        self,
        cmd: str,
        *,
        hosts=None,
        timeout: int | None = None,
    ) -> dict:
        normalized = as_node_list(hosts) if hosts is not None else self.server_node_list
        return self.orch.exec(cmd, hosts=normalized, timeout=timeout)

    def _bench_exec(self, cmd: str, *, timeout: int | None = None) -> dict:
        return self.orch.exec(cmd, hosts=[self.benchmark_serv_node], timeout=timeout)

    def _container_exec_text(
        self,
        cmd: str,
        *,
        hosts=None,
        timeout: int | None = None,
    ) -> str:
        return first_output(self._container_exec(cmd, hosts=hosts, timeout=timeout))

    def _host_exec(self, cmd, *, hosts=None, timeout=None, print_console=None):
        """Run ``cmd`` on the host OS (not inside the container), e.g. amd-smi / dmesg."""
        target = [self.benchmark_serv_node] if hosts is None else as_node_list(hosts)
        if not target:
            return {}
        extra = {} if print_console is None else {'print_console': print_console}
        return self.orch.exec_on_host(cmd, hosts=target, timeout=timeout, **extra)

    def _host_exec_text(
        self,
        cmd: str,
        *,
        hosts=None,
        timeout: int | None = None,
    ) -> str:
        return first_output(self._host_exec(cmd, hosts=hosts, timeout=timeout))

    def _apply_inf_defaults(self) -> None:
        self.inf_dict.setdefault('container_image', 'lmsysorg/sglang:dev')
        self.inf_dict.setdefault('container_name', 'sglang_container')
        self.inf_dict.setdefault('nccl_ib_hca', 'rdma0,rdma1,rdma2,rdma3,rdma4,rdma5,rdma6,rdma7')
        self.inf_dict.setdefault('nccl_socket_ifname', 'eno0')
        self.inf_dict.setdefault('gloo_socket_ifname', 'eno0')
        self.inf_dict.setdefault('nccl_ib_gid_index', '1')
        self.inf_dict.setdefault('nccl_debug', 'ERROR')
        self.inf_dict.setdefault('data_cache_dir', f'{self.home_dir}/cache')
        self.inf_dict.setdefault('log_dir', f'{self.home_dir}/LOG_DIR')
        self.inf_dict.setdefault('log_level', 'info')
        self.inf_dict.setdefault('proxy_router_serv_port', DEFAULT_SGLANG_SERVE_PORT)
        self.inf_dict.setdefault('dist_init_port', DEFAULT_SGLANG_DIST_INIT_PORT)

    def _apply_bp_defaults(self) -> None:
        self.bp_dict.setdefault('backend', 'sglang')
        self.bp_dict.setdefault('max_concurrency', '64')
        self.bp_dict.setdefault('model', 'openai/gpt-oss-120b')
        self.bp_dict.setdefault('tensor_parallelism', '8')
        self.bp_dict.setdefault('pipeline_parallelism', '1')
        self.bp_dict.setdefault('memory_fraction', '0.85')
        self.bp_dict.setdefault('inference_poll_iterations', '16')
        self.bp_dict.setdefault('inference_poll_total_timeout_sec', '3600')

    def _server_env_body(self) -> str:
        return (
            "export LD_LIBRARY_PATH=/usr/local/lib:/sgl-workspace/Mooncake/build/mooncake-common/etcd:/opt/rocm/lib:$LD_LIBRARY_PATH\n"
            f"export NCCL_DEBUG={self.inf_dict['nccl_debug']}\n"
            f"export NCCL_IB_HCA={self.inf_dict['nccl_ib_hca']}\n"
            f"export NCCL_IB_GID_INDEX={self.inf_dict['nccl_ib_gid_index']}\n"
            f"export NCCL_SOCKET_IFNAME={self.inf_dict['nccl_socket_ifname']}\n"
            f"export GLOO_SOCKET_IFNAME={self.inf_dict['gloo_socket_ifname']}\n"
            f"export GLOO_TCP_IFNAME={self.inf_dict['gloo_socket_ifname']}\n"
            f"export HSA_FORCE_FINE_GRAIN_PCIE={hsa_force_fine_grain_pcie(self.inf_dict)}\n"
            f"export MODEL={self.bp_dict['model']}\n"
            f"export TP={self.bp_dict['tensor_parallelism']}\n"
            f"export PP={self.bp_dict.get('pipeline_parallelism', '1')}\n"
            f"{hf_token_export_line(self.inf_dict.get('hf_token_file'), self.bp_dict.get('model'))}"
            f"{add_export_env_block(self.bp_dict, indent='')}\n"
        )

    def _write_server_env_on_hosts(self, hosts: list[str]) -> None:
        require_hf_token_on_nodes(
            self.orch,
            self.inf_dict.get('hf_token_file'),
            self.bp_dict.get('model'),
            hosts=hosts,
        )
        env_body = self._server_env_body()
        write_cmd = "bash -c " + shlex.quote(
            f"cat > /tmp/server_env_script.sh <<'EOF'\n{env_body}EOF\n"
            "chmod 755 /tmp/server_env_script.sh && /tmp/server_env_script.sh"
        )
        self._container_exec(write_cmd, hosts=hosts)

    def setup_server_container_env(self) -> None:
        """Write and source ``/tmp/server_env_script.sh`` on all server nodes."""
        time.sleep(3)
        self._write_server_env_on_hosts(self.server_node_list)
        time.sleep(5)

    def setup_benchmark_serv_container_env(self) -> None:
        self.setup_server_container_env()
        if self.benchmark_serv_node not in self.server_node_list:
            self._write_server_env_on_hosts([self.benchmark_serv_node])

    def _layout_flags_block(self):
        """Extra parallel-layout ``launch_server`` lines (each ending in a continuation); none for plain TP/PP."""
        return ''

    def launch_server(self, dtype='auto', kv_cache_dtype='auto') -> None:
        """Launch unified multi-node ``sglang.launch_server`` (no PD disagg)."""
        log.info(
            'Launch unified multi-node SGLang on %d nodes (rank0=%s:%s)',
            self.nnodes,
            self.rank0_node,
            self.router_serv_port,
        )
        flags_block = add_cli_flags_block(self.bp_dict, indent='    ')
        pp = self.bp_dict.get('pipeline_parallelism', '1')
        cli = resolve_sglang_cli(self, [self.rank0_node])

        for i, node in enumerate(self.server_node_list):
            host_flag = '0.0.0.0' if i == 0 else node
            launch_body = (
                f"export NNODES={self.nnodes}\n"
                f"export NODE_RANK={i}\n"
                f"python3 -m sglang.launch_server --model {self.bp_dict['model']} \\\n"
                f"    --host {host_flag} \\\n"
                f"    --port {self.router_serv_port} \\\n"
                f"    --dtype {dtype} \\\n"
                f"    --kv-cache-dtype {kv_cache_dtype} \\\n"
                f"    --trust-remote-code \\\n"
                f"    --tp-size {self.bp_dict['tensor_parallelism']} \\\n"
                f"    --pp-size {pp} \\\n"
                f"{self._layout_flags_block()}"
                f"    --nnodes {self.nnodes} \\\n"
                f"    --node-rank {i} \\\n"
                f"    --dist-init-addr {self.dist_init_addr} \\\n"
                f"    --disable-radix-cache {cuda_graph_flags(cli)} \\\n"
                f"    --mem-fraction-static {self.bp_dict['memory_fraction']} \\\n"
                f"{flags_block}\n"
                f"    --log-level {self.inf_dict['log_level']}\n"
            )
            stage_and_start_launch_script(
                self._container_exec,
                node,
                '/tmp/server_launch_script.sh',
                launch_body,
                '/tmp/server_env_script.sh',
                self.server_log_path(i),
            )
        time.sleep(5)

    def poll_for_server_ready(self, no_of_iterations=16) -> None:
        log_path = self.server_log_path(0)
        for iteration in range(1, no_of_iterations):
            log.info('Starting rank-0 server readiness poll iteration %d', iteration)
            grep_cmd = f"grep -a -B 20 -A 20 -E {_SERVER_READY_RE.pattern!r} {shlex.quote(log_path)} || true"
            text = self._container_exec_text(grep_cmd, hosts=[self.rank0_node])
            if _SERVER_READY_RE.search(text):
                log.info('Wait 60 secs before serving traffic')
                time.sleep(60)
                return
            log.info('Wait 120 secs and continue polling')
            time.sleep(120)
        fail_test(
            f'Distributed rank-0 server on {self.rank0_node} did not reach ready state in {no_of_iterations} iterations'
        )

    def poll_and_check_server_ready(self) -> None:
        first_wait, iterations = server_ready_schedule(self.inf_dict)
        log.info('Waiting %s secs after launching distributed server', first_wait)
        time.sleep(first_wait)
        self.poll_for_server_ready(iterations)

    def install_container_packages(self) -> None:
        self._container_exec(
            "bash -c " + shlex.quote("sudo apt -y update && sudo apt install -y iputils-ping iproute2 net-tools")
        )

    def run_test_rmsnorm(self, max_jobs=192) -> None:
        self._container_exec(
            "bash -c "
            + shlex.quote(
                f"MAX_JOBS={max_jobs} python /sgl-workspace/aiter/op_tests/test_rmsnorm2d.py "
                f"> /tmp/rsmnorm_test.log 2>&1 &"
            )
        )
        time.sleep(180)
        out_dict = self._container_exec("bash -c " + shlex.quote("cat /tmp/rsmnorm_test.log"))
        for node, out in out_dict.items():
            if re.search('fail', out or '', re.I):
                fail_test(f'Some failures observed in test rmsnorm on node {node}')

    def verify_openai_compatible_endpoints(self) -> list[str]:
        summaries, self.openai_completions_5xx_or_hang = verify_openai_compatible_endpoints_common(
            port=int(self.router_serv_port),
            model_name=self.bp_dict['model'],
            client_host=self.client_host,
            log_dir=self.log_dir,
            exec_probe=lambda cmd, timeout: self._bench_exec(cmd, timeout=timeout),
            probe_host_key=self.benchmark_serv_node,
            log_label='OpenAI endpoint probe inside bench container',
        )
        self.log_server_error_logs()
        return summaries

    def benchserv_test_random(self, d_type='auto', *, verify=True) -> None:
        i_dict = self.bp_dict['inference_tests']['bench_serv_random']
        self._bench_num_prompts = int(i_dict['num_prompts'])
        cli = resolve_sglang_cli(self, [self.benchmark_serv_node])
        input_len_flag, output_len_flag = random_length_flags(cli)
        inner = (
            f"mkdir -p {self.log_dir}/benchmark_node\n"
            f"source /tmp/server_env_script.sh\n"
            f"export PYTHONPATH=/sgl-workspace/sglang/python:${{PYTHONPATH:-}}\n"
            f"python3 -m {benchmark_serving_module(cli)} \\\n"
            f"  --backend {i_dict['backend']} \\\n"
            f"  --dataset-name random \\\n"
            f"  --num-prompts {i_dict['num_prompts']} \\\n"
            f"  --max-concurrency {self.bp_dict['max_concurrency']} \\\n"
            f"  {input_len_flag} {i_dict['input_length']} \\\n"
            f"  {output_len_flag} {i_dict['output_length']} \\\n"
            f"  --random-range-ratio {i_dict['random_range_ratio']} \\\n"
            f"  --host {self.client_host} --port {self.router_serv_port} \\\n"
            f"  > {self.log_dir}/benchmark_node/benchmark_results.log 2>&1"
        )
        self._bench_exec("bash -c " + shlex.quote(inner), timeout=1000)
        time.sleep(5)
        self.poll_for_inference_completion()

        tp = int(self.bp_dict.get('tensor_parallelism', 1))
        pp = int(self.bp_dict.get('pipeline_parallelism', 1))
        # --tp-size and --pp-size are the job-wide rank counts. nnodes only places those ranks.
        num_gpus = tp * pp
        peak_tflops = float(i_dict.get('peak_gpu_tflops', 1300))
        num_params = float(i_dict.get('model_num_params', 70e9))
        for node, m in (self.inference_results_dict or {}).items():
            duration = float(m.get('benchmark_duration') or 0)
            in_tok = float(m.get('total_input_tokens') or 0)
            out_tok = float(m.get('total_generated_tokens') or 0)
            if duration > 0 and num_gpus > 0:
                achieved = 6.0 * num_params * (in_tok + out_tok)
                peak = peak_tflops * 1e12 * num_gpus * duration
                m['mfu'] = f'{achieved / peak:.6f}'

        if verify:
            self.verify_inference_results('bench_serv', i_dict['expected_results'][d_type])

    def get_inference_results_dict(self, out_dict):
        self.inference_results_dict = parse_inference_bench_results(
            out_dict,
            bench_num_prompts=getattr(self, '_bench_num_prompts', None),
        )
        return self.inference_results_dict

    def poll_for_inference_completion(
        self, iterations=None, waittime_between_iters=60, total_timeout=None, require_all_nodes=True
    ):
        if iterations is None:
            iterations = int(self.inference_poll_iterations)
        if total_timeout is None:
            total_timeout = int(self.inference_poll_total_timeout_sec)

        log_path = f"{self.log_dir}/benchmark_node/benchmark_results.log"

        def fetch_log_tail():
            return self._bench_exec(f"tail -1000 {shlex.quote(log_path)}")

        result = poll_for_inference_completion_common(
            fetch_log_tail,
            self.get_inference_results_dict,
            iterations=iterations,
            waittime_between_iters=waittime_between_iters,
            total_timeout=total_timeout,
            require_all_nodes=require_all_nodes,
            inference_poll_iterations=self.inference_poll_iterations,
        )
        if result.get('status') == 'success':
            self.inference_results_dict = result['results']
        return result

    def _server_log_targets(self):
        return [
            (host, self.server_log_path(rank), f'server rank {rank}') for rank, host in enumerate(self.server_node_list)
        ]

    def scan_for_inference_errors(self):
        """Scan every rank's server log once after server-ready polling fails."""
        return scan_sglang_error_logs(
            self._server_log_targets(),
            lambda host, cmd: self._container_exec(cmd, hosts=[host], timeout=60),
        )

    def log_server_error_logs(self):
        """Copy error-signature lines from every rank's server log into the current test."""
        log_sglang_log_matches(
            self._server_log_targets(),
            lambda host, cmd: self._container_exec(cmd, hosts=[host], timeout=60),
            SGLANG_ERROR_PATTERNS,
            heading='Server log matches',
        )

    def verify_inference_results(self, test_name, expected_result_dict):
        self.inference_end_time = verify_inference_results_common(
            self.inference_results_dict,
            expected_result_dict,
            self._host_exec,
            test_name=test_name,
            enforce_thresholds=perf_enforce_thresholds(self.bp_dict),
        )

    def verify_inference_results_subtests(
        self,
        subtests,
        test_name,
        expected_result_dict,
        *,
        lifecycle=None,
        report_nodeid=None,
    ) -> bool:
        all_passed, self.inference_end_time = verify_inference_results_subtests_common(
            self.inference_results_dict,
            expected_result_dict,
            self._host_exec,
            subtests,
            test_name,
            lifecycle=lifecycle,
            report_nodeid=report_nodeid,
            enforce_thresholds=perf_enforce_thresholds(self.bp_dict),
        )
        return all_passed

    def sglang_distributed_gpu_counts(self, mem_threshold_mb=5000):
        tp = int(self.bp_dict["tensor_parallelism"])
        pp = int(self.bp_dict.get("pipeline_parallelism", 1))

        topo = collect_sglang_gpu_topology(
            self._host_exec,
            {"server": self.server_node_list},
            mem_threshold_mb=mem_threshold_mb,
        )
        server = topo["groups"]["server"]

        result = {
            "configured_tp": tp,
            "configured_pp": pp,
            "configured_nnodes": self.nnodes,
            "server_per_node": server["per_node"],
            "total_occupied_gpus": topo["total_occupied_gpus"],
        }
        log.info(
            "\n".join(
                format_sglang_gpu_topology_lines(
                    configured_tp=tp,
                    configured_pp=pp,
                    configured_nnodes=self.nnodes,
                    groups={"Server nodes": server},
                )
            )
        )
        return result

    def run_lm_eval_hellaswag_benchmark_test(self, _d_type='auto'):
        return self.run_lm_eval_benchmark_test('lm_eval_hellaswag', _d_type=_d_type)

    def run_lm_eval_gsm8k_benchmark_test(self, _d_type='auto'):
        return self.run_lm_eval_benchmark_test('lm_eval_gsm8k', _d_type=_d_type)

    def run_lm_eval_benchmark_test(self, bench_key: str, _d_type='auto'):
        return run_lm_eval_benchmark_test_common(
            bench_key,
            bp_dict=self.bp_dict,
            router_serv_port=self.router_serv_port,
            client_host=self.client_host,
            log_dir=self.log_dir,
            env_script='/tmp/server_env_script.sh',
            exec_bench=lambda cmd, timeout: self._bench_exec(cmd, timeout=timeout),
        )
