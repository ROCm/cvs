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

import re
import shlex
import time

from cvs.lib import globals
from cvs.lib.inference.sglang.sglang_common import (
    DEFAULT_LOG_LEVEL,
    DEFAULT_MEM_FRACTION_STATIC,
    benchmark_serving_module,
    client_poll_schedule,
    cuda_graph_flags,
    engine_arg,
    extra_env_exports,
    hf_token_export_line,
    random_length_flags,
    resolve_sglang_cli,
    server_flags_block,
    server_ready_schedule,
    require_hf_token_on_nodes,
    as_node_list,
    collect_sglang_gpu_topology,
    first_output,
    format_sglang_gpu_topology_lines,
    log_sglang_log_matches,
    mfu_inputs,
    network_env_exports,
    parse_inference_bench_results,
    poll_for_inference_completion as poll_for_inference_completion_common,
    run_lm_eval_benchmark_test as run_lm_eval_benchmark_test_common,
    scan_sglang_error_logs,
    SGLANG_ERROR_PATTERNS,
    stage_and_start_launch_script,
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
        config,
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
        self.config = config
        self.model_name = config.server_params.model
        self.gpu_type = gpu_type

        self.inference_results_dict = {}
        log.info("%s", self.gpu_type)

        self.server_node_list = self._resolve_server_nodes()
        self.nnodes = len(self.server_node_list)
        self.rank0_node = self.server_node_list[0]
        self.dist_init_addr = f"{self.rank0_node}:{config.server_params.master_port}"
        self.benchmark_serv_node = self.rank0_node

        self.log_dir = config.paths.log_dir
        self.inference_poll_iterations, self.inference_poll_total_timeout_sec = client_poll_schedule(
            config.timeouts.client_s
        )

        self.inference_start_time = self._host_exec('date +"%a %b %e %H:%M"')
        self.inference_end_time = None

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
        hosts = list(self.config.hosts or self.orch.hosts or [])
        if not hosts:
            raise ValueError("sglang_distributed requires orchestrator hosts from cluster.json")
        nnodes = self.config.server_params.nnodes or 0
        if nnodes < 2:
            raise ValueError(f"sglang_distributed requires nnodes >= 2, got {nnodes}")
        if nnodes > len(hosts):
            raise ValueError(f"sglang_distributed requests {nnodes} nodes but the cluster only has {len(hosts)}")
        return hosts[:nnodes]

    @property
    def _head_host(self) -> str:
        return self.rank0_node

    def server_log_path(self, rank: int = 0) -> str:
        return f"{self.log_dir}/server_node{rank}/server.log"

    @property
    def router_serv_port(self) -> str:
        return str(self.config.server_params.port)

    @property
    def client_host(self) -> str:
        """HTTP target for bench/smoke/lm-eval, which run on rank 0 beside its server."""
        return '127.0.0.1'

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

    def _server_env_body(self) -> str:
        server = self.config.server_params
        env = self.config.container.env
        return (
            "export LD_LIBRARY_PATH=/usr/local/lib:/sgl-workspace/Mooncake/build/mooncake-common/etcd:/opt/rocm/lib:$LD_LIBRARY_PATH\n"
            f"{network_env_exports(env)}"
            f"export MODEL={self.model_name}\n"
            f"export TP={server.tp}\n"
            f"export PP={server.pp}\n"
            f"{hf_token_export_line(self.config.paths.hf_token_file, self.model_name)}"
            f"{extra_env_exports(env)}\n"
        )

    def _write_server_env_on_hosts(self, hosts: list[str]) -> None:
        require_hf_token_on_nodes(self.orch, self.config.paths.hf_token_file, self.model_name, hosts=hosts)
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
        server = self.config.server_params
        flags_block = server_flags_block(self.config, '    ')
        cli = resolve_sglang_cli(self, [self.rank0_node])

        for i, node in enumerate(self.server_node_list):
            host_flag = '0.0.0.0' if i == 0 else node
            launch_body = (
                f"export NNODES={self.nnodes}\n"
                f"export NODE_RANK={i}\n"
                f"python3 -m sglang.launch_server --model {self.model_name} \\\n"
                f"    --host {host_flag} \\\n"
                f"    --port {self.router_serv_port} \\\n"
                f"    --dtype {dtype} \\\n"
                f"    --kv-cache-dtype {kv_cache_dtype} \\\n"
                f"    --trust-remote-code \\\n"
                f"    --tp-size {server.tp} \\\n"
                f"    --pp-size {server.pp} \\\n"
                f"{self._layout_flags_block()}"
                f"    --nnodes {self.nnodes} \\\n"
                f"    --node-rank {i} \\\n"
                f"    --dist-init-addr {self.dist_init_addr} \\\n"
                f"    --disable-radix-cache {cuda_graph_flags(cli)} \\\n"
                f"    --mem-fraction-static {engine_arg(self.config, 'mem_fraction_static', DEFAULT_MEM_FRACTION_STATIC)} \\\n"
                f"{flags_block}\n"
                f"    --log-level {engine_arg(self.config, 'log_level', DEFAULT_LOG_LEVEL)}\n"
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
        first_wait, iterations = server_ready_schedule(self.config.timeouts.server_ready_s)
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
            model_name=self.model_name,
            client_host=self.client_host,
            log_dir=self.log_dir,
            exec_probe=lambda cmd, timeout: self._bench_exec(cmd, timeout=timeout),
            probe_host_key=self.benchmark_serv_node,
            log_label='OpenAI endpoint probe inside bench container',
        )
        self.log_server_error_logs()
        return summaries

    def benchserv_test_random(self, cell):
        """Run the client for one perf cell and compute MFU on its results."""
        bench = self.config.benchmark_params
        num_prompts = cell['benchmark_overrides'].get('num_prompts', bench.num_prompts)
        range_ratio = cell['benchmark_overrides'].get('random_range_ratio', bench.random_range_ratio)
        self._bench_num_prompts = int(num_prompts)
        cli = resolve_sglang_cli(self, [self.benchmark_serv_node])
        input_len_flag, output_len_flag = random_length_flags(cli)
        inner = (
            f"mkdir -p {self.log_dir}/benchmark_node\n"
            f"source /tmp/server_env_script.sh\n"
            f"export PYTHONPATH=/sgl-workspace/sglang/python:${{PYTHONPATH:-}}\n"
            f"python3 -m {benchmark_serving_module(cli)} \\\n"
            f"  --backend sglang \\\n"
            f"  --dataset-name random \\\n"
            f"  --num-prompts {num_prompts} \\\n"
            f"  --max-concurrency {cell['conc']} \\\n"
            f"  {input_len_flag} {cell['isl']} \\\n"
            f"  {output_len_flag} {cell['osl']} \\\n"
            f"  --random-range-ratio {range_ratio} \\\n"
            f"  --host {self.client_host} --port {self.router_serv_port} \\\n"
            f"  > {self.log_dir}/benchmark_node/benchmark_results.log 2>&1"
        )
        self._bench_exec("bash -c " + shlex.quote(inner), timeout=1000)
        time.sleep(5)
        self.poll_for_inference_completion()

        # --tp-size and --pp-size are the job-wide rank counts. nnodes only places those ranks.
        num_gpus = self.config.server_params.tp * self.config.server_params.pp
        peak_tflops, num_params = mfu_inputs(self.config)
        for node, m in (self.inference_results_dict or {}).items():
            duration = float(m.get('benchmark_duration') or 0)
            in_tok = float(m.get('total_input_tokens') or 0)
            out_tok = float(m.get('total_generated_tokens') or 0)
            if duration > 0 and num_gpus > 0:
                achieved = 6.0 * num_params * (in_tok + out_tok)
                peak = peak_tflops * 1e12 * num_gpus * duration
                m['mfu'] = f'{achieved / peak:.6f}'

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
            enforce_thresholds=self.config.enforce_thresholds,
        )
        return all_passed

    def sglang_distributed_gpu_counts(self, mem_threshold_mb=5000):
        tp = self.config.server_params.tp
        pp = self.config.server_params.pp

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
            config=self.config,
            router_serv_port=self.router_serv_port,
            client_host=self.client_host,
            log_dir=self.log_dir,
            env_script='/tmp/server_env_script.sh',
            exec_bench=lambda cmd, timeout: self._bench_exec(cmd, timeout=timeout),
        )
