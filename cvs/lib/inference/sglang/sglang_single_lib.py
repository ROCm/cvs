'''
Copyright 2026 Advanced Micro Devices, Inc.
All rights reserved.

Single-node SGLang inference controller (no PD disaggregation).

The first host in ``cluster.json`` gets a container and a full-model unified
``sglang.launch_server`` (local TP). Extra hosts are ignored. HTTP defaults to
port 8000. Benchmark, smoke, and lm-eval traffic hits ``127.0.0.1`` in that container.
'''

from __future__ import annotations

import re
import shlex
import time

from cvs.lib import globals
from cvs.lib.inference.sglang.sglang_common import (
    DEFAULT_LOG_LEVEL,
    DEFAULT_MEM_FRACTION_STATIC,
    NETWORK_ENV_DEFAULTS,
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
    hsa_force_fine_grain_pcie,
    as_node_list,
    log_sglang_log_matches,
    mfu_inputs,
    parse_inference_bench_results,
    poll_for_inference_completion as poll_for_inference_completion_common,
    run_lm_eval_benchmark_test as run_lm_eval_benchmark_test_common,
    scan_sglang_error_logs,
    sglang_served_model_name,
    SGLANG_ERROR_PATTERNS,
    stage_and_start_launch_script,
    dead_server_tail,
    server_exit_check_cmd,
    verify_inference_results_subtests as verify_inference_results_subtests_common,
    verify_openai_compatible_endpoints as verify_openai_compatible_endpoints_common,
    _SERVER_READY_RE,
)
from cvs.lib.utils_lib import fail_test

log = globals.log


class SglangSingle:
    """Full-model SGLang serve + benchmark on the first cluster host only."""

    def __init__(
        self,
        config,
        orch=None,
        gpu_type='mi300',
        user_name=None,
        priv_key_file=None,
    ):
        if orch is None:
            raise ValueError("SglangSingle requires orch= (ContainerOrchestrator)")

        self.orch = orch
        self.user_name = user_name
        self.priv_key_file = priv_key_file
        self.config = config
        self.model_name = config.server_params.model
        self.gpu_type = gpu_type

        self.inference_results_dict = {}
        log.info("%s", self.gpu_type)

        self.log_dir = config.paths.log_dir
        self.inference_poll_iterations, self.inference_poll_total_timeout_sec = client_poll_schedule(
            config.timeouts.client_s
        )
        self.execution_hosts = self._resolve_execution_hosts()

        self.inference_start_time = self._host_exec('date +"%a %b %e %H:%M"')
        self.inference_end_time = None

        log.info(
            'single-node client_host=%s router_serv_port=%s execution_hosts=%s',
            self.client_host,
            self.router_serv_port,
            self.execution_hosts,
        )

    def _resolve_execution_hosts(self):
        if not self.config.hosts:
            raise ValueError("SglangSingle requires a config loaded with a cluster.json node_dict")
        return self.config.hosts

    def _node_log_dir(self, host):
        return f"{self.log_dir}/{host}"

    def _server_log_path(self, host):
        return f"{self._node_log_dir(host)}/server.log"

    def _bench_log_path(self, host):
        return f"{self._node_log_dir(host)}/benchmark_results.log"

    @property
    def router_serv_port(self):
        """Unified server listen/client port."""
        return str(self.config.server_params.port)

    @property
    def client_host(self) -> str:
        """HTTP client target when smoke/bench/lm-eval run inside the same container."""
        return '127.0.0.1'

    def _container_exec(self, cmd, *, timeout=None, hosts=None):
        """Run ``cmd`` inside the container (default: every execution host)."""
        kwargs = {}
        if timeout is not None:
            kwargs["timeout"] = timeout
        if hosts is not None:
            kwargs["hosts"] = as_node_list(hosts)
        return self.orch.exec(cmd, **kwargs)

    def _container_exec_per_host(self, cmd_for_host, *, timeout=None):
        cmds = [cmd_for_host(host) for host in self.execution_hosts]
        kwargs = {}
        if timeout is not None:
            kwargs["timeout"] = timeout
        return self.orch.exec_cmd_list(cmds, **kwargs)

    def _host_exec(self, cmd, *, timeout=None):
        """Run ``cmd`` on the first cluster host OS (not inside the container)."""
        return self.orch.exec_on_host(cmd, hosts=self.execution_hosts, timeout=timeout)

    def setup_server_container_env(self) -> None:
        """Write and source ``/tmp/server_env_script.sh`` inside the container."""
        env = self.config.container.env
        token_file = self.config.paths.hf_token_file
        require_hf_token_on_nodes(self.orch, token_file, self.model_name, hosts=self.execution_hosts)
        env_body = (
            "export LD_LIBRARY_PATH=/usr/local/lib:/sgl-workspace/Mooncake/build/mooncake-common/etcd:/opt/rocm/lib:$LD_LIBRARY_PATH\n"
            f"export NCCL_DEBUG={env.get('NCCL_DEBUG', NETWORK_ENV_DEFAULTS['NCCL_DEBUG'])}\n"
            f"export HSA_FORCE_FINE_GRAIN_PCIE={hsa_force_fine_grain_pcie(env)}\n"
            f"export MODEL={self.model_name}\n"
            f"export TP={self.config.server_params.tp}\n"
            f"{hf_token_export_line(token_file, self.model_name)}"
            f"{extra_env_exports(env)}\n"
        )
        write_cmd = "bash -c " + shlex.quote(
            f"cat > /tmp/server_env_script.sh <<'EOF'\n{env_body}EOF\n"
            "chmod 755 /tmp/server_env_script.sh && /tmp/server_env_script.sh"
        )
        time.sleep(3)
        self._container_exec(write_cmd)
        time.sleep(5)

    def launch_server(self, dtype='auto', kv_cache_dtype='auto'):
        """Launch one unified SGLang server on the first cluster host (full local TP)."""
        log.info(
            'Launch unified SGLang server on 0.0.0.0:%s hosts=%s',
            self.router_serv_port,
            self.execution_hosts,
        )
        flags_block = server_flags_block(self.config, '    ')
        cli = resolve_sglang_cli(self, self.execution_hosts)
        launch_body = (
            f"python3 -m sglang.launch_server --model {self.model_name} \\\n"
            f"    --host 0.0.0.0 \\\n"
            f"    --port {self.router_serv_port} \\\n"
            f"    --dtype {dtype} \\\n"
            f"    --kv-cache-dtype {kv_cache_dtype} \\\n"
            f"    --trust-remote-code \\\n"
            f"    --tp-size {self.config.server_params.tp} \\\n"
            f"    --disable-radix-cache {cuda_graph_flags(cli)} \\\n"
            f"    --mem-fraction-static {engine_arg(self.config, 'mem_fraction_static', DEFAULT_MEM_FRACTION_STATIC)} \\\n"
            f"{flags_block}\n"
            f"    --log-level {engine_arg(self.config, 'log_level', DEFAULT_LOG_LEVEL)}\n"
        )

        for host in self.execution_hosts:
            stage_and_start_launch_script(
                self._container_exec,
                host,
                '/tmp/server_launch_script.sh',
                launch_body,
                '/tmp/server_env_script.sh',
                self._server_log_path(host),
            )
        time.sleep(5)

    def poll_for_server_ready(self, no_of_iterations=16):
        pending = set(self.execution_hosts)
        for iteration in range(1, no_of_iterations):
            log.info('Starting server readiness poll iteration %d remaining=%s', iteration, sorted(pending))

            def grep_cmd(host):
                return (
                    f"grep -a -B 20 -A 20 -E {_SERVER_READY_RE.pattern!r} "
                    f"{shlex.quote(self._server_log_path(host))} || true"
                )

            out_dict = self._container_exec_per_host(grep_cmd)
            ready = [host for host in list(pending) if _SERVER_READY_RE.search(out_dict.get(host) or '')]
            pending.difference_update(ready)
            if not pending:
                log.info('Wait 60 secs before serving traffic')
                time.sleep(60)
                return
            probe = self._container_exec_per_host(lambda host: server_exit_check_cmd(self._server_log_path(host)))
            for host in sorted(pending):
                tail = dead_server_tail(probe.get(host))
                if tail is not None:
                    fail_test(f'Single-node server on {host} exited before becoming ready; last log lines:\n{tail}')
                    return
            log.info('Wait 120 secs and continue polling; not ready: %s', sorted(pending))
            time.sleep(120)
        fail_test(
            f'Single-node servers did not reach ready state in {no_of_iterations} iterations on hosts {sorted(pending)}'
        )

    def poll_and_check_server_ready(self) -> None:
        first_wait, iterations = server_ready_schedule(self.config.timeouts.server_ready_s)
        log.info('Waiting %s secs after launching server', first_wait)
        time.sleep(first_wait)
        self.poll_for_server_ready(iterations)

    def setup_benchmark_serv_container_env(self) -> None:
        self.setup_server_container_env()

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

    def verify_openai_compatible_endpoints(self):
        summaries = []
        self.openai_completions_5xx_or_hang = False
        for host in self.execution_hosts:
            host_summaries, completions_5xx_or_hang = verify_openai_compatible_endpoints_common(
                port=int(self.router_serv_port),
                model_name=sglang_served_model_name(self.config),
                client_host=self.client_host,
                log_dir=self._node_log_dir(host),
                exec_probe=lambda cmd, timeout, h=host: self._container_exec(cmd, hosts=[h], timeout=timeout),
                probe_host_key=host,
            )
            summaries.extend(host_summaries)
            self.openai_completions_5xx_or_hang = self.openai_completions_5xx_or_hang or completions_5xx_or_hang
        self.log_server_error_logs()
        return summaries

    def benchserv_test_random(self, cell):
        """Run the client for one perf cell and compute MFU on its results."""
        self._bench_num_prompts = int(cell['num_prompts'])
        cli = resolve_sglang_cli(self, self.execution_hosts)
        input_len_flag, output_len_flag = random_length_flags(cli)

        def inner(host):
            log_dir = self._node_log_dir(host)
            log_path = self._bench_log_path(host)
            return "bash -c " + shlex.quote(
                f"mkdir -p {shlex.quote(log_dir)}\n"
                f"source /tmp/server_env_script.sh\n"
                f"export PYTHONPATH=/sgl-workspace/sglang/python:${{PYTHONPATH:-}}\n"
                f"python3 -m {benchmark_serving_module(cli)} \\\n"
                f"  --backend sglang \\\n"
                f"  --dataset-name random \\\n"
                f"  --num-prompts {cell['num_prompts']} \\\n"
                f"  --max-concurrency {cell['conc']} \\\n"
                f"  {input_len_flag} {cell['isl']} \\\n"
                f"  {output_len_flag} {cell['osl']} \\\n"
                f"  --random-range-ratio {cell['random_range_ratio']} \\\n"
                f"  --host {self.client_host} --port {self.router_serv_port} \\\n"
                f"  > {shlex.quote(log_path)} 2>&1"
            )

        self._container_exec_per_host(inner, timeout=1000)
        time.sleep(5)
        self.poll_for_inference_completion()

        num_gpus = self.config.server_params.tp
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

        def fetch_log_tail():
            return self._container_exec_per_host(lambda host: f"tail -1000 {shlex.quote(self._bench_log_path(host))}")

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
        return [(host, self._server_log_path(host), 'server') for host in self.execution_hosts]

    def scan_for_inference_errors(self):
        """Scan this run's server logs once after server-ready polling fails."""
        return scan_sglang_error_logs(
            self._server_log_targets(),
            lambda host, cmd: self._container_exec(cmd, hosts=[host], timeout=60),
        )

    def log_server_error_logs(self):
        """Copy error-signature lines from server logs into the current test."""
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
            exec_bench=lambda cmd, timeout: self._container_exec(cmd, timeout=timeout),
        )
