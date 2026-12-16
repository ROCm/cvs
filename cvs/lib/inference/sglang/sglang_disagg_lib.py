'''
Copyright 2026 Advanced Micro Devices, Inc.
All rights reserved. This notice is intended as a precaution against inadvertent publication and does not imply publication or any waiver of confidentiality.
The year included in the foregoing notice is the year of creation of the work.
All code contained here is Property of Advanced Micro Devices, Inc.

Disaggregated Prefill/Decode (PD) SGLang inference controller.

Prefill, decode, proxy-router, and benchmark workloads run inside containers
on their respective cluster nodes via ``ContainerOrchestrator`` (``orch=``).
Bare-metal SSH (``orch.exec_on_host``) is used for ``amd-smi`` and
``dmesg`` verification.
'''

from __future__ import annotations

import base64
import re
import shlex
import time

from cvs.lib import globals
from cvs.lib.inference.sglang.sglang_common import (
    DEFAULT_LOG_LEVEL,
    DEFAULT_MEM_FRACTION_STATIC,
    NETWORK_ENV_DEFAULTS,
    assign_disagg_pd_roles,
    benchmark_serving_module,
    client_poll_schedule,
    cuda_graph_flags,
    engine_arg,
    extra_env_exports,
    hf_token_export_line,
    mfu_inputs,
    network_env_exports,
    random_length_flags,
    resolve_sglang_cli,
    server_flags_block,
    server_ready_schedule,
    require_hf_token_on_nodes,
    collect_sglang_gpu_topology,
    DEFAULT_SGLANG_DECODE_COORD_PORT,
    DEFAULT_SGLANG_DECODE_SERV_PORT,
    DEFAULT_SGLANG_PREFILL_COORD_PORT,
    DEFAULT_SGLANG_PREFILL_SERV_PORT,
    first_output,
    format_sglang_gpu_topology_lines,
    normalize_hosts,
    parse_inference_bench_results,
    poll_for_inference_completion as poll_for_inference_completion_common,
    log_sglang_log_matches,
    run_lm_eval_benchmark_test as run_lm_eval_benchmark_test_common,
    scan_sglang_error_logs,
    sglang_served_model_name,
    SGLANG_KV_TRANSFER_PATTERNS,
    stage_and_start_launch_script,
    dead_server_tail,
    server_exit_check_cmd,
    verify_inference_results_subtests as verify_inference_results_subtests_common,
    verify_openai_compatible_endpoints as verify_openai_compatible_endpoints_common,
    _SERVER_READY_RE,
)
from cvs.lib.inference.sglang.sglang_config_loader import flat_expected_from_specs
from cvs.lib.utils.model_query_lib import LongContextNiahBenchmark
from cvs.lib.utils_lib import fail_test

log = globals.log

# The servers' context length when long context is on and server_params.max_model_length is unset.
DEFAULT_CONTEXT_LENGTH = 131072
err_counters_pattern = 'err|retransmit|drop|discard|naks|invalid|oflow|out_of_buffer|reset|fail'


class SglangDisaggPD:
    """Disaggregated Prefill/Decode SGLang controller via ``ContainerOrchestrator``."""

    def __init__(
        self,
        config,
        orch=None,
        gpu_type='mi300',
        user_name=None,
        priv_key_file=None,
    ):
        """
        Initialize a Disaggregated Prefill/Decode (PD) inference controller
        for SGLang.

        This class encapsulates:
          - Cluster topology (prefill, decode, proxy, benchmark nodes)
          - Container execution via ``ContainerOrchestrator`` (``orch=``)
          - Inference configuration (networking, containers, env vars)
          - Benchmark configuration (load, concurrency, prompt sizes)

        Args:
            config (SglangConfig): The validated config, loaded for disaggregated mode
            orch: Required ``ContainerOrchestrator`` instance
            gpu_type (str): GPU type (e.g., mi300, mi325)
            user_name (str): SSH username for remote nodes (optional override)
            priv_key_file (str): SSH private key file (optional override)
        """
        if orch is None:
            raise ValueError("SglangDisaggPD requires orch= (ContainerOrchestrator)")

        self.orch = orch
        self.user_name = user_name
        self.priv_key_file = priv_key_file
        self.config = config
        self.model_name = config.server_params.model
        self.gpu_type = gpu_type

        self.job_cmd = ''
        self.job_cmd_list = []
        self.inference_results_dict = {}
        log.info("%s", self.gpu_type)

        self.rdma_stats_dict_before = {}
        self.ethtool_stats_dict_before = {}
        self.rdma_stats_dict_after = {}
        self._bind_roles()

        self.nccl_ib_hca = config.container.env.get('NCCL_IB_HCA', NETWORK_ENV_DEFAULTS['NCCL_IB_HCA'])
        self.log_dir = config.paths.log_dir
        self.inference_poll_iterations, self.inference_poll_total_timeout_sec = client_poll_schedule(
            config.timeouts.client_s
        )

        self.inference_start_time = self._host_exec('date +"%a %b %e %H:%M"')
        self.inference_end_time = None

        log.info(
            'disagg client_host=%s router_serv_port=%s head=%s',
            self.client_host,
            self.router_serv_port,
            self._head_host,
        )

    @property
    def _head_host(self) -> str:
        return self.orch.head_node

    @property
    def router_serv_port(self) -> str:
        """Client-facing proxy router port (bench/smoke/lm-eval)."""
        return str(self.config.server_params.port)

    @property
    def client_host(self) -> str:
        """HTTP target for bench/smoke/lm-eval, which run on the proxy router's node."""
        return '127.0.0.1'

    def _container_exec(
        self,
        cmd: str,
        *,
        hosts=None,
        timeout: int | None = None,
    ) -> dict:
        """Run ``cmd`` inside the container on ``hosts`` (default: all orch hosts)."""
        normalized = normalize_hosts(hosts) if hosts is not None else None
        return self.orch.exec(cmd, hosts=normalized, timeout=timeout)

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
        target = [self._head_host] if hosts is None else normalize_hosts(hosts)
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

    def _bind_roles(self):
        roles = assign_disagg_pd_roles(self.config.hosts, self.config.server_params.nnodes)
        self.prefill_node_list = roles['prefill_node_list']
        self.decode_node_list = roles['decode_node_list']
        self.prefill_nnodes = len(self.prefill_node_list)
        self.decode_nnodes = len(self.decode_node_list)
        self.proxy_node = [roles['proxy_router_node']]
        self.benchmark_serv_node = [roles['benchmark_serv_node']]
        self.prefill_coordinator_addr = roles['prefill_coordinator_addr']
        self.decode_coordinator_addr = roles['decode_coordinator_addr']

    def _num_gpus(self):
        server = self.config.server_params
        return (self.prefill_nnodes + self.decode_nnodes) * server.tp * server.pp

    def _resolve_cli(self):
        """CLI features of the one image every role runs, probed once on the first prefill node."""
        return resolve_sglang_cli(self, self.prefill_node_list[:1])

    def install_container_packages(
        self,
    ):
        """
        Install required system networking utilities inside inference containers.

        Purpose:
        --------
        This method prepares the container environment for distributed inference
        by installing basic networking and diagnostic tools that are commonly
        needed for:
        - Connectivity validation between nodes
        - Debugging network paths (ping, ip route, ifconfig)
        - Verifying NIC and routing configuration
        - Troubleshooting NCCL/Gloo/RDMA-related issues

        These tools are installed inside the running container on:
        - Prefill nodes
        - Decode nodes
        - Proxy/router nodes
        """
        log.info('Run pre inference tasks')
        cmd = "bash -c " + shlex.quote("sudo apt -y update && sudo apt install -y iputils-ping iproute2 net-tools")
        for hosts in (self.prefill_node_list, self.decode_node_list, self.proxy_node):
            self._container_exec(cmd, hosts=hosts)

    def setup_prefill_container_env(
        self,
    ):
        """Write and source ``/tmp/prefill_env_script.sh`` on prefill nodes."""
        require_hf_token_on_nodes(
            self.orch,
            self.config.paths.hf_token_file,
            self.model_name,
            hosts=self.prefill_node_list,
        )
        env_body = (
            "export LD_LIBRARY_PATH=/usr/local/lib:/sgl-workspace/Mooncake/build/mooncake-common/etcd:/opt/rocm/lib:$LD_LIBRARY_PATH\n"
            f"{network_env_exports(self.config.container.env)}"
            f"export MASTER_PREFILL_ADDR={self.prefill_coordinator_addr}\n"
            f"export MASTER_PREFILL_PORT={DEFAULT_SGLANG_PREFILL_COORD_PORT}\n"
            f"export MODEL={self.model_name}\n"
            f"export TP={self.config.server_params.tp}\n"
            f"export PP={self.config.server_params.pp}\n"
            f"{hf_token_export_line(self.config.paths.hf_token_file, self.model_name)}"
            f"{extra_env_exports(self.config.container.env)}\n"
        )
        write_cmd = "bash -c " + shlex.quote(
            f"cat > /tmp/prefill_env_script.sh <<'EOF'\n{env_body}EOF\n"
            "chmod 755 /tmp/prefill_env_script.sh && /tmp/prefill_env_script.sh"
        )
        time.sleep(3)
        self._container_exec(write_cmd, hosts=self.prefill_node_list)

    def setup_decode_container_env(
        self,
    ):
        """Write and source ``/tmp/decode_env_script.sh`` on decode nodes."""
        require_hf_token_on_nodes(
            self.orch,
            self.config.paths.hf_token_file,
            self.model_name,
            hosts=self.decode_node_list,
        )
        env_body = (
            "export LD_LIBRARY_PATH=/usr/local/lib:/sgl-workspace/Mooncake/build/mooncake-common/etcd:/opt/rocm/lib:$LD_LIBRARY_PATH\n"
            f"{network_env_exports(self.config.container.env)}"
            f"export MASTER_DECODE_ADDR={self.decode_coordinator_addr}\n"
            f"export MASTER_DECODE_PORT={DEFAULT_SGLANG_DECODE_COORD_PORT}\n"
            f"export MODEL={self.model_name}\n"
            f"export TP={self.config.server_params.tp}\n"
            f"export PP={self.config.server_params.pp}\n"
            f"{hf_token_export_line(self.config.paths.hf_token_file, self.model_name)}"
            f"{extra_env_exports(self.config.container.env)}\n"
        )
        write_cmd = "bash -c " + shlex.quote(
            f"cat > /tmp/decode_env_script.sh <<'EOF'\n{env_body}EOF\n"
            "chmod 755 /tmp/decode_env_script.sh && /tmp/decode_env_script.sh"
        )
        time.sleep(3)
        self._container_exec(write_cmd, hosts=self.decode_node_list)

    def setup_proxy_router_container_env(
        self,
    ):
        """Write and source ``/tmp/router_env_script.sh`` on proxy/router nodes."""
        require_hf_token_on_nodes(
            self.orch,
            self.config.paths.hf_token_file,
            self.model_name,
            hosts=self.proxy_node,
        )
        env_body = (
            "export LD_LIBRARY_PATH=/usr/local/lib:/sgl-workspace/Mooncake/build/mooncake-common/etcd:/opt/rocm/lib:$LD_LIBRARY_PATH\n"
            f"{network_env_exports(self.config.container.env)}"
            f"{hf_token_export_line(self.config.paths.hf_token_file, self.model_name)}"
        )
        write_cmd = "bash -c " + shlex.quote(
            f"cat > /tmp/router_env_script.sh <<'EOF'\n{env_body}EOF\n"
            "chmod 755 /tmp/router_env_script.sh && /tmp/router_env_script.sh"
        )
        time.sleep(3)
        self._container_exec(write_cmd, hosts=self.proxy_node)

    def setup_benchmark_serv_container_env(
        self,
    ):
        """Write and source ``/tmp/benchmark_env_script.sh`` on benchmark nodes."""
        require_hf_token_on_nodes(
            self.orch,
            self.config.paths.hf_token_file,
            self.model_name,
            hosts=self.benchmark_serv_node,
        )
        env_body = (
            "export LD_LIBRARY_PATH=/usr/local/lib:/sgl-workspace/Mooncake/build/mooncake-common/etcd:/opt/rocm/lib:$LD_LIBRARY_PATH\n"
            f"{network_env_exports(self.config.container.env)}"
            f"{hf_token_export_line(self.config.paths.hf_token_file, self.model_name)}"
        )
        write_cmd = "bash -c " + shlex.quote(
            f"cat > /tmp/benchmark_env_script.sh <<'EOF'\n{env_body}EOF\n"
            "chmod 755 /tmp/benchmark_env_script.sh && /tmp/benchmark_env_script.sh"
        )
        time.sleep(3)
        self._container_exec(write_cmd, hosts=self.benchmark_serv_node)
        time.sleep(5)

    def run_test_rmsnorm(self, max_jobs=192):
        """
        Run RMSNorm 2D operator tests inside the SGLang container across
        relevant nodes and validate correctness.

        Purpose:
        --------
        This method executes the AITER RMSNorm 2D operator test, which validates:
        - Correctness of RMSNorm kernel implementation
        - Stability under high parallel job execution
        - GPU kernel behavior under concurrent workloads

        The test is executed on:
        - Prefill nodes
        - Decode nodes
        - Proxy/router nodes

        Args:
        max_jobs (int): Maximum number of concurrent jobs to launch within
                        the RMSNorm test to stress the kernel.
        """
        log.info('#================ * * * =========================#')
        log.info('Run rmsnorm2d')
        log.info('#================ * * * =========================#')
        cmd = "bash -c " + shlex.quote(
            f"MAX_JOBS={max_jobs} python /sgl-workspace/aiter/op_tests/test_rmsnorm2d.py > /tmp/rsmnorm_test.log 2>&1 &"
        )
        for hosts in (self.prefill_node_list, self.decode_node_list, self.proxy_node):
            self._container_exec(cmd, hosts=hosts)
        log.info('Wait 180 secs for tests to complete')
        time.sleep(180)
        for hosts in (self.prefill_node_list, self.decode_node_list, self.proxy_node):
            out_dict = self._container_exec(
                "bash -c " + shlex.quote("cat /tmp/rsmnorm_test.log"),
                hosts=hosts,
            )
            for node, out in out_dict.items():
                if re.search('fail', out or '', re.I):
                    log.warning(f'Some failures observed in test rmsnorm on node {node}')
                    fail_test(f'Some failures observed in test rmsnorm on node {node}')

    def launch_prefill_servers(self, dtype='auto', kv_cache_dtype='auto'):
        """
        Generate and stage Prefill server launch scripts on all Prefill nodes
        for SGLang disaggregated inference.

        Purpose:
        --------
        This method prepares the launch script for SGLang Prefill servers.
        In disaggregated PD (Prefill / Decode) mode:
        - Prefill servers are responsible for processing input prompts
        - They generate KV cache entries
        - KV cache is later consumed by Decode servers

        This method:
        - Creates one launch script per Prefill node
        - Sets distributed environment variables (NNODES, NODE_RANK)
        - Configures SGLang for Prefill-only execution
        - Does NOT start the servers yet; it stages the script for later execution

        Args:
        dtype (str): Model compute datatype (e.g., fp16, bf16, auto)
        kv_cache_dtype (str): KV cache datatype (e.g., fp16, bf16, auto)
        """
        log.info('#================ * * * =========================#')
        log.info('Create Prefill launch script on Prefill nodes')
        log.info('#================ * * * =========================#')

        prefill_node_list = self.prefill_node_list
        log.info('%%%% self.prefill_nnodes {}'.format(self.prefill_nnodes))
        dist_init_addr = f"{self.prefill_coordinator_addr}:{DEFAULT_SGLANG_PREFILL_COORD_PORT}"
        flags_block = server_flags_block(self.config, '    ', default_context_length=DEFAULT_CONTEXT_LENGTH)
        cli = self._resolve_cli()

        for i in range(0, int(self.prefill_nnodes)):
            node = prefill_node_list[i]
            launch_body = (
                f"export NNODES={self.prefill_nnodes}\n"
                f"export NODE_RANK={i}\n"
                f"python3 -m sglang.launch_server --model {self.model_name} \\\n"
                f"    --disaggregation-mode prefill \\\n"
                f"    --disaggregation-ib-device {self.nccl_ib_hca} \\\n"
                f"    --host {node} \\\n"
                f"    --port {DEFAULT_SGLANG_PREFILL_SERV_PORT} \\\n"
                f"    --dtype {dtype} \\\n"
                f"    --kv-cache-dtype {kv_cache_dtype} \\\n"
                f"    --trust-remote-code \\\n"
                f"    --tp-size {self.config.server_params.tp} \\\n"
                f"    --pp-size {self.config.server_params.pp} \\\n"
                f"    --nnodes {self.prefill_nnodes} \\\n"
                f"    --node-rank {i} \\\n"
                f"    --dist-init-addr {dist_init_addr} \\\n"
                f"    --disable-radix-cache {cuda_graph_flags(cli)} \\\n"
                f"    --mem-fraction-static {engine_arg(self.config, 'mem_fraction_static', DEFAULT_MEM_FRACTION_STATIC)} \\\n"
                f"{flags_block}\n"
                f"    --log-level {engine_arg(self.config, 'log_level', DEFAULT_LOG_LEVEL)}\n"
            )
            stage_and_start_launch_script(
                self._container_exec,
                node,
                '/tmp/prefill_launch_script.sh',
                launch_body,
                '/tmp/prefill_env_script.sh',
                f"{self.log_dir}/prefill_node{i}/prefill_server.log",
            )
        time.sleep(5)

    def launch_decode_servers(self, dtype='auto', kv_cache_dtype='auto'):
        """
        Generate and deploy Decode server launch scripts on all Decode nodes
        for SGLang disaggregated inference.

        Purpose:
        --------
        In disaggregated PD (Prefill / Decode) inference:
        - Decode servers are responsible for token generation
        - They consume KV cache generated by Prefill servers
        - They perform the latency- and throughput-critical decode loop

        This method:
        - Creates one Decode launch script per Decode node
        - Sets distributed environment variables (NNODES, NODE_RANK)
        - Configures SGLang for Decode-only execution
        - Deploys the scripts to Decode nodes for later execution

        Args:
        dtype (str): Model compute datatype (e.g., fp16, bf16, auto)
        kv_cache_dtype (str): KV cache datatype (e.g., fp16, bf16, auto)
        """
        log.info('#================ * * * =========================#')
        log.info('Create Decode launch script on Decode nodes')
        log.info('#================ * * * =========================#')

        decode_node_list = self.decode_node_list
        log.info('%%%% self.decode_nnodes {}'.format(self.decode_nnodes))
        dist_init_addr = f"{self.decode_coordinator_addr}:{DEFAULT_SGLANG_DECODE_COORD_PORT}"
        flags_block = server_flags_block(
            self.config, '    ', include_chunked_prefill=False, default_context_length=DEFAULT_CONTEXT_LENGTH
        )
        cli = self._resolve_cli()

        for i in range(0, int(self.decode_nnodes)):
            node = decode_node_list[i]
            launch_body = (
                f"export NNODES={self.decode_nnodes}\n"
                f"export NODE_RANK={i}\n"
                f"python3 -m sglang.launch_server --model {self.model_name} \\\n"
                f"    --disaggregation-mode decode \\\n"
                f"    --disaggregation-ib-device {self.nccl_ib_hca} \\\n"
                f"    --host {node} \\\n"
                f"    --port {DEFAULT_SGLANG_DECODE_SERV_PORT} \\\n"
                f"    --trust-remote-code \\\n"
                f"    --dtype {dtype} \\\n"
                f"    --kv-cache-dtype {kv_cache_dtype} \\\n"
                f"    --tp-size {self.config.server_params.tp} \\\n"
                f"    --pp-size {self.config.server_params.pp} \\\n"
                f"    --nnodes {self.decode_nnodes} \\\n"
                f"    --node-rank {i} \\\n"
                f"    --dist-init-addr {dist_init_addr} \\\n"
                f"    --disable-radix-cache {cuda_graph_flags(cli)} \\\n"
                f"    --mem-fraction-static {engine_arg(self.config, 'mem_fraction_static', DEFAULT_MEM_FRACTION_STATIC)} \\\n"
                f"{flags_block}\n"
                f"    --log-level {engine_arg(self.config, 'log_level', DEFAULT_LOG_LEVEL)}\n"
            )
            stage_and_start_launch_script(
                self._container_exec,
                node,
                '/tmp/decode_launch_script.sh',
                launch_body,
                '/tmp/decode_env_script.sh',
                f"{self.log_dir}/decode_node{i}/decode_server.log",
            )

    def poll_and_check_server_ready(
        self,
    ):
        """
        Wait for Prefill and Decode servers to initialize and verify that they
        are fully ready to accept inference requests.

        Purpose:
        --------
        After launching Prefill and Decode server scripts, the servers require
        time to:
        - Initialize Python runtime
        - Load model weights
        - Allocate GPU memory
        - Initialize RDMA / NCCL / Gloo communication
        - Bind to network ports

        This method enforces a startup delay and then actively polls each server
        to confirm readiness before inference traffic is sent.
        """
        first_wait, iterations = server_ready_schedule(self.config.timeouts.server_ready_s)
        log.info('Waiting %s secs after launching decode script', first_wait)
        time.sleep(first_wait)
        self._role_exited = False
        ready_on = self.poll_for_server_ready(0, 'prefill', iterations)
        if self._role_exited:
            return
        if self.config.timeouts.server_ready_s is not None:
            # Both roles start together, so decode gets only the polls prefill left.
            iterations = max(1, iterations - 1 - (ready_on or iterations - 1)) + 1
        self.poll_for_server_ready(0, 'decode', iterations)

    def launch_proxy_router(
        self,
    ):
        """
        Generate and launch the SGLang Proxy Router for disaggregated
        Prefill/Decode (PD) inference.

        Purpose:
        --------
        The Proxy Router is the control-plane and data-plane entry point for
        inference traffic in a disaggregated PD deployment.

        Responsibilities:
        - Accept incoming inference requests
        - Route prefill requests to Prefill servers
        - Route decode requests to Decode servers
        - Coordinate Prefill -> Decode handoff

        This method:
        - Builds routing configuration dynamically based on cluster topology
        - Creates a launch script on the Proxy Router node
        - Launches the router as a background service
        """
        prefill_url = f"http://{self.prefill_coordinator_addr}:{DEFAULT_SGLANG_PREFILL_SERV_PORT}"
        decode_url = f"http://{self.decode_coordinator_addr}:{DEFAULT_SGLANG_DECODE_SERV_PORT}"
        log.info('#================ * * * =========================#')
        log.info('Create Proxy Router launch script on Proxy Router nodes')
        log.info('#================ * * * =========================#')

        cli = self._resolve_cli()
        if cli["sgl_router"]:
            # This ``sgl-router`` rejects ``--pd-disaggregation``, so prefill and
            # decode are passed as ``--worker-urls`` in that order.
            launch_body = (
                "sgl-router \\\n"
                f"    --model-id {self.model_name} \\\n"
                f"    --no-tokenizer \\\n"
                f"    --worker-urls {prefill_url} {decode_url} \\\n"
                f"    --host 0.0.0.0 \\\n"
                f"    --port {self.router_serv_port}\n"
            )
        else:
            launch_body = (
                "python3 -m sglang_router.launch_router \\\n"
                f"    --pd-disaggregation \\\n"
                f"    --prefill {prefill_url} \\\n"
                f"    --decode {decode_url} \\\n"
                f"    --host 0.0.0.0 \\\n"
                f"    --port {self.router_serv_port} \\\n"
                f"    --log-dir {self.log_dir}\n"
            )
        stage_and_start_launch_script(
            self._container_exec,
            self.proxy_node,
            '/tmp/proxy_router_launch_script.sh',
            launch_body,
            '/tmp/router_env_script.sh',
            f"{self.log_dir}/proxy_router_node/proxy_router.log",
        )
        log.info('Waiting 120 secs after launching proxy router script')
        time.sleep(120)

    def benchserv_test_random(self, cell):
        """
        Run the SGLang serving benchmark for one perf cell on a synthetic
        random dataset and add the derived metrics to its results.

        Purpose:
        --------
        This benchmark exercises the inference serving stack using randomly
        generated input/output sequences to:
        - Stress-test request scheduling and batching
        - Evaluate sustained throughput under synthetic load
        - Validate end-to-end serving stability independent of real datasets

        The benchmark targets the Proxy Router endpoint, ensuring that
        Prefill, Decode, and routing logic work together correctly.

        Args:
        cell (dict): One perf cell from ``perf_cells_for_variant``.
        """
        log.info('#================ * * * =========================#')
        log.info('Benchmark Random Dataset')
        log.info('#================ * * * =========================#')
        self._bench_num_prompts = int(cell['num_prompts'])
        cli = self._resolve_cli()
        input_len_flag, output_len_flag = random_length_flags(cli)
        inner = (
            f"mkdir -p {self.log_dir}/benchmark_node\n"
            f"source /tmp/benchmark_env_script.sh\n"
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
            f"  > {self.log_dir}/benchmark_node/benchmark_results.log 2>&1"
        )
        self._container_exec(
            "bash -c " + shlex.quote(inner),
            hosts=self.benchmark_serv_node,
            timeout=1000,
        )
        time.sleep(5)
        self.poll_for_inference_completion()

        peak_tflops, num_params = mfu_inputs(self.config)
        num_gpus = self._num_gpus()
        for node, m in (self.inference_results_dict or {}).items():
            duration = float(m.get("benchmark_duration") or 0)
            in_tok = float(m.get("total_input_tokens") or 0)
            out_tok = float(m.get("total_generated_tokens") or m.get("Total generated tokens:") or 0)
            if duration > 0 and num_gpus > 0:
                achieved = 6.0 * num_params * (in_tok + out_tok)
                peak = peak_tflops * 1e12 * num_gpus * duration
                m["mfu"] = f"{achieved / peak:.6f}"

        log_path = f"{self.log_dir}/benchmark_node/benchmark_results.log"
        for node, m in (self.inference_results_dict or {}).items():
            gp = m.get("success_rate", "n/a")
            tpg = m.get("output_throughput_per_gpu", "n/a")
            tr = m.get("total_requests", "n/a")
            sr = m.get("successful_requests", "n/a")
            mfu = m.get("mfu", "n/a")
            append_inner = (
                f"echo '' >> {log_path} && "
                f"echo '============ Derived Benchmark Results ============' >> {log_path} && "
                f"echo 'Success rate (successful / total): {sr} / {tr}  =>  {gp}' >> {log_path} && "
                f"echo 'Output token throughput per GPU (tok/s/GPU): {tpg}' >> {log_path} && "
                f"echo 'MFU (estimated): {mfu}' >> {log_path} && "
                f"echo '=====================================================================' >> {log_path}"
            )
            self._container_exec(
                "bash -c " + shlex.quote(append_inner),
                hosts=self.benchmark_serv_node,
            )

    def poll_for_server_ready(self, node_no, sglang_function, no_of_iterations=16):
        """Poll Prefill or Decode server logs inside the container; the poll it was ready on, or None."""
        if re.search('prefill', sglang_function):
            return self._poll_role_log_ready(
                f"{self.log_dir}/prefill_node{node_no}/prefill_server.log",
                [self.prefill_node_list[node_no]],
                f'Prefill node {node_no}',
                no_of_iterations,
            )
        elif re.search('decode', sglang_function):
            return self._poll_role_log_ready(
                f"{self.log_dir}/decode_node{node_no}/decode_server.log",
                [self.decode_node_list[node_no]],
                f'Decode node {node_no}',
                no_of_iterations,
            )

    def _poll_role_log_ready(
        self,
        log_path: str,
        hosts: list[str],
        label: str,
        no_of_iterations: int = 16,
    ):
        self._role_exited = False
        for iteration in range(1, no_of_iterations):
            log.info('Starting %s readiness poll iteration %d', label, iteration)
            grep_cmd = f"grep -a -o -m 1 -E {_SERVER_READY_RE.pattern!r} {shlex.quote(log_path)} || true"
            text = self._container_exec_text(grep_cmd, hosts=hosts)
            if _SERVER_READY_RE.search(text):
                log.info('Wait 60 secs before serving traffic')
                time.sleep(60)
                return iteration
            tail = dead_server_tail(self._container_exec_text(server_exit_check_cmd(log_path), hosts=hosts))
            if tail is not None:
                self._role_exited = True
                fail_test(f'{label} on {hosts[0]!r} exited before becoming ready; last log lines:\n{tail}')
                return None
            log.info('Wait 120 secs and continue polling')
            time.sleep(120)
        fail_test(f'{label} on {hosts[0]!r} did not reach ready state in {no_of_iterations} iterations')
        return None

    def get_inference_results_dict(self, out_dict):
        """
        Parse inference benchmark output logs and extract key performance metrics
        into a structured dictionary.
        """
        log.info('Inside get_inference_results_dict')
        log.info("%s", out_dict)
        self.inference_results_dict = parse_inference_bench_results(
            out_dict,
            bench_num_prompts=getattr(self, "_bench_num_prompts", None),
            num_gpus_for_per_gpu_throughput=self._num_gpus(),
            include_itl=True,
            include_extended_e2e_percentiles=True,
        )
        log.info("%s", self.inference_results_dict)
        return self.inference_results_dict

    def _pd_server_log_targets(self, include_router=False):
        targets = [
            (
                host,
                f"{self.log_dir}/prefill_node{node_idx}/prefill_server.log",
                f'prefill node {node_idx}',
            )
            for node_idx, host in enumerate(self.prefill_node_list)
        ]
        targets.extend(
            (
                host,
                f"{self.log_dir}/decode_node{node_idx}/decode_server.log",
                f'decode node {node_idx}',
            )
            for node_idx, host in enumerate(self.decode_node_list)
        )
        if include_router:
            targets.extend(
                (
                    host,
                    f"{self.log_dir}/proxy_router_node/proxy_router.log",
                    'proxy router',
                )
                for host in self.proxy_node
            )
        return targets

    def scan_for_inference_errors(self):
        """Scan prefill and decode server logs once after server-ready polling fails."""
        return scan_sglang_error_logs(
            self._pd_server_log_targets(),
            lambda host, cmd: self._container_exec(cmd, hosts=[host], timeout=60),
        )

    def log_kv_transfer_logs(self):
        """Copy KV/PD transfer lines from prefill, decode, and router logs into this test."""
        log_sglang_log_matches(
            self._pd_server_log_targets(include_router=True),
            lambda host, cmd: self._container_exec(cmd, hosts=[host], timeout=60),
            SGLANG_KV_TRANSFER_PATTERNS,
            heading='KV / PD transfer log matches',
        )

    def poll_for_inference_completion(
        self, iterations=None, waittime_between_iters=60, total_timeout=None, require_all_nodes=True
    ):
        """Poll benchmark logs to detect inference completion and extract results."""
        if iterations is None:
            iterations = int(self.inference_poll_iterations)
        if total_timeout is None:
            total_timeout = int(self.inference_poll_total_timeout_sec)

        log_path = f"{self.log_dir}/benchmark_node/benchmark_results.log"

        def fetch_log_tail():
            return self._container_exec(
                f"tail -1000 {shlex.quote(log_path)}",
                hosts=self.benchmark_serv_node,
            )

        result = poll_for_inference_completion_common(
            fetch_log_tail,
            self.get_inference_results_dict,
            iterations=iterations,
            waittime_between_iters=waittime_between_iters,
            total_timeout=total_timeout,
            require_all_nodes=require_all_nodes,
            inference_poll_iterations=self.inference_poll_iterations,
            log_progress=True,
        )
        if result.get('status') == 'success':
            self.inference_results_dict = result['results']
        return result

    def verify_inference_results_subtests(
        self,
        subtests,
        test_name,
        expected_result_dict,
        *,
        lifecycle=None,
        report_nodeid=None,
    ) -> bool:
        """Verify each metric on each node as its own pytest subtest."""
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

    def sglang_disagg_gpu_counts(self, mem_threshold_mb=5000):
        tp = self.config.server_params.tp
        pp = self.config.server_params.pp

        topo = collect_sglang_gpu_topology(
            self._host_exec,
            {
                "prefill": self.prefill_node_list,
                "decode": self.decode_node_list,
            },
            mem_threshold_mb=mem_threshold_mb,
        )
        prefill = topo["groups"]["prefill"]
        decode = topo["groups"]["decode"]

        result = {
            "configured_tp": tp,
            "configured_pp": pp,
            "prefill_per_node": prefill["per_node"],
            "decode_per_node": decode["per_node"],
            "prefill_occupied_gpus": prefill["total"],
            "decode_occupied_gpus": decode["total"],
            "total_occupied_gpus": topo["total_occupied_gpus"],
        }
        log.info(
            "\n".join(
                format_sglang_gpu_topology_lines(
                    configured_tp=tp,
                    configured_pp=pp,
                    groups={"Prefill": prefill, "Decode": decode},
                )
            )
        )
        return result

    def verify_openai_compatible_endpoints(self) -> list[str]:
        """
        Smoke-test OpenAI-compatible HTTP API on the proxy router (inside the
        benchmark container).
        """
        summaries, self.openai_completions_5xx_or_hang = verify_openai_compatible_endpoints_common(
            port=int(self.router_serv_port),
            model_name=sglang_served_model_name(self.config),
            client_host=self.client_host,
            log_dir=self.log_dir,
            exec_probe=lambda cmd, timeout: self._container_exec(cmd, hosts=self.benchmark_serv_node, timeout=timeout),
            probe_host_key=self.benchmark_serv_node[0],
            log_label='OpenAI endpoint probe inside benchmark container, same pattern as GSM8K/benchserv',
        )
        self.log_kv_transfer_logs()
        return summaries

    def run_lm_eval_hellaswag_benchmark_test(self, _d_type="auto"):
        return self.run_lm_eval_benchmark_test("lm_eval_hellaswag", _d_type=_d_type)

    def run_lm_eval_gsm8k_benchmark_test(self, _d_type="auto"):
        return self.run_lm_eval_benchmark_test("lm_eval_gsm8k", _d_type=_d_type)

    def run_lm_eval_benchmark_test(self, bench_key: str, _d_type="auto"):
        return run_lm_eval_benchmark_test_common(
            bench_key,
            config=self.config,
            router_serv_port=self.router_serv_port,
            client_host=self.client_host,
            log_dir=self.log_dir,
            env_script='/tmp/benchmark_env_script.sh',
            exec_bench=lambda cmd, timeout: self._container_exec(cmd, hosts=self.benchmark_serv_node, timeout=timeout),
        )

    def run_long_context_niah_accuracy(self, acc_cell):
        """NIAH long-context accuracy for one ``acc_cells_for_variant`` cell via /v1/chat/completions."""
        entry = acc_cell["entry"]
        isl, osl = int(acc_cell["isl"]), int(acc_cell["osl"])
        settings = {
            "num_prompts": entry.num_prompts,
            "seed": entry.seed,
            "enable_thinking": entry.enable_thinking,
            "expected_results": {"auto": flat_expected_from_specs(acc_cell["specs"])},
        }
        port = int(self.router_serv_port)
        log_basename = f"long_ctx_niah_isl{isl}_osl{osl}.log"

        inner_cmd, scoring = LongContextNiahBenchmark.prepare(
            settings,
            port=port,
            host=self.client_host,
            model_id=sglang_served_model_name(self.config),
            isl=int(isl),
            osl=int(osl),
            log_dir=self.log_dir,
            log_basename=log_basename,
        )
        probe_src = LongContextNiahBenchmark.probe_script(**scoring["probe_kwargs"])
        b64 = base64.b64encode(probe_src.encode("utf-8")).decode("ascii")

        inner = (
            f"mkdir -p {self.log_dir}/benchmark_node && "
            f"echo {shlex.quote(b64)} | base64 -d > /tmp/long_ctx_niah_probe.py && "
            f"source /tmp/benchmark_env_script.sh && {inner_cmd}"
        )
        out_dict = self._container_exec(
            "bash -c " + shlex.quote(inner),
            hosts=self.benchmark_serv_node,
            timeout=int(scoring["exec_timeout_sec"]),
        )
        time.sleep(5)

        check_kwargs = LongContextNiahBenchmark.check_kwargs_from_scoring(scoring)
        summary = None
        errors: list[str] = []

        for node, text in out_dict.items():
            ok, node_summary, err = LongContextNiahBenchmark.check_results(text, **check_kwargs)
            if node_summary is not None:
                summary = node_summary
            if not ok:
                errors.append(f"long_ctx_niah on node {node!r}: {err}")

        if summary is None:
            summary = {
                "task": "long_ctx_niah",
                "metric_key": scoring["metric_key"],
                "actual": None,
                "expected": float(scoring["expected"]),
                "passed": False,
                "error": errors[-1] if errors else "no benchmark output",
            }
            errors.append("long_ctx_niah: no benchmark nodes produced output to score")

        for msg in errors:
            fail_test(msg)

        return summary
