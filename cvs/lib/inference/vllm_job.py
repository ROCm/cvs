'''
Copyright 2025 Advanced Micro Devices, Inc.
All rights reserved.

vLLM benchmark job for one explicit target-host group.

Routing contract:
  - build_server_cmd: writes the environment script to every target host.
  - start_server: one targeted orch.exec(..., hosts=[host]) per host, with
    per-rank --node-rank. On single-node this yields one (0, head) iteration.
  - run_client / wait_client_complete / parse_results: HEAD-ONLY via
    orch.exec_on_head. Semantically correct for both topologies: the client
    always connects to http://head:port. Using broadcast exec here would
    launch N competing clients on multinode.
  - wait_ready / is_ready: BROADCAST so every shard is checked.
  - stop_server: BROADCAST pkill to all nodes.

Distributed vs single-node branching is localised to _server_argv only. The
target host group, rather than the variant config, determines node count:
distributed flags (--node-rank, --master-addr, --master-port, --nnodes,
--pipeline-parallel-size, --distributed-executor-backend) are added iff
int(nnodes) > 1, except that --pipeline-parallel-size is also added on one
host when pp > 1. Everything else is topology-blind.

IB device config (distributed only):
  NCCL_IB_HCA: inherited from container.env when configured there. Otherwise,
      ib_hcas discovered by test_discover_topology are written into the
      per-node env script.
  Socket interfaces: inherited from container.env. The legacy top-level
      ib_netdev fallback is written into the per-node environment script.
'''

from __future__ import annotations

import base64
import ipaddress
import json
import math
import re
import shlex
import time
from typing import Optional

from cvs.lib import globals
from cvs.lib.inference.utils.vllm_config_loader import serialize_cli_options
from cvs.parsers.schemas import container_ib_hcas, container_sets_sockets, poll_schedule
from cvs.lib.inference.utils.vllm_metrics import project_vllm_metrics
from cvs.lib.utils.model_query_lib import OpenAIProbe

log = globals.log
_PERCENTILE_METRICS = "ttft,tpot,itl,e2el"
_METRIC_PERCENTILES = "50,90,95,99"


def scrape_vllm_metrics(orch, base_url: str, port_no: str, timeout_s: "float | None" = None) -> "str | None":
    """One-shot scrape of vLLM's `/metrics` Prometheus endpoint, head-only.

    Mirrors capture_gpu_metrics()'s one-shot-exec shape (gpu.py): a single,
    synchronous, main-thread orch.exec_on_head call, never backgrounded. Two
    calls to this function (one before, one after a cell's client run) bracket
    test_vllm_inference the same way start_gpu_poller/stop_and_collect_gpu_poller
    do, but this only needs point-in-time reads, not a continuous poll -- a
    background thread/poller must never be used here (the same SSH-session
    race that the GPU poller has to guard against applies to this bracket
    too).

    Returns the raw exposition-format text, or None if the curl fails
    (endpoint down, timeout, non-2xx) or comes back empty -- never raises.
    """
    kwargs = {"timeout": timeout_s} if timeout_s is not None else {}
    try:
        out = orch.exec_on_head(f"curl -sf {base_url}:{port_no}/metrics", **kwargs)
    except Exception as exc:
        log.warning("scrape_vllm_metrics: exec_on_head failed: %s", exc)
        return None
    text = next(iter(out.values()), None) if out else None
    if not text or not str(text).strip():
        log.warning("scrape_vllm_metrics: empty/failed scrape from %s:%s/metrics", base_url, port_no)
        return None
    return text


class VllmJob:
    """Unified vLLM benchmark job for single-node and multinode distributed runs.

    For distributed configurations without ``container.env.NCCL_IB_HCA``,
    construct with the HCA names returned by test_discover_topology.

    The ``orch`` instance is expected to already have ``setup_containers()`` and
    (for multinode) ``setup_sshd()`` called against it by the test lifecycle.
    """

    # Not "Started server": uvicorn prints it before the app finishes starting.
    READINESS_RE = re.compile(r"Application startup complete|Uvicorn running", re.I)
    COMPLETION_RE = re.compile(r"Serving Benchmark Result", re.I)
    FAILED_REQUESTS_RE = re.compile(r"Failed requests:\s+([0-9]+)", re.I)
    SUCCESSFUL_REQUESTS_RE = re.compile(r"Successful requests:\s+([0-9]+)", re.I)
    # A benchmark cell with a few transient request drops is still a usable perf
    # data point; only abort the sweep when the failure FRACTION exceeds this.
    MAX_FAILED_REQUEST_FRACTION = 0.01
    CLIENT_CRASH_RE = re.compile(r"Traceback \(most recent call last\)", re.I)
    CLIENT_LAUNCH_FAIL_RE = re.compile(
        r"unrecognized arguments|invalid choice|error: argument |command not found|: No such file or directory",
        re.I,
    )
    EARLY_FAILURE_RE = re.compile(
        r"no such file or directory|command not found|cannot access|failed to start"
        r"|unrecognized arguments|invalid choice|error: argument "
        r"|Free memory on device.*less than desired"
        r"|Engine core initialization failed"
        r"|WorkerProc failed to start",
        re.I,
    )
    FATAL_LOG_RE = re.compile(
        r"Free memory on device.{0,80}less than desired"
        r"|Engine core initialization failed"
        r"|RuntimeError:.*[Ee]ngine",
        re.I,
    )
    SERVER_STATE_RE = re.compile(r"^server-state log=(present|missing) pid=(alive|dead|none)$", re.M)
    _MAX_MODEL_LEN_PAD = 8
    # timeouts.server_ready_s and timeouts.client_s are totals, spent on the
    # waits each suite's shipped configs used: (server warmup, server poll
    # interval, client first wait, client poll interval).
    SCHEDULES = {"single": (330, 60, 120, 60), "distributed": (30, 10, 10, 10)}
    # Used when a total is null: 330 s + 60 x 60 s, and 120 s + 20 x 60 s.
    DEFAULT_SERVER_READY_S = 3930
    DEFAULT_CLIENT_S = 1320
    # Client fields the job writes itself; any other client value is a flag.
    _CLIENT_FIELDS = frozenset(
        {
            "num_prompts",
            "random_range_ratio",
            "seed",
            "request_rate",
            "burstiness",
            "random_prefix_len",
            "tokenizer_mode",
            "dataset_name",
            "ignore_eos",
            "trust_remote_code",
            "random_input_len",
            "random_output_len",
            "max_concurrency",
        }
    )

    def __init__(
        self,
        orch,
        variant,
        isl,
        osl,
        concurrency,
        num_prompts,
        benchmark_params=None,
        ib_hcas: Optional[list] = None,
        log_subdir="vllm",
    ):
        self.orch = orch
        self.variant = variant
        self.isl = str(isl)
        self.osl = str(osl)
        self.concurrency = str(concurrency)
        self.num_prompts = str(num_prompts)
        self.ib_hcas = [] if container_ib_hcas(variant.container) is not None else (ib_hcas or [])
        self.log_subdir = log_subdir
        self.hosts = tuple(orch.hosts)
        if not self.hosts:
            raise ValueError("VllmJob requires at least one target host")
        topology = getattr(variant, "_effective_topology", None) if hasattr(variant, "__pydantic_private__") else None
        if topology is not None and topology.hosts != self.hosts:
            raise ValueError("vLLM topology hosts do not match the orchestrator")

        p = variant.server_params
        tp, dp = int(p.tp), int(p.dp)
        if dp < 1 or tp < 1 or tp % dp:
            raise ValueError(
                f"data_parallel_size {dp} must divide tensor_parallel_size {tp}, and both must be at least 1"
            )
        b = dict(benchmark_params or {}) or variant.client_values()
        self.tp = str(p.tp)
        self.pp = str(topology.pipeline_parallel_size) if topology is not None else str(p.pp)
        self.master_addr = self.hosts[0]
        self.master_port = str(p.master_port)
        self.nnodes = str(topology.nnodes) if topology is not None else str(len(self.hosts))
        if dp > 1 and int(self.nnodes) > 1 and dp % int(self.nnodes):
            raise ValueError(f"data_parallel_size {dp} must be a multiple of the {self.nnodes} nodes it spans")
        self.port_no = str(p.port)
        self.random_range_ratio = str(b["random_range_ratio"])
        self.random_prefix_len = str(b["random_prefix_len"])
        self.burstiness = str(b["burstiness"])
        self.seed = str(b["seed"])
        self.request_rate = str(b["request_rate"])
        self.tokenizer_mode = str(b["tokenizer_mode"])
        self.base_url = "http://0.0.0.0"
        self.dataset_name = str(b.get("dataset_name", "random"))
        self.backend = "vllm"
        self.ignore_eos = bool(b.get("ignore_eos", True))
        self.trust_remote_code = bool(b.get("trust_remote_code", False))

        self.expert_parallel = p.ep
        self.dp = p.dp
        self.rank_tp = str(int(self.tp) // self.dp)
        self.model_id = p.model
        self.log_dir = variant.paths.log_dir
        self.serve_args = dict(p.engine_args)
        self.max_model_len = p.max_model_length
        # An explicit null sends no --max-model-len, so vLLM uses the model's own length.
        self.derive_max_model_len = "max_model_length" not in p.model_fields_set
        self.distributed_executor_backend = variant.vllm.distributed_executor_backend
        self.benchmark_options = {key: value for key, value in b.items() if key not in self._CLIENT_FIELDS}
        self.server_env = {}
        self.models_dir = variant.paths.models_dir
        self.hf_token_file = variant.paths.hf_token_file
        self.ib_netdev = None if container_sets_sockets(variant.container) else variant.ib_netdev

        self.out_dir = f"{self.log_dir}/{self.log_subdir}/out-node0/isl{self.isl}_osl{self.osl}_conc{self.concurrency}"
        self.server_log = f"{self.out_dir}/vllm_serve_server.log"
        self.server_pid_file = f"{self.out_dir}/server.pid"
        self.client_log = f"{self.out_dir}/client.log"

        self._precheck_wait = 30
        self._launch_retries = 2
        self._launch_retry_wait = 10
        self._dp_address = None
        suite = getattr(variant, "_suite", "") or ("distributed" if len(self.hosts) > 1 else "single")
        warmup, server_poll, client_wait, client_poll = self.SCHEDULES[suite]
        server_ready_s = variant.timeouts.server_ready_s or self.DEFAULT_SERVER_READY_S
        client_s = variant.timeouts.client_s or self.DEFAULT_CLIENT_S
        self._warmup_wait, self._server_poll_count = poll_schedule(server_ready_s, warmup, server_poll)
        self._server_poll_wait = server_poll
        self._client_initial_wait, self._client_poll_count = poll_schedule(client_s, client_wait, client_poll)
        self._client_poll_wait = client_poll

    # ---------- derived builders ----------

    @property
    def _is_ray_backend(self):
        """True iff the server is configured to use the ray distributed executor.

        Checks serve_args at call time (not a cached snapshot) so callers that
        mutate serve_args after construction see the updated value.  Only the
        exact lowercase string 'ray' matches (AC6/AC8 case-sensitivity).
        """
        return self.distributed_executor_backend == "ray"

    def _derive_max_model_len(self):
        ratio = float(self.random_range_ratio)
        worst_case_length = (int(self.isl) + int(self.osl)) * (1.0 + ratio)
        return str(math.ceil(worst_case_length) + int(self.random_prefix_len) + self._MAX_MODEL_LEN_PAD)

    def _data_parallel_address(self):
        """Rank 0's IPv4 address as the other ranks reach it.

        A node can resolve its own host name to loopback (/etc/hosts), so a host
        name is resolved on hosts[1] instead. Raises RuntimeError when only a
        loopback address, or none, is found.
        """
        if self._dp_address is not None:
            return self._dp_address
        head, peer = self.hosts[0], self.hosts[1]
        try:
            candidates = [ipaddress.IPv4Address(head)]
            output = head
        except ipaddress.AddressValueError:
            cmd = f"getent ahostsv4 {shlex.quote(head)}"
            out = self.orch.exec(cmd, hosts=[peer], detailed=True, timeout=30, print_console=False)
            result = (out or {}).get(peer) or {}
            output = str(result.get("output") or "")
            candidates = []
            if result.get("exit_code", 0) == 0:
                for token in output.split():
                    try:
                        candidates.append(ipaddress.IPv4Address(token))
                    except ipaddress.AddressValueError:
                        continue
        routable = [address for address in candidates if not address.is_loopback]
        if not routable:
            raise RuntimeError(
                f"no routable IPv4 address for data-parallel head {head} as seen from {peer}: "
                f"{output.strip()[-300:]!r}; every rank must reach rank 0 at a non-loopback address"
            )
        self._dp_address = str(routable[0])
        return self._dp_address

    def _server_argv(self, rank: int) -> list:
        """vllm serve arg list for a specific node rank.

        Distributed flags added iff nnodes > 1. On single-node (nnodes=1)
        this yields a plain single-node vllm serve command, plus
        --pipeline-parallel-size when pp > 1.
        """
        argv = [
            "vllm",
            "serve",
            self.model_id,
            "--tensor-parallel-size",
            self.rank_tp,
            "--port",
            str(self.port_no),
        ]
        if self.max_model_len is not None:
            argv += ["--max-model-len", str(self.max_model_len)]
        elif self.derive_max_model_len:
            argv += ["--max-model-len", self._derive_max_model_len()]
        if self.expert_parallel:
            argv.append("--enable-expert-parallel")
        if self.dp > 1:
            argv += ["--data-parallel-size", str(self.dp)]
            if int(self.nnodes) > 1:
                local = self.dp // int(self.nnodes)
                argv += [
                    "--data-parallel-size-local",
                    str(local),
                    "--data-parallel-address",
                    self._data_parallel_address(),
                    "--data-parallel-rpc-port",
                    str(self.master_port),
                ]
                if rank > 0:
                    argv += ["--data-parallel-start-rank", str(rank * local), "--headless"]
        elif int(self.nnodes) > 1 and not self._is_ray_backend:
            # mp multi-node: inject the full distributed-executor block.
            # Ray multi-node omits all of these (AC16); the backend flag arrives
            # via _flatten_serve_args below (AC17).
            argv += [
                "--node-rank",
                str(rank),
                "--master-addr",
                str(self.master_addr),
                "--master-port",
                str(self.master_port),
                "--nnodes",
                str(self.nnodes),
                "--pipeline-parallel-size",
                str(self.pp),
                "--distributed-executor-backend",
                "mp",
            ]
            if rank > 0:
                argv.append("--headless")
        elif int(self.pp) > 1:
            argv += ["--pipeline-parallel-size", str(self.pp)]
        if int(self.nnodes) > 1 and self._is_ray_backend:
            argv += ["--distributed-executor-backend", "ray"]
        argv.extend(serialize_cli_options(self.serve_args))
        return argv

    def _rank_log(self, rank: int) -> str:
        return self.server_log.replace("out-node0", f"out-node{rank}")

    def _rank_pid_file(self, rank):
        return self.server_pid_file.replace("out-node0", f"out-node{rank}")

    def server_signature(self):
        """Identity of the vllm server for this cell, independent of rank, the
        client-only knobs (concurrency, num_prompts), and per-cell log paths.

        Two cells with the same signature are served by an identical server, so
        the running server can be reused without a stop/start/reload. Built from
        the rank-0 argv with the rank-specific --node-rank stripped, plus the
        server env map (which build_server_cmd writes into the env script).
        Concurrency is a client arg only and never appears here, so cells that
        differ only in concurrency share a signature.
        """
        argv = list(self._server_argv(0))
        # Drop the rank token so rank-0 vs rank-N argvs compare equal; the rest
        # of the distributed flags (master/nnodes/pp) are identical across cells.
        if "--node-rank" in argv:
            i = argv.index("--node-rank")
            del argv[i : i + 2]
        env_items = tuple(sorted((str(k), str(v)) for k, v in self.server_env.items()))
        return (tuple(argv), env_items)

    # ---------- server side ----------

    def build_server_cmd(self):
        """Write the server environment and create per-rank output directories.

        HF_TOKEN is read from paths.hf_token_file inside the container when the
        script is sourced, so the token never appears in a logged command. A
        missing or empty file leaves it empty: vLLM serves pre-staged models.
        """
        token_file = shlex.quote(self.hf_token_file)
        env_lines = [
            f"if [ -s {token_file} ]; then export HF_TOKEN=\"$(tr -d '[:space:]' < {token_file})\"; else export HF_TOKEN=; fi",
            f"export HF_HUB_CACHE={shlex.quote(self.models_dir)}",
        ]
        if self.ib_hcas:
            env_lines.append(f"export NCCL_IB_HCA={shlex.quote(','.join(self.ib_hcas))}")
        if self.ib_netdev:
            env_lines.append(f"export NCCL_SOCKET_IFNAME={shlex.quote(self.ib_netdev)}")
            env_lines.append(f"export GLOO_SOCKET_IFNAME={shlex.quote(self.ib_netdev)}")
            env_lines.append(f"export TP_SOCKET_IFNAME={shlex.quote(self.ib_netdev)}")
        for k, v in self.server_env.items():
            env_lines.append(f"export {k}={shlex.quote(str(v))}")
        env_script = "\n".join(env_lines) + "\n"
        self.orch.exec("bash -c " + shlex.quote(f"printf '%s' {shlex.quote(env_script)} > /tmp/server_env_script.sh"))
        for rank in range(int(self.nnodes)):
            rank_dir = self.out_dir.replace("out-node0", f"out-node{rank}")
            # Cleared before the launch, so a launch exec that never ran leaves
            # no earlier run's log or PID file for _server_state to find.
            stale = f"{shlex.quote(self._rank_log(rank))} {shlex.quote(self._rank_pid_file(rank))}"
            self.orch.exec(f"mkdir -p {shlex.quote(rank_dir)} && rm -f {stale}")

    def _bootstrap_ray_cluster(self):
        """Bootstrap a Ray cluster across all hosts before launching vllm serve.

        Sequence (AC9-11, AC26-27):
          1. Head: ``ray start --head --port=<master_port>``
          2. Workers: ``ray start --address=<head>:<port>`` (one per worker rank)
          3. Any non-zero exit code OR EARLY_FAILURE_RE match in output raises
             RuntimeError before serve is attempted.
        """
        head = self.hosts[0]
        # Step 1: bootstrap head node.
        head_cmd = f"ray start --head --port={self.master_port}"
        out = self.orch.exec(head_cmd, hosts=[head], detailed=True)
        for h, result in (out or {}).items():
            if result.get("exit_code", 0) != 0 or self.EARLY_FAILURE_RE.search(result.get("output", "") or ""):
                raise RuntimeError(f"ray bootstrap failed on {h} rank 0")
        # Step 2: bootstrap each worker node.
        for rank, host in enumerate(self.hosts):
            if rank == 0:
                continue
            worker_cmd = f"ray start --address={self.master_addr}:{self.master_port}"
            out = self.orch.exec(worker_cmd, hosts=[host], detailed=True)
            for h, result in (out or {}).items():
                if result.get("exit_code", 0) != 0 or self.EARLY_FAILURE_RE.search(result.get("output", "") or ""):
                    raise RuntimeError(f"ray bootstrap failed on {h} rank {rank}")

    def start_server(self):
        """Launch vllm serve on each host with the correct --node-rank.

        For ray multi-node: bootstrap the Ray cluster first (head then workers),
        then launch vllm serve on the head node only (AC9-15).
        For mp or single-node: launch vllm serve on every host in rank order.
        """
        if self._is_ray_backend and int(self.nnodes) > 1:
            # Ray multi-node: cluster bootstrap then head-only serve (AC12).
            self._bootstrap_ray_cluster()
            self._launch_server(0, self.hosts[0])
        else:
            # mp multi-node or single-node (any backend): serve on every host.
            for rank, host in enumerate(self.hosts):
                self._launch_server(rank, host)

    def _launch_server(self, rank, host):
        """Start vllm serve for one rank in the background and record its PID.

        A launch whose exec returns no exit status (-1) is retried, but only
        while it has left neither a log nor a PID file behind.
        """
        rank_log = shlex.quote(self._rank_log(rank))
        pid_file = shlex.quote(self._rank_pid_file(rank))
        serve_cmd = " ".join(shlex.quote(str(a)) for a in self._server_argv(rank))
        inner = f"source /tmp/server_env_script.sh && {{ nohup {serve_cmd} < /dev/null > {rank_log} 2>&1 & echo $! > {pid_file}; }}"
        for attempt in range(1, self._launch_retries + 2):
            out = self.orch.exec("bash -c " + shlex.quote(inner), hosts=[host], detailed=True)
            lost = None
            for h, result in (out or {}).items():
                output = result.get("output", "") or ""
                exit_code = result.get("exit_code", 0)
                if self.EARLY_FAILURE_RE.search(output) or exit_code not in (0, -1):
                    raise RuntimeError(f"vllm server failed to launch on {h} (rank {rank}): {output[-500:]}")
                if exit_code == -1:
                    lost = output
            if lost is None:
                return
            # -1 means the transport failed, which says nothing about the command.
            # Relaunching over a launch that got through would race it for the port.
            time.sleep(self._launch_retry_wait)
            state = self._server_state(rank, host)
            log.warning("vllm serve launch on %s (rank %d) lost, attempt %d, probe %s", host, rank, attempt, state)
            if state != ("missing", "none"):
                return
        raise RuntimeError(f"vllm server not started on {host} (rank {rank}): launch exec lost: {lost[-500:]}")

    def _server_state(self, rank, host):
        """Probe one rank's server log and PID file.

        Returns (log_state, pid_state): "present"/"missing" and "alive"/"dead"/"none",
        or ("unknown", "unknown") when the probe gets no answer.
        """
        log_path = shlex.quote(self._rank_log(rank))
        pid_path = shlex.quote(self._rank_pid_file(rank))
        # A zombie counts as dead: kill -0 succeeds on one, and CVS containers run
        # `sleep infinity` as PID 1, which never reaps the orphaned server.
        probe = (
            f"if [ -e {log_path} ]; then log=present; else log=missing; fi; "
            f"pid=$(cat {pid_path} 2>/dev/null); "
            'if [ -z "$pid" ]; then state=none; '
            'elif kill -0 "$pid" 2>/dev/null && ! grep -qs "^State:[[:space:]]*[ZX]" "/proc/$pid/status"; '
            "then state=alive; else state=dead; fi; "
            'echo "server-state log=$log pid=$state"'
        )
        out = self.orch.exec("bash -c " + shlex.quote(probe), hosts=[host], detailed=True, print_console=False)
        for result in (out or {}).values():
            states = self.SERVER_STATE_RE.findall(result.get("output", "") or "")
            if states:
                return states[-1]
        return ("unknown", "unknown")

    def is_ready(self):
        """Check readiness on each node using its own per-rank log path.

        Headless worker nodes (rank > 0) never log 'Application startup
        complete' — they have no API server. Only check the head (rank 0)
        for the startup pattern; worker ranks are considered ready implicitly
        once the head is up.
        """
        pattern = self.READINESS_RE.pattern
        for rank, host in enumerate(self.hosts):
            if rank > 0 and int(self.nnodes) > 1:
                continue
            rank_log = self._rank_log(rank)
            # The SSH layer can report exit 0 before grep has finished, so only a
            # matching line in the output counts; a timeout's output is exception text.
            out = self.orch.exec(
                f"grep -m1 -iE {shlex.quote(pattern)} {shlex.quote(rank_log)}",
                detailed=True,
                hosts=[host],
            )
            if not out or not all(self.READINESS_RE.search(r.get("output") or "") for r in out.values()):
                return False
        return True

    def _check_early_failure(self, emit_tail: bool = False):
        """Check per-rank logs on each host for early failure / fatal patterns.

        Also raises when the rank log or PID file is missing (the server never started)
        or the server's PID is dead, which catches exits that log no known pattern.

        Ray worker nodes (rank > 0 under ray multi-node) do not produce a
        per-rank server log because vllm serve only runs on the head under ray.
        Tailing/grepping a non-existent log on a worker would spuriously fail
        or hang, so workers are skipped entirely (AC22).
        """
        for rank, host in enumerate(self.hosts):
            if self._is_ray_backend and int(self.nnodes) > 1 and rank > 0:
                continue
            rank_log = self._rank_log(rank)
            log_state, pid_state = self._server_state(rank, host)
            if log_state == "missing":
                raise RuntimeError(f"vllm server not started on {host} (rank {rank}): no log at {rank_log}")
            if pid_state == "none":
                raise RuntimeError(
                    f"vllm server not started on {host} (rank {rank}): no PID file at {self._rank_pid_file(rank)}"
                )
            tail = ""
            # print_console=False: the tail is re-emitted below under emit_tail
            # with host+rank+provenance labels, which is the copy worth keeping.
            # Without this the same 30 lines land in the log on every poll.
            out = self.orch.exec(f"tail -30 {shlex.quote(rank_log)}", hosts=[host], print_console=False)
            for h, output in (out or {}).items():
                tail = output or ""
                if emit_tail:
                    for line in (output or "").splitlines():
                        log.info("[%s rank%d server.log] %s", h, rank, line)
                if self.EARLY_FAILURE_RE.search(output or ""):
                    raise RuntimeError(f"vllm server early failure on {h} (rank {rank}): {(output or '')[-500:]}")
            out = self.orch.exec(
                f"grep -m1 -iE {shlex.quote(self.FATAL_LOG_RE.pattern)} {shlex.quote(rank_log)}",
                detailed=True,
                hosts=[host],
                print_console=False,
            )
            for h, r in (out or {}).items():
                if r.get("exit_code") == 0 and r.get("output", "").strip():
                    raise RuntimeError(f"vllm server fatal error on {h} (rank {rank}): {r['output'].strip()[-500:]}")
            if pid_state == "dead":
                raise RuntimeError(f"vllm server exited during startup on {host} (rank {rank}): {tail[-500:]}")

    def wait_ready(self):
        log.info("waiting %ds for server log to materialise", self._precheck_wait)
        time.sleep(self._precheck_wait)

        self._check_early_failure(emit_tail=True)

        log.info("warmup wait %ds", self._warmup_wait)
        time.sleep(self._warmup_wait)

        self._check_early_failure(emit_tail=True)

        for it in range(self._server_poll_count):
            log.info("readiness poll iter=%d/%d", it, self._server_poll_count - 1)
            if self.is_ready():
                log.info("server ready (iter=%d)", it)
                return
            self._check_early_failure()
            time.sleep(self._server_poll_wait)
        raise RuntimeError("vllm server did not become ready before timeout")

    def stop_server(self):
        """Broadcast pkill to ALL nodes so no stray shard lingers.

        For ray multi-node, additionally broadcasts ``ray stop`` after the pkill
        to tear down the Ray cluster (AC18-19).  Idempotent: can be called
        multiple times without raising (AC21, t35).
        """
        log.info("stopping vllm server")
        self.orch.exec("bash -c 'pkill -f \"vllm serve\" || true'")
        time.sleep(5)
        if self._is_ray_backend and int(self.nnodes) > 1:
            self.orch.exec("ray stop")

    # ---------- smoke ----------

    def probe_openai_endpoints(self):
        """Smoke-test the server's OpenAI-compatible HTTP API via `orch.exec_on_head`.

        Reuses the framework-agnostic `OpenAIProbe` (shared with the sglang
        suite's `docker exec`-based probe): GET /v1/models, POST
        /v1/chat/completions, POST /v1/completions, and a structured-JSON
        chat completion. The probe script is stdlib-only Python, base64'd
        into a heredoc-free `exec` so no file needs staging/cleanup outside
        the one temp path. Runs on the HEAD node only (like run_client /
        parse_results): the client always talks to http://head:port, so
        broadcasting the probe to every node would needlessly recheck the
        same endpoint N times on multinode.

        Returns the per-step "<title> -> Pass|Fail (<code>)" summary lines.
        Raises RuntimeError on a malformed/missing probe response or a
        failed check (mirrors parse_results: hard-fail rather than a
        silently-green empty result).
        """
        probe_src = OpenAIProbe.probe_script(int(self.port_no), self.model_id)
        b64 = base64.b64encode(probe_src.encode("utf-8")).decode("ascii")
        probe_path = f"{self.out_dir}/openai_probe.py"
        cmd = (
            f"mkdir -p {shlex.quote(self.out_dir)} && "
            f"echo {shlex.quote(b64)} | base64 -d > {shlex.quote(probe_path)} && "
            f"python3 {shlex.quote(probe_path)}"
        )
        out = self.orch.exec_on_head("bash -c " + shlex.quote(cmd))

        raw = next(iter(out.values()), None) if out else None
        if not raw or not str(raw).strip():
            raise RuntimeError(f"OpenAI-compatible probe produced no output: {out!r}")

        last_line = str(raw).strip().splitlines()[-1]
        try:
            parsed = json.loads(last_line)
        except json.JSONDecodeError as e:
            raise RuntimeError(f"OpenAI-compatible probe invalid JSON: {e!r} raw={raw!r}") from e
        if not isinstance(parsed, dict):
            raise RuntimeError(f"OpenAI-compatible probe expected JSON object, got {type(parsed).__name__!r}")

        results = {}
        for step, val in parsed.items():
            if not (isinstance(val, (list, tuple)) and len(val) == 2):
                raise RuntimeError(f"OpenAI-compatible probe bad shape at {step!r}: {val!r}")
            results[step] = (int(val[0]), val[1])

        OpenAIProbe.log_results(results, log)
        ok, err = OpenAIProbe.check_results(results, port=self.port_no, logger=log)
        summary = OpenAIProbe.summarize_results(results, ok, err)
        if not ok:
            raise RuntimeError(err)
        return summary

    # ---------- client side (head-only) ----------

    def run_client(self):
        """Launch the benchmark client on the orchestrator head."""
        self.orch.exec_on_head(f"mkdir -p {shlex.quote(self.out_dir)}")
        args = [
            "vllm",
            "bench",
            "serve",
            "--model",
            self.model_id,
            "--backend",
            self.backend,
            "--base-url",
            f"{self.base_url}:{self.port_no}",
            "--dataset-name",
            self.dataset_name,
            "--num-prompts",
            self.num_prompts,
            "--random-input-len",
            self.isl,
            "--random-output-len",
            self.osl,
            "--max-concurrency",
            self.concurrency,
            "--request-rate",
            self.request_rate,
            "--burstiness",
            self.burstiness,
            "--tokenizer-mode",
            self.tokenizer_mode,
            "--seed",
            self.seed,
            "--random-range-ratio",
            self.random_range_ratio,
            "--random-prefix-len",
            self.random_prefix_len,
            "--percentile-metrics",
            _PERCENTILE_METRICS,
            "--metric-percentiles",
            _METRIC_PERCENTILES,
            "--save-result",
            "--result-dir",
            self.out_dir,
            "--result-filename",
            "results",
        ]
        if self.ignore_eos:
            args.append("--ignore-eos")
        if self.trust_remote_code:
            args.append("--trust-remote-code")
        args.extend(serialize_cli_options(self.benchmark_options))
        bench_cmd = " ".join(shlex.quote(str(a)) for a in args)
        client_cmd = f"source /tmp/server_env_script.sh && {bench_cmd} > {shlex.quote(self.client_log)} 2>&1 &"
        self.orch.exec_on_head("bash -c " + shlex.quote(client_cmd))

    def wait_client_complete(self):
        """Poll the client log on the HEAD node only via exec_on_head.

        Polls silently (no per-iteration log dump) to keep the captured section
        clean. After completion, dump_client_log() emits the full log once.
        """
        log.info("client initial wait %ds", self._client_initial_wait)
        time.sleep(self._client_initial_wait)
        for it in range(self._client_poll_count):
            # print_console=False: this poll re-reads the same growing log every
            # iteration. dump_client_log() emits it in full on every exit path
            # below, so logging each poll only duplicates that.
            out = self.orch.exec_on_head(f"tail -2000 {shlex.quote(self.client_log)}", print_console=False)
            failed = []
            done = []
            for host, output in out.items():
                txt = output or ""
                done.append(bool(self.COMPLETION_RE.search(txt)))
                if self.CLIENT_CRASH_RE.search(txt) or self.CLIENT_LAUNCH_FAIL_RE.search(txt):
                    failed.append((host, txt[-500:]))
                else:
                    fm = self.FAILED_REQUESTS_RE.search(txt)
                    n_failed = int(fm.group(1)) if fm else 0
                    if n_failed > 0:
                        sm = self.SUCCESSFUL_REQUESTS_RE.search(txt)
                        n_ok = int(sm.group(1)) if sm else 0
                        total = n_ok + n_failed
                        frac = (n_failed / total) if total else 1.0
                        if frac > self.MAX_FAILED_REQUEST_FRACTION:
                            failed.append((host, f"Failed requests: {n_failed}/{total} ({frac:.1%}) -- {txt[-500:]}"))
                        else:
                            log.warning(
                                "%s: %d/%d requests failed (%.2f%%) — within tolerance (<=%.0f%%), continuing",
                                host,
                                n_failed,
                                total,
                                frac * 100,
                                self.MAX_FAILED_REQUEST_FRACTION * 100,
                            )
            if failed:
                self.dump_client_log()
                raise RuntimeError("client failed: " + "; ".join(f"{h}: {m}" for h, m in failed))
            if done and all(done):
                log.info("client complete (iter=%d)", it)
                self.dump_client_log()
                return
            time.sleep(self._client_poll_wait)
        self.dump_client_log()
        raise RuntimeError("client did not complete before poll cap")

    def dump_client_log(self):
        """Emit the full client log to the captured section once after completion."""
        out = self.orch.exec_on_head(f"cat {shlex.quote(self.client_log)}", print_console=False)
        for host, text in (out or {}).items():
            for line in (text or "").splitlines():
                log.info("[%s client.log] %s", host, line)

    def dump_server_log(self):
        """Emit each rank's full server log to the captured section once.

        Mirrors dump_client_log(), but per-rank since every node (other than
        ray-backend headless workers, which never run vllm serve) has its own
        server log. Call this after the benchmark finishes -- success or
        failure -- so a mid-run server crash (e.g. EngineDeadError) is
        preserved in the captured output even though _check_early_failure()
        stops tailing this log once startup is confirmed.
        """
        for rank, host in enumerate(self.hosts):
            if self._is_ray_backend and int(self.nnodes) > 1 and rank > 0:
                continue
            rank_log = self._rank_log(rank)
            out = self.orch.exec(f"cat {shlex.quote(rank_log)}", hosts=[host], print_console=False)
            for h, text in (out or {}).items():
                for line in (text or "").splitlines():
                    log.info("[%s rank%d server.log] %s", h, rank, line)

    def parse_results(self):
        """Fetch and parse the results artifact from the HEAD node via exec_on_head."""
        artifact = f"{self.out_dir}/results"
        out = self.orch.exec_on_head(f"cat {shlex.quote(artifact)}", print_console=False)
        results = {}
        for host, text in out.items():
            text = (text or "").strip()
            if not text:
                raise RuntimeError(f"empty/missing results artifact on {host}: {artifact}")
            try:
                raw = json.loads(text)
            except (json.JSONDecodeError, ValueError) as e:
                # The artifact is read with print_console=False, so its content
                # is nowhere else in the log -- carry a slice into the error or
                # the failure is undiagnosable.
                # repr() keeps the snippet on one line: the artifact can be a
                # stack trace or an HTML error page, and raw newlines there
                # would break up CI output and pasted ticket bodies.
                raise RuntimeError(f"unparseable results artifact on {host}: {artifact}: {e}: {text[:500]!r}") from e
            results[host] = project_vllm_metrics(
                raw,
                tp=self.tp,
                isl=self.isl,
                pp=self.pp,
                artifact_path=f'{host}:{artifact}',
            )
        return results
