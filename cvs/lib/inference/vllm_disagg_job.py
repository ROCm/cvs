'''
Disaggregated prefill/decode vLLM benchmark job.

The first group of hosts serves one prefill instance and the remaining hosts serve
one decode instance. Each instance is a ``VllmJob`` scoped to its own hosts, so
tensor, pipeline, data and expert parallelism and the multi-host launch work as
they do in ``vllm_distributed``. A proxy on the first prefill host takes the client
requests, runs them on the prefill instance and hands the KV cache to the decode
instance (``vllm_disagg_proxy.py``); the benchmark client and accuracy tasks talk
to the proxy on ``server_params.port``.

The job offers the interface ``VllmJob`` has for the suite stages, so
``cvs.tests.inference.vllm._common`` runs either one.
'''

import base64
import json
import shlex
import time

from cvs.lib import globals
from cvs.lib.inference.utils.vllm_config_loader import (
    MOONCAKE_CONNECTOR,
    MORIIO_CONNECTOR,
    NIXL_CONNECTOR,
    connector_of,
)
from cvs.lib.inference.vllm_disagg_proxy import proxy_script
from cvs.lib.inference.vllm_job import VllmJob
from cvs.lib.inference.vllm_topology import EffectiveDisaggTopology, EffectiveVllmTopology

log = globals.log

PROXY_SCRIPT_NAME = "vllm_disagg_proxy.py"
KV_ROLES = {"prefill": "kv_producer", "decode": "kv_consumer"}


def is_disaggregated(variant):
    """True when the variant is bound to the disaggregated suite."""
    return getattr(variant, "_suite", "") == "disaggregated"


def kv_transfer_config(server, role, proxy_host):
    """The ``--kv-transfer-config`` of one role for the connector ``server`` names; ``proxy_host`` is the proxy's host."""
    connector = connector_of(server)
    extra = dict(server.kv_connector_extra_config)
    if connector == MORIIO_CONNECTOR:
        extra.update(
            proxy_ip=proxy_host,
            proxy_ping_port=str(server.proxy_ping_port),
            http_port=str(getattr(server, f"{role}_port")),
            handshake_port=str(server.handshake_port),
            notify_port=str(server.notify_port),
        )
    config = {"kv_connector": connector, "kv_role": KV_ROLES[role]}
    if extra:
        config["kv_connector_extra_config"] = extra
    return config


def role_env(server, role):
    """The server environment one role needs for the connector ``server`` names."""
    connector = connector_of(server)
    if connector == MOONCAKE_CONNECTOR and role == "prefill":
        return {"VLLM_MOONCAKE_BOOTSTRAP_PORT": str(server.bootstrap_port)}
    if connector == NIXL_CONNECTOR:
        return {"VLLM_NIXL_SIDE_CHANNEL_PORT": str(server.side_channel_port)}
    return {}


class ScopedOrch:
    """The orchestrator limited to some of its hosts, with those as the default target of ``exec``."""

    def __init__(self, orch, hosts):
        self._orch = orch
        self.hosts = tuple(hosts)

    def exec(self, cmd, hosts=None, **kwargs):
        return self._orch.exec(cmd, hosts=list(self.hosts if hosts is None else hosts), **kwargs)

    def exec_on_head(self, cmd, **kwargs):
        return self._orch.exec(cmd, hosts=[self.hosts[0]], **kwargs)

    def __getattr__(self, name):
        return getattr(self._orch, name)


class _RoleJob(VllmJob):
    """The ``vllm serve`` instance of one role."""

    def __init__(self, role, server_env, **kwargs):
        super().__init__(**kwargs)
        self.role = role
        self.server_env = dict(server_env)

    def _launch_env(self, host):
        # The other role connects to this address, so it must be the host's own and not vLLM's localhost default.
        if connector_of(self.variant.server_params) == NIXL_CONNECTOR:
            return {"VLLM_NIXL_SIDE_CHANNEL_HOST": host}
        return {}


class VllmDisaggJob:
    # The proxy answers /health only once the prefill and decode instances do.
    PROXY_HEALTH_POLLS = 30
    PROXY_HEALTH_WAIT_S = 2

    def __init__(
        self,
        orch,
        variant,
        isl,
        osl,
        concurrency,
        num_prompts,
        benchmark_params=None,
        ib_hcas=None,
        log_subdir="vllm",
    ):
        topology = getattr(variant, "_effective_topology", None)
        if not isinstance(topology, EffectiveDisaggTopology):
            raise ValueError("VllmDisaggJob requires a variant bound to a disaggregated topology")
        if topology.hosts != tuple(orch.hosts):
            raise ValueError("vLLM topology hosts do not match the orchestrator")

        self.orch = orch
        self.variant = variant
        self.hosts = topology.hosts
        self.nnodes = str(len(self.hosts))
        self.head = self.hosts[0]
        self.base_url = "http://0.0.0.0"
        self.port_no = str(variant.server_params.port)

        common = {
            "isl": isl,
            "osl": osl,
            "concurrency": concurrency,
            "num_prompts": num_prompts,
            "benchmark_params": benchmark_params,
            "ib_hcas": ib_hcas,
        }
        server = variant.server_params
        self.connector = connector_of(server)
        self.bootstrap_port = server.bootstrap_port
        self.ping_port = server.proxy_ping_port
        self.prefill = self._role_job("prefill", topology.prefill, log_subdir, common)
        self.decode = self._role_job("decode", topology.decode, log_subdir, common)
        self.client = self._client_job(log_subdir, common)

        self.prefill_url = f"http://{topology.prefill.hosts[0]}:{server.prefill_port}"
        self.decode_url = f"http://{topology.decode.hosts[0]}:{server.decode_port}"
        proxy_dir = f"{variant.paths.log_dir}/{log_subdir}/proxy"
        self.proxy_script_path = f"{proxy_dir}/{PROXY_SCRIPT_NAME}"
        self.proxy_log = f"{proxy_dir}/proxy.log"
        self.proxy_pid_file = f"{proxy_dir}/proxy.pid"

    def _role_job(self, name, role_topology, log_subdir, common):
        server = self.variant.server_params
        role_variant = self.variant.model_copy(deep=True)
        role_variant.server_params.port = getattr(server, f"{name}_port")
        role_variant.server_params.engine_args = {
            **role_variant.server_params.engine_args,
            **getattr(server, f"{name}_engine_args"),
            "kv_transfer_config": kv_transfer_config(server, name, self.head),
        }
        role_variant.bind_effective_topology(role_topology, suite=role_topology.mode)
        return _RoleJob(
            role=name,
            server_env=role_env(server, name),
            orch=ScopedOrch(self.orch, role_topology.hosts),
            variant=role_variant,
            log_subdir=f"{log_subdir}/{name}",
            **common,
        )

    def _client_job(self, log_subdir, common):
        client_variant = self.variant.model_copy(deep=True)
        client_variant.bind_effective_topology(EffectiveVllmTopology("single", (self.head,), 1), suite="single")
        client = VllmJob(
            orch=ScopedOrch(self.orch, [self.head]),
            variant=client_variant,
            log_subdir=log_subdir,
            **common,
        )
        # Throughput per GPU divides by the GPUs of both instances.
        gpus = sum(int(role.tp) * int(role.pp) for role in (self.prefill, self.decode))
        client.tp = str(gpus)
        client.pp = "1"
        return client

    # ---------- the stage interface ----------

    @property
    def derive_max_model_len(self):
        return self.prefill.derive_max_model_len

    @property
    def max_model_len(self):
        return self.prefill.max_model_len

    @max_model_len.setter
    def max_model_len(self, value):
        self.prefill.max_model_len = value
        self.decode.max_model_len = value

    def server_signature(self):
        """Identity of the servers for this cell; cells with equal signatures share the running servers."""
        return ("disaggregated", self.prefill.server_signature(), self.decode.server_signature(), self.port_no)

    # ---------- server side ----------

    def build_server_cmd(self):
        self.prefill.build_server_cmd()
        self.decode.build_server_cmd()
        proxy_dir = self.proxy_script_path.rsplit("/", 1)[0]
        stale = f"{shlex.quote(self.proxy_log)} {shlex.quote(self.proxy_pid_file)}"
        self.orch.exec(f"mkdir -p {shlex.quote(proxy_dir)} && rm -f {stale}", hosts=[self.head])

    def start_server(self):
        """Launch both instances; ``wait_ready`` starts the proxy once they are up."""
        self.start_prefill()
        self.start_decode()

    def start_prefill(self):
        self.prefill.start_server()

    def start_decode(self):
        self.decode.start_server()

    def is_ready(self):
        return self.prefill.is_ready() and self.decode.is_ready()

    def wait_ready(self):
        self.wait_servers_ready()
        self.start_proxy()

    def wait_servers_ready(self):
        """Wait for the prefill and decode instances to answer, failing early when either dies."""
        roles = (self.prefill, self.decode)
        log.info("waiting %ds for server logs to materialise", self.prefill._precheck_wait)
        time.sleep(self.prefill._precheck_wait)
        for role in roles:
            role._check_early_failure(emit_tail=True)

        warmup = max(role._warmup_wait for role in roles)
        log.info("warmup wait %ds", warmup)
        time.sleep(warmup)
        for role in roles:
            role._check_early_failure(emit_tail=True)

        polls = max(role._server_poll_count for role in roles)
        pending = roles
        for it in range(polls):
            log.info("readiness poll iter=%d/%d", it, polls - 1)
            pending = [role for role in roles if not role.is_ready()]
            if not pending:
                log.info("prefill and decode servers ready (iter=%d)", it)
                break
            for role in roles:
                role._check_early_failure()
            time.sleep(self.prefill._server_poll_wait)
        else:
            waiting = ", ".join(f"{role.role} on {role.hosts[0]}" for role in pending)
            raise RuntimeError(f"vllm disaggregated servers did not become ready before timeout: {waiting}")

    def start_proxy(self):
        """Launch the proxy on the first prefill host and wait until it reports healthy."""
        self._start_proxy()
        self._wait_proxy_healthy()

    def _start_proxy(self):
        encoded = base64.b64encode(proxy_script().encode("utf-8")).decode("ascii")
        args = [
            "python3",
            "-u",
            self.proxy_script_path,
            "--connector",
            self.connector,
            "--port",
            self.port_no,
            "--prefill-url",
            self.prefill_url,
            "--decode-url",
            self.decode_url,
        ]
        if self.connector == MOONCAKE_CONNECTOR:
            args += ["--bootstrap-port", self.bootstrap_port]
        elif self.connector == MORIIO_CONNECTOR:
            args += ["--ping-port", self.ping_port]
        serve_cmd = " ".join(shlex.quote(str(arg)) for arg in args)
        launch = (
            f"echo {shlex.quote(encoded)} | base64 -d > {shlex.quote(self.proxy_script_path)} && "
            f"{{ nohup {serve_cmd} < /dev/null > {shlex.quote(self.proxy_log)} 2>&1 & "
            f"echo $! > {shlex.quote(self.proxy_pid_file)}; }}"
        )
        out = self.orch.exec("bash -c " + shlex.quote(launch), hosts=[self.head], detailed=True)
        for host, result in (out or {}).items():
            if result.get("exit_code", 0) != 0:
                raise RuntimeError(
                    f"vllm disaggregated proxy failed to launch on {host}: {(result.get('output') or '')[-500:]}"
                )

    def _wait_proxy_healthy(self):
        health_url = f"http://127.0.0.1:{self.port_no}/health"
        status_format = "\\n%{http_code}"
        probe = f"curl -s -w {shlex.quote(status_format)} {shlex.quote(health_url)}"
        answer = "no answer"
        for _ in range(self.PROXY_HEALTH_POLLS):
            out = self.orch.exec(probe, hosts=[self.head], print_console=False)
            for text in (out or {}).values():
                body, _sep, code = str(text).strip().rpartition("\n")
                body, code = body.strip(), code.strip()
                answer = f"HTTP {code}: {body}" if body else f"HTTP {code}"
                if code == "200":
                    self._require_own_proxy(body)
                    log.info("disaggregated proxy healthy on %s:%s", self.head, self.port_no)
                    return
            time.sleep(self.PROXY_HEALTH_WAIT_S)
        raise RuntimeError(
            f"vllm disaggregated proxy on {self.head}:{self.port_no} is not healthy "
            f"(last /health answer: {answer}): {self._proxy_log_tail()}"
        )

    def _require_own_proxy(self, body):
        """Fail unless the /health answer came from the proxy this job launched.

        The proxy reports its pid in the answer; ``proxy_pid_file`` holds the pid the launch recorded. When another
        process holds the port, the proxy exits on bind and that process answers instead.
        """
        out = self.orch.exec(f"cat {shlex.quote(self.proxy_pid_file)}", hosts=[self.head], print_console=False)
        expected = " ".join(str(text).strip() for text in (out or {}).values())
        try:
            answered = json.loads(body).get("pid")
        except (ValueError, AttributeError):
            answered = None
        if answered is None or str(answered) != expected:
            raise RuntimeError(
                f"something other than the vllm disaggregated proxy answers /health on {self.head}:{self.port_no} "
                f"(proxy.pid is {expected or 'empty'}, the answer was {body[:500]!r}); is the port in use? "
                f"{self._proxy_log_tail()}"
            )

    def _proxy_log_tail(self):
        tail = self.orch.exec(f"tail -30 {shlex.quote(self.proxy_log)}", hosts=[self.head], print_console=False)
        return " | ".join(str(text).strip()[-500:] for text in (tail or {}).values())

    def _stop_proxy(self):
        pid = shlex.quote(self.proxy_pid_file)
        script = f'if [ -s {pid} ]; then kill "$(cat {pid})" 2>/dev/null; fi; rm -f {pid}; true'
        self.orch.exec("bash -c " + shlex.quote(script), hosts=[self.head])

    def stop_server(self):
        log.info("stopping vllm disaggregated servers")
        self._stop_proxy()
        self.prefill.stop_server()
        self.decode.stop_server()

    def dump_server_log(self):
        self.prefill.dump_server_log()
        self.decode.dump_server_log()
        out = self.orch.exec(f"cat {shlex.quote(self.proxy_log)}", hosts=[self.head], print_console=False)
        for host, text in (out or {}).items():
            for line in (text or "").splitlines():
                log.info("[%s proxy.log] %s", host, line)

    # ---------- client side ----------

    def probe_openai_endpoints(self):
        return self.client.probe_openai_endpoints()

    def run_client(self):
        return self.client.run_client()

    def wait_client_complete(self):
        return self.client.wait_client_complete()

    def dump_client_log(self):
        return self.client.dump_client_log()

    def parse_results(self):
        return self.client.parse_results()
