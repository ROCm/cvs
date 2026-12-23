'''
Copyright 2025 Advanced Micro Devices, Inc.
All rights reserved. This notice is intended as a precaution against inadvertent publication and does not imply publication or any waiver of confidentiality.
The year included in the foregoing notice is the year of creation of the work.
All code contained here is Property of Advanced Micro Devices, Inc.
'''

import atexit
import asyncio
import concurrent.futures
import errno
import json
import logging
import math
import os
import random
import re
import secrets
import signal
import socket
import tempfile
import threading
import time
from collections import namedtuple
from pathlib import Path

import httpx
import pytest
import uvicorn

from cvs.core.scheduler import get_backend, scheduler_hosts, scheduler_rank
from cvs.core.schedulers.kubernetes import KubernetesBackend

from . import messages
from .http_agent import create_app, stop_processes
from .http_client import ParallelHTTPClient

AGENT_PORT_ENV = "CVS_AGENT_PORT"
NODE_WAIT_ENV = "CVS_NODE_WAIT"
DEFAULT_NODE_WAIT = "30m"
MAX_BACKOFF_SECONDS = 10
# The manifest's startup probe counts the node wait from container start. A worker gives up this much sooner,
# more than one backoff step plus its own start-up, so it exits with its error before the kubelet kills it.
PROBE_MARGIN_SECONDS = 30
POD_IP_ENV = "CVS_K8S_POD_IP"
RESOLV_CONF_PATH = Path("/etc/resolv.conf")
TERMINATION_MESSAGE_PATH = Path("/dev/termination-log")
RANK0_HOST_FILENAME = "rank0.host"
RANK0_PORT_FILENAME = "rank0.port"
RANK0_ALIVE_FILENAME = "rank0.alive"
RANK0_HEARTBEAT_INTERVAL_FILENAME = "rank0.heartbeat_interval"
RANK0_DONE_FILENAME = "rank0.done"
STOP_MARKER_FILENAME = "rank{rank}.stopped"
FAILED_MARKER_FILENAME = "rank{rank}.failed"
PORT_HELD_REASON = "held by another process"
INTERRUPTED_MESSAGE = "Interrupted by SIGTERM"
STARTUP_TIMEOUT_SECONDS = 30
BOOTSTRAP_TIMEOUT_SECONDS = 60
REGISTRATION_TIMEOUT_SECONDS = 60
HEARTBEAT_INTERVAL_SECONDS = 10
POLL_INTERVAL_SECONDS = 1
# The duration grammar the Kubernetes Job manifest writes into CVS_NODE_WAIT.
_DURATION_RE = re.compile(r"^(\d+)([smhd])$")
_DURATION_UNITS = {"s": 1, "m": 60, "h": 3600, "d": 86400}
logger = logging.getLogger(__name__)

# file_wait: seconds a worker waits for rank 0's files; name_wait: seconds rank 0 waits for worker names
# (None: no limit); kubernetes: rank 0 resolves names, checks peers and watches worker markers.
StartupWaits = namedtuple("StartupWaits", ["file_wait", "name_wait", "max_backoff", "kubernetes", "label"])


class SigtermInterrupt(KeyboardInterrupt):
    """Raised in the main thread on SIGTERM; pytest ends a session it interrupts as INTERRUPTED (exit 2)."""

    def __init__(self):
        super().__init__(INTERRUPTED_MESSAGE)


def _agent_port():
    """Port from CVS_AGENT_PORT, or 0 (any free port) when it is unset or blank."""
    value = os.environ.get(AGENT_PORT_ENV, "")
    if not value.strip():
        return 0
    try:
        port = int(value)
    except ValueError:
        port = 0
    if not 0 < port <= 65535:
        raise RuntimeError(f"{AGENT_PORT_ENV} must be a port from 1 to 65535, got {value!r}")
    return port


def _node_wait():
    """CVS_NODE_WAIT as (seconds or None for no limit, its text); unset or blank means 30m."""
    raw = os.environ.get(NODE_WAIT_ENV, "")
    text = raw.strip() or DEFAULT_NODE_WAIT
    if text == "0":
        return None, text
    match = _DURATION_RE.match(text)
    if not match:
        raise RuntimeError(
            f"{NODE_WAIT_ENV} must be a number with a unit s, m, h or d (such as 30m), or 0, got {raw!r}"
        )
    return int(match.group(1)) * _DURATION_UNITS[match.group(2)] or None, text


def _startup_waits():
    """How long startup waits on this scheduler: Kubernetes pods start minutes apart, other schedulers together."""
    if get_backend().name != KubernetesBackend.name:
        return StartupWaits(
            BOOTSTRAP_TIMEOUT_SECONDS, None, POLL_INTERVAL_SECONDS, False, f"{BOOTSTRAP_TIMEOUT_SECONDS}s"
        )
    seconds, text = _node_wait()
    file_wait = None if seconds is None else max(seconds - PROBE_MARGIN_SECONDS, seconds / 2)
    return StartupWaits(file_wait, seconds, MAX_BACKOFF_SECONDS, True, f"{NODE_WAIT_ENV}={text}")


def _backoff_delays(cap):
    """Poll delays doubling from POLL_INTERVAL_SECONDS to cap, each jittered down to the base so pods spread out."""
    bound = POLL_INTERVAL_SECONDS
    while True:
        yield bound if bound <= POLL_INTERVAL_SECONDS else random.uniform(POLL_INTERVAL_SECONDS, bound)  # nosec B311
        bound = min(cap, bound * 2)


def _deadline(seconds):
    return math.inf if seconds is None else time.monotonic() + seconds


def _dns_search_domain():
    """The first search domain in resolv.conf, which Kubernetes writes as <namespace>.svc.<cluster domain>."""
    try:
        lines = RESOLV_CONF_PATH.read_text(encoding="utf-8").splitlines()
    except OSError:
        return None
    for line in lines:
        fields = line.split()
        if len(fields) > 1 and fields[0] == "search":
            return fields[1]
    return None


def _fqdn(host, domain):
    """host under domain with a trailing dot, so the resolver tries no other search domain; host if no domain."""
    return f"{host}.{domain}." if domain else host


def write_termination_message(message):
    """Write why this pod failed where Kubernetes reads it; skipped where the kubelet mounted no such file."""
    if not TERMINATION_MESSAGE_PATH.exists():
        return
    try:
        TERMINATION_MESSAGE_PATH.write_text(message, encoding="utf-8")
    except OSError as e:
        logger.warning("could not write the termination message to %s: %s", TERMINATION_MESSAGE_PATH, e)


def _held_by_another_process(response, run_id):
    """True unless a /v1/health answer is this run's agent: a JSON object carrying this run's ID."""
    try:
        body = response.json()
    except ValueError:
        return True
    return not isinstance(body, dict) or body.get("run_id") != run_id


def _write_file(path, value, mode=0o644):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_path = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(value)
            stream.flush()
            os.fsync(stream.fileno())
        os.chmod(temporary_path, mode)
        os.replace(temporary_path, path)
    except OSError:
        try:
            os.unlink(temporary_path)
        except OSError:
            pass
        raise


def _read_file(path):
    return path.read_text(encoding="utf-8").strip()


def _ask_agents(call, urls, token):
    """Run ParallelHTTPClient's health or shutdown on these agents; return host -> whether it answered."""

    async def ask():
        async with ParallelHTTPClient(urls, token) as client:
            return await getattr(client, call)()

    return asyncio.run(ask())


class ClusterFile:
    """Job-owned cluster JSON: scheduler hosts plus optional --cluster_file metadata."""

    def __init__(self, hosts, layout, cluster=None):
        """Store scheduler hosts, run layout, and optional operator cluster input."""
        self.hosts = hosts
        self.layout = layout
        self.cluster_input = cluster or {}
        self._cluster = None

    def build(self):
        """Build the job-owned cluster config, optionally preserving operator metadata."""
        cluster_input = self.cluster_input
        if not isinstance(cluster_input, dict):
            raise ValueError("managed cluster input must be a JSON object")
        input_nodes = cluster_input.get("node_dict", {})
        if not isinstance(input_nodes, dict):
            raise ValueError("managed cluster node_dict must be an object")
        unknown = sorted(set(input_nodes) - set(self.hosts))
        if unknown:
            raise ValueError(f"cluster file contains nodes outside this scheduler job: {unknown}")
        invalid = [host for host, metadata in input_nodes.items() if not isinstance(metadata, dict)]
        if invalid:
            raise ValueError(f"cluster node metadata must be objects: {invalid}")

        cluster = {
            "orchestrator": "baremetal",
            "username": "{user-id}",
            "priv_key_file": "/home/{user-id}/.ssh/id_rsa",
        }
        cluster.update(
            {key: value for key, value in cluster_input.items() if key not in ("node_dict", "head_node_dict")}
        )
        cluster["node_dict"] = {host: {"vpc_ip": host, **input_nodes.get(host, {})} for host in self.hosts}
        cluster["head_node_dict"] = {"mgmt_ip": self.hosts[0]}
        self._cluster = cluster
        return cluster

    def create(self, snapshot):
        """Build the cluster config, annotate agent ports, and write cluster_agents.json."""
        cluster = self.build()
        by_host = {}
        for info in snapshot.values():
            if info.hostname in by_host:
                raise ValueError(f"duplicate agent hostname: {info.hostname}")
            by_host[info.hostname] = info
        missing = [host for host in self.hosts if host not in by_host]
        if missing:
            raise ValueError(f"agents did not register for scheduler hosts: {missing}")

        output = dict(cluster)
        output["node_dict"] = {
            host: {**cluster["node_dict"][host], "agent_port": by_host[host].port} for host in self.hosts
        }
        output["agent_token_file"] = str(self.layout.agent_dir / messages.AUTH_TOKEN_FILENAME)
        destination = self.layout.run_dir / "cluster_agents.json"
        fd, temporary = tempfile.mkstemp(prefix=f".{destination.name}.", dir=destination.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                json.dump(output, stream, indent=2)
                stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, destination)
        except OSError:
            try:
                os.unlink(temporary)
            except OSError:
                pass
            raise
        return str(destination)


class Heartbeat:
    """Touch rank0.alive on an interval so workers can tell rank 0 is still running."""

    def __init__(self, agent_dir, interval):
        """Bind the alive file directory and pulse interval."""
        self._agent_dir = agent_dir
        self._interval = interval
        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        """Write the first pulse, then keep pulsing on a background thread."""
        self.alive()
        self._thread.start()

    def stop(self):
        """Stop the background thread and wait for it to exit."""
        self._stop_event.set()
        self._thread.join(timeout=self._interval + 1)

    def alive(self):
        """Update rank0.alive's mtime (the worker liveness signal)."""
        (self._agent_dir / RANK0_ALIVE_FILENAME).touch()

    def _run(self):
        """Loop until stop(): wait one interval, then call alive()."""
        while not self._stop_event.wait(self._interval):
            self.alive()


class HttpAgentServer:
    """Run the HTTP agent application in the background for one scheduler rank."""

    def __init__(self, agent_dir, rank, world_size, host=None, run_id=None, port=0):
        """Bind port (0 for any free port) and build the FastAPI app for this rank."""
        self.host = host or get_backend().node_name() or socket.gethostname()
        self._socket = socket.socket()
        self._socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            self._socket.bind(("0.0.0.0", port))
        except OSError as e:
            self._socket.close()
            raise RuntimeError(f"cannot bind the agent to port {port} on {self.host}: {e}") from e
        self._socket.listen(2048)
        self.port = self._socket.getsockname()[1]
        self._app = create_app(
            agent_dir,
            rank,
            world_size,
            own_hostname=self.host if rank == 0 else None,
            own_port=self.port if rank == 0 else None,
            run_id=run_id,
        )
        self.stop_requested = self._app.state.stop_requested
        self._server = uvicorn.Server(uvicorn.Config(self._app, log_level="warning"))
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._event_loop = None

    def _run(self):
        """Thread entry: run the asyncio uvicorn server."""
        asyncio.run(self._serve())

    async def _serve(self):
        """Serve on the pre-bound socket and capture the event loop."""
        self._event_loop = asyncio.get_running_loop()
        await self._server.serve(sockets=[self._socket])

    def start(self):
        """Start uvicorn on a background thread."""
        self._thread.start()

    def wait_until_ready(self, timeout):
        """Block until the server is accepting connections; return the bound port."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self._server.started and self._event_loop is not None:
                return self.port
            if not self._thread.is_alive():
                raise RuntimeError("HTTP agent stopped before becoming ready")
            time.sleep(0.01)
        raise TimeoutError("HTTP agent did not become ready")

    def wait_for_registrations(self, timeout):
        """Block until every rank has registered (rank 0's in-process registry)."""
        future = asyncio.run_coroutine_threadsafe(self._app.state.registry.wait_until_ready(timeout), self._event_loop)
        return future.result(timeout=timeout + 1)

    def registered_agents(self):
        """Return the current rank → hostname/port map, even if incomplete."""
        return self._app.state.registry.snapshot()

    def failed_registrations(self):
        """Return the ranks whose agent reported it could not start (rank 0's in-process registry)."""
        return self._app.state.registry.failures()

    def stop(self):
        """Stop every process the agent still runs, then ask uvicorn to exit and join its thread."""
        try:
            if self._event_loop is not None and self._thread.is_alive():
                future = asyncio.run_coroutine_threadsafe(
                    stop_processes(self._app.state.process_registry), self._event_loop
                )
                future.result(timeout=messages.TERMINATE_GRACE_PERIOD_SECONDS + 5)
        except (concurrent.futures.TimeoutError, RuntimeError, OSError) as e:
            logger.warning("could not stop every agent process: %s", e or "timed out")
        finally:
            self._server.should_exit = True
            if self._thread.is_alive():
                self._thread.join(timeout=5)
            else:
                self._socket.close()


def _failure_message(failure):
    if failure.reason == PORT_HELD_REASON:
        return f"port {failure.port} on node {failure.hostname} is {PORT_HELD_REASON}"
    return f"agent on node {failure.hostname} could not start on port {failure.port}: {failure.reason}"


class Rank0Runner:
    """Rank 0: HTTP agent, rendezvous files, heartbeat, and cluster_agents.json."""

    def __init__(self, layout, host, hosts, cluster=None, port=0):
        """Store this job's layout, this node's host and agent port, and the scheduler host list."""
        self._layout = layout
        self._port = port
        self._host = host
        self._hosts = hosts
        self._world_size = len(hosts)
        self._cluster_input = cluster or {}
        self._waits = _startup_waits()
        self._http_agent = None
        self._heartbeat = None
        self._stopped = False

    def start(self):
        """Clear leftover markers, mint the token, serve HTTP, and publish rendezvous."""
        agent_dir = self._layout.agent_dir
        self.clear()
        self.create_auth_token()
        try:
            self._http_agent = HttpAgentServer(
                agent_dir, 0, self._world_size, host=self._host, run_id=self._layout.run_id, port=self._port
            )
            self._http_agent.start()
            port = self._http_agent.wait_until_ready(STARTUP_TIMEOUT_SECONDS)
            self.publish(self._rendezvous_host(), port, HEARTBEAT_INTERVAL_SECONDS)
            self._heartbeat = Heartbeat(agent_dir, HEARTBEAT_INTERVAL_SECONDS)
            self._heartbeat.start()
            atexit.register(self.stop)
        except Exception:
            self._mark_done()
            if self._http_agent is not None:
                self._http_agent.stop()
            raise

    def _rendezvous_host(self):
        """The address workers reach rank 0 at: on Kubernetes its pod IP, since its pod name resolves only once ready."""
        if self._waits.kubernetes and os.environ.get(POD_IP_ENV):
            return os.environ[POD_IP_ENV]
        return self._http_agent.host

    def wait(self):
        """Wait for worker names (Kubernetes), then registrations, and write cluster_agents.json; return its path.

        The registration timeout starts only once every worker name resolves.
        """
        if self._waits.kubernetes:
            self._wait_for_names()
        try:
            registered = self._http_agent.wait_for_registrations(REGISTRATION_TIMEOUT_SECONDS)
        except (TimeoutError, asyncio.TimeoutError):
            registered = self._http_agent.registered_agents()
        self._raise_on_failed_registration()
        if self._waits.kubernetes:
            self._check_peers(registered)
        cluster_file = ClusterFile(self._hosts, self._layout, self._cluster_input)
        return cluster_file.create(registered)

    def _wait_for_names(self):
        """Resolve every worker's pod name, within the node wait; a pod's name resolves once it is ready.

        A worker that ended first, and so will never be ready, ends the wait with its reason.
        """
        domain = _dns_search_domain()
        pending = {rank: _fqdn(host, domain) for rank, host in enumerate(self._hosts) if rank}
        deadline = _deadline(self._waits.name_wait)
        delays = _backoff_delays(self._waits.max_backoff)
        while True:
            for rank, name in list(pending.items()):
                try:
                    socket.getaddrinfo(name, None)
                except OSError:
                    continue
                del pending[rank]
            self._raise_on_failed_registration()
            self._raise_on_ended_workers(pending)
            if not pending:
                return
            if time.monotonic() >= deadline:
                hosts = sorted(self._hosts[rank] for rank in pending)
                raise TimeoutError(f"worker pods did not resolve within {self._waits.label}: {hosts}")
            time.sleep(next(delays))

    def _raise_on_ended_workers(self, ranks):
        """End the run if any of these ranks left a failed or stopped marker."""
        agent_dir = self._layout.agent_dir
        for rank in sorted(ranks):
            host = self._hosts[rank]
            try:
                reason = _read_file(agent_dir / FAILED_MARKER_FILENAME.format(rank=rank))
            except OSError:
                reason = None
            if reason is not None:
                raise RuntimeError(f"agent on node {host} could not start: {reason}")
            if (agent_dir / STOP_MARKER_FILENAME.format(rank=rank)).exists():
                raise RuntimeError(f"node {host} was stopped before its agent started")

    def _raise_on_failed_registration(self):
        """End the run if any worker reported that its agent could not start."""
        failures = sorted(self._http_agent.failed_registrations().items())
        if failures:
            raise RuntimeError("; ".join(_failure_message(failure) for _rank, failure in failures))

    def _check_peers(self, registered):
        """Ask each worker's agent for this run's ID: a 401 or another ID means another process holds its port."""
        token = _read_file(self._layout.agent_dir / messages.AUTH_TOKEN_FILENAME)
        headers = {messages.AUTH_HEADER: f"{messages.AUTH_SCHEME} {token}"}
        with httpx.Client(headers=headers, timeout=STARTUP_TIMEOUT_SECONDS) as client:
            for rank, agent in sorted(registered.items()):
                if rank == 0:
                    continue
                try:
                    response = client.get(f"http://{agent.hostname}:{agent.port}{messages.HEALTH_PATH}")
                except httpx.HTTPError as e:
                    raise RuntimeError(f"agent on node {agent.hostname} port {agent.port} did not answer: {e}") from e
                if _held_by_another_process(response, self._layout.run_id):
                    raise RuntimeError(f"port {agent.port} on node {agent.hostname} is held by another process")

    @property
    def stopping(self):
        """True once stop() has begun."""
        return self._stopped

    def stop(self, ask_workers=True):
        """Ask the workers to stop (unless ask_workers is False), write rank0.done, then stop the heartbeat and HTTP.

        rank0.done comes before the heartbeat stops, so a worker that finds the heartbeat stale
        and cannot reach rank 0 already finds rank0.done when it lists the folder.
        """
        if self._stopped:
            return
        self._stopped = True
        try:
            if ask_workers:
                self._shutdown_workers()
        finally:
            self._mark_done()
            if self._heartbeat is not None:
                self._heartbeat.stop()
            if self._http_agent is not None:
                self._http_agent.stop()

    def _shutdown_workers(self):
        """Post /v1/shutdown to every registered worker, best effort: a worker that misses it ends on rank0.done."""
        if self._http_agent is None:
            return
        urls = {
            agent.hostname: f"http://{agent.hostname}:{agent.port}"
            for rank, agent in self._http_agent.registered_agents().items()
            if rank
        }
        try:
            token = _read_file(self._layout.agent_dir / messages.AUTH_TOKEN_FILENAME)
        except OSError as e:
            logger.warning("could not ask the workers to stop: %s", e)
            return
        missed = sorted(host for host, answered in _ask_agents("shutdown", urls, token).items() if not answered)
        if missed:
            logger.warning("workers did not answer the shutdown request: %s", ", ".join(missed))

    def clear(self):
        """Remove leftover rank-0 and stop marker files from a previous run or step."""
        agent_dir = self._layout.agent_dir
        for filename in (
            messages.AUTH_TOKEN_FILENAME,
            RANK0_HOST_FILENAME,
            RANK0_PORT_FILENAME,
            RANK0_ALIVE_FILENAME,
            RANK0_HEARTBEAT_INTERVAL_FILENAME,
            RANK0_DONE_FILENAME,
        ):
            (agent_dir / filename).unlink(missing_ok=True)
        for pattern in (STOP_MARKER_FILENAME, FAILED_MARKER_FILENAME):
            for marker in agent_dir.glob(pattern.format(rank="*")):
                marker.unlink(missing_ok=True)

    def create_auth_token(self):
        """Write a new bearer token for workers and the orchestrator."""
        _write_file(
            self._layout.agent_dir / messages.AUTH_TOKEN_FILENAME,
            f"{secrets.token_hex(32)}\n",
            mode=0o600,
        )

    def publish(self, host, port, heartbeat_interval):
        """Write rank0.host, rank0.port, and the heartbeat interval for workers."""
        agent_dir = self._layout.agent_dir
        _write_file(agent_dir / RANK0_HOST_FILENAME, f"{host}\n")
        _write_file(agent_dir / RANK0_HEARTBEAT_INTERVAL_FILENAME, f"{heartbeat_interval}\n")
        _write_file(agent_dir / RANK0_PORT_FILENAME, f"{port}\n")

    def _mark_done(self):
        """Write rank0.done so workers exit the watch loop."""
        _write_file(self._layout.agent_dir / RANK0_DONE_FILENAME, "\n")


class WorkerRunner:
    """Non-zero rank: find rank 0, serve HTTP, register, and watch rank 0's heartbeat."""

    def __init__(self, layout, rank, world_size, host, port=0):
        """Store this rank's layout, scheduler rank, world size, hostname, and agent port."""
        self._layout = layout
        self._port = port
        self._rank = rank
        self._world_size = world_size
        self._host = host
        self._waits = _startup_waits()
        self._http_agent = None
        self._stopping = False

    @property
    def stopping(self):
        """True once start() has begun stopping the HTTP agent."""
        return self._stopping

    def start(self):
        """Rendezvous, start this rank's HTTP agent, register, then watch rank 0.

        Returns 0 if rank 0 finished, /v1/shutdown asked this agent to exit, or SIGTERM
        stopped it (after writing this rank's stop marker); 1 if rank 0 stopped answering without
        writing rank0.done.
        """
        try:
            return self._serve()
        except SigtermInterrupt:
            self._write_stop_marker()
            return 0
        except Exception as e:
            if self._waits.kubernetes:
                self._write_failed_marker(e)
            raise
        finally:
            self._stopping = True
            if self._http_agent is not None:
                self._http_agent.stop()

    def _serve(self):
        """Rendezvous, start and register this rank's HTTP agent, and return the watch result."""
        rank0_host, rank0_port, heartbeat_interval, token = self._rendezvous(self._waits.file_wait)
        endpoint = f"http://{rank0_host}:{rank0_port}"
        try:
            self._http_agent = HttpAgentServer(
                self._layout.agent_dir,
                self._rank,
                self._world_size,
                host=self._host,
                run_id=self._layout.run_id,
                port=self._port,
            )
        except RuntimeError as e:
            self._report_failure(endpoint, token, e)
            raise
        self._http_agent.start()
        port = self._http_agent.wait_until_ready(STARTUP_TIMEOUT_SECONDS)
        try:
            self._register(endpoint, token, port)
        except httpx.HTTPStatusError as e:
            raise RuntimeError(
                f"rank 0 at {endpoint} refused the registration of node {self._host}: HTTP {e.response.status_code}"
            ) from e
        return self._watch(heartbeat_interval, endpoint, token)

    def _report_failure(self, endpoint, token, error):
        """Tell rank 0 this rank's agent cannot start, so it ends the run instead of waiting for it."""
        if not self._port:
            return  # a registration needs a port, and a free-port bind that failed has none
        cause = error.__cause__
        held = isinstance(cause, OSError) and cause.errno == errno.EADDRINUSE
        reason = PORT_HELD_REASON if held else str(cause or error)
        try:
            self._register(endpoint, token, self._port, status=messages.RegisterStatus.FAILED, reason=reason)
        except (TimeoutError, httpx.HTTPError) as e:
            logger.warning("could not report the agent failure to rank 0: %s", e)

    def _write_failed_marker(self, error):
        """Record why this rank's startup failed, so rank 0 stops waiting for its name to resolve."""
        path = self._layout.agent_dir / FAILED_MARKER_FILENAME.format(rank=self._rank)
        try:
            _write_file(path, f"{error}\n")
        except OSError as e:
            logger.warning("could not write failed marker %s: %s", path, e)

    def _write_stop_marker(self):
        """Record that the scheduler stopped this rank; the workspace may already be gone."""
        path = self._layout.agent_dir / STOP_MARKER_FILENAME.format(rank=self._rank)
        try:
            _write_file(path, "\n")
        except OSError as e:
            logger.warning("could not write stop marker %s: %s", path, e)

    def wait(self):
        """Not used on workers; rank 0 writes the cluster file."""
        raise RuntimeError("wait() is only valid on rank 0")

    def stop(self):
        """No-op: start() already stopped the HTTP server."""
        return

    def _rendezvous(self, timeout):
        """Poll until rank 0's host, port, interval, and token files exist; timeout None waits without limit.

        On Kubernetes, where workers can start after rank 0 has ended, rank0.done ends the wait.
        """
        agent_dir = self._layout.agent_dir
        deadline = _deadline(timeout)
        delays = _backoff_delays(self._waits.max_backoff)
        while time.monotonic() < deadline:
            if self._waits.kubernetes and (agent_dir / RANK0_DONE_FILENAME).exists():
                raise RuntimeError(f"rank 0 ended before node {self._host} found it")
            try:
                host, port, heartbeat_interval = self._read_rendezvous()
                return host, port, heartbeat_interval, _read_file(agent_dir / messages.AUTH_TOKEN_FILENAME)
            except (OSError, ValueError):
                time.sleep(next(delays))
        raise TimeoutError(f"rank-0 rendezvous did not appear within {self._waits.label}")

    def _read_rendezvous(self):
        """Parse rank0.host, rank0.port, and the heartbeat interval once."""
        agent_dir = self._layout.agent_dir
        host = _read_file(agent_dir / RANK0_HOST_FILENAME)
        port = int(_read_file(agent_dir / RANK0_PORT_FILENAME))
        heartbeat_interval = float(_read_file(agent_dir / RANK0_HEARTBEAT_INTERVAL_FILENAME))
        if not host or not 0 < port <= 65535 or heartbeat_interval <= 0:
            raise ValueError("invalid rank-0 rendezvous")
        return host, port, heartbeat_interval

    def _register(self, endpoint, token, port, status=messages.RegisterStatus.OK, reason=None):
        """POST this rank's hostname, port and status to rank 0, retrying transport and 5xx."""
        request = messages.RegisterRequest(
            rank=self._rank, hostname=self._host, port=port, status=status, reason=reason
        )
        deadline = time.monotonic() + REGISTRATION_TIMEOUT_SECONDS
        headers = {messages.AUTH_HEADER: f"{messages.AUTH_SCHEME} {token}"}
        with httpx.Client(headers=headers) as client:
            while (remaining := deadline - time.monotonic()) > 0:
                try:
                    response = client.post(
                        f"{endpoint}{messages.REGISTER_PATH}",
                        json=request.model_dump(),
                        timeout=min(STARTUP_TIMEOUT_SECONDS, remaining),
                    )
                    response.raise_for_status()
                    return
                except httpx.HTTPStatusError as exc:
                    if exc.response.status_code < 500:
                        raise
                except httpx.TransportError:
                    pass
                time.sleep(min(POLL_INTERVAL_SECONDS, max(0, deadline - time.monotonic())))
        raise TimeoutError("could not register with rank-0 HTTP agent")

    def _watch(self, heartbeat_interval, endpoint, token):
        """Block until rank0.done appears, /v1/shutdown is called, or rank 0 stops answering.

        A shared-filesystem client can cache rank0.alive's mtime and a missing rank0.done, so a stale
        heartbeat is only the cue to ask rank 0; if it answers, keep watching. Ask before listing the
        folder: a listing taken first can predate rank0.done while rank 0 has stopped answering since.
        """
        agent_dir = self._layout.agent_dir
        last_progress = time.monotonic()
        last_mtime_ns = None
        while True:
            if (agent_dir / RANK0_DONE_FILENAME).exists() or self._http_agent.stop_requested.is_set():
                return 0
            try:
                mtime_ns = (agent_dir / RANK0_ALIVE_FILENAME).stat().st_mtime_ns
            except OSError:
                mtime_ns = None
            if mtime_ns is not None and mtime_ns != last_mtime_ns:
                last_mtime_ns = mtime_ns
                last_progress = time.monotonic()
            if time.monotonic() - last_progress >= 3 * heartbeat_interval:
                if not _ask_agents("health", {"rank0": endpoint}, token)["rank0"]:
                    return 0 if self._listing_shows_done() else 1
                last_progress = time.monotonic()
            time.sleep(POLL_INTERVAL_SECONDS)

    def _listing_shows_done(self):
        """List the agent folder for rank0.done; an NFS client checks a listed folder with the server unless mounted nocto."""
        try:
            return RANK0_DONE_FILENAME in os.listdir(self._layout.agent_dir)
        except OSError:
            return False


class AgentRunner:
    """Start HTTP agents for a scheduler-managed CVS run; rank 0 writes the cluster file."""

    def __init__(self, layout, cluster_file=None):
        """Read scheduler rank/hosts and CVS_AGENT_PORT, and construct Rank0Runner or WorkerRunner."""
        port = _agent_port()
        self._rank, world_size = scheduler_rank()
        hosts = scheduler_hosts()
        if len(hosts) != world_size:
            raise RuntimeError(
                f"managed CVS requires one task per node: scheduler expanded {len(hosts)} hosts "
                f"but the job's world size is {world_size}"
            )
        host = hosts[self._rank]
        if self._rank == 0:
            self._role = Rank0Runner(layout, host, hosts, self._load_cluster_file(cluster_file), port=port)
        else:
            self._role = WorkerRunner(layout, self._rank, world_size, host, port=port)
        self.sigterm_received = False

    def _load_cluster_file(self, cluster_file):
        """Load optional --cluster_file JSON; empty object when the path is omitted."""
        if not cluster_file:
            return {}
        try:
            with open(cluster_file, "r", encoding="utf-8") as stream:
                return json.load(stream)
        except OSError as e:
            raise RuntimeError(str(e)) from e

    @property
    def is_rank0(self):
        """True if this process is scheduler rank 0."""
        return self._rank == 0

    def start(self):
        """Install the SIGTERM handler, then start this rank's role (HTTP + rendezvous, or worker register/watch).

        Must run on the main thread: only it can install signal handlers.
        """
        signal.signal(signal.SIGTERM, self._on_sigterm)
        return self._role.start()

    def _on_sigterm(self, _signum, _frame):
        """Interrupt the main thread on the first SIGTERM, unless the role is already stopping."""
        first = not self.sigterm_received
        self.sigterm_received = True
        if first and not self._role.stopping:
            raise SigtermInterrupt()

    def wait(self):
        """Rank 0: wait for registrations and return the cluster file path."""
        return self._role.wait()

    def stop(self):
        """Rank 0: ask the workers to stop, write rank0.done, stop heartbeat and HTTP; worker: no-op.

        After SIGTERM rank 0 does not ask: the scheduler signals every rank, so each worker is already
        stopping, and waiting on their answers could outlast the scheduler's grace before SIGKILL.
        """
        if self.is_rank0:
            return self._role.stop(ask_workers=not self.sigterm_received)
        return self._role.stop()


class InterruptMarker:
    """pytest plugin for managed rank 0: marks the HTML report and the log when SIGTERM ended the run."""

    def __init__(self, runner):
        """Read runner.sigterm_received when pytest reports."""
        self._runner = runner

    @pytest.hookimpl(optionalhook=True)
    def pytest_html_results_summary(self, prefix):
        """Add the interrupted line to the HTML report's summary."""
        if self._runner.sigterm_received:
            prefix.append(f"<p>{INTERRUPTED_MESSAGE}</p>")

    def pytest_sessionfinish(self):
        """Log the interrupted line while pytest's log file still captures."""
        if self._runner.sigterm_received:
            logger.error(INTERRUPTED_MESSAGE)
