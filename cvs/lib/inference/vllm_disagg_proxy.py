'''
Copyright 2026 Advanced Micro Devices, Inc.
All rights reserved.

Prefill/decode proxy for vLLM disaggregated serving.

CVS copies this file into the vLLM container and runs it there as a script, so it
imports nothing from CVS. It needs aiohttp, which vLLM installs, and for
MoRIIOConnector also pyzmq and msgpack, which that connector uses itself. Each
completion request runs on the prefill instance, and the decode instance gets the
KV cache over the connector both instances were started with. The two connectors
use the request flow of vLLM's reference proxies:

- MooncakeConnector: the prefill and decode requests go out together. The decode
  request names the prefill instance's bootstrap server and engine ID, which the
  proxy reads from the bootstrap server's ``/query``.
- MoRIIOConnector: both instances register with the proxy over ZMQ. The request ID
  carries both instances' handshake addresses. In WRITE mode the two requests go out
  together; in READ mode the decode request waits for the prefill reply.
- NixlConnector: the decode request waits for the prefill reply and carries the
  ``kv_transfer_params`` it returned, which name the blocks the decode instance pulls.

    python3 vllm_disagg_proxy.py --connector MooncakeConnector --port 8888 \\
        --prefill-url http://prefill-host:8100 --decode-url http://decode-host:8200 \\
        --bootstrap-port 8998
    python3 vllm_disagg_proxy.py --connector MoRIIOConnector --port 8888 \\
        --prefill-url http://prefill-host:8100 --decode-url http://decode-host:8200 \\
        --ping-port 36367
    python3 vllm_disagg_proxy.py --connector NixlConnector --port 8888 \\
        --prefill-url http://prefill-host:8100 --decode-url http://decode-host:8200

``GET /health`` is 200 only while both instances answer (and, for Mooncake, the
bootstrap server answers; for MoRIIO, both instances have registered),
``GET /v1/models`` is answered by the decode instance, and ``GET /metrics`` by the
prefill instance.
'''

import argparse
import asyncio
import itertools
import json
import os
import threading
import uuid
from collections import namedtuple
from pathlib import Path

MOONCAKE = "MooncakeConnector"
MORIIO = "MoRIIOConnector"
NIXL = "NixlConnector"
CONNECTORS = (MOONCAKE, MORIIO, NIXL)
COMPLETION_PATHS = ("/v1/completions", "/v1/chat/completions")
_MAX_REQUEST_BYTES = 256 * 1024 * 1024
# The session has no timeout because completions can run long; a health probe must not wait on a hung instance.
_HEALTH_TIMEOUT_S = 10
MORIIO_TRANSFER_PREFIX = "tx"
_MORIIO_ROLES = {"P": "prefill", "D": "decode"}
_MORIIO_REGISTRATION_KEYS = frozenset({"http_address", "zmq_address", "dp_size", "tp_size", "transfer_mode"})

# The two requests of one client request. decode_body maps the prefill reply (None unless
# needs_reply) to the decode request.
Plan = namedtuple("Plan", "prefill_body prefill_headers decode_body decode_headers needs_reply")


class UpstreamError(Exception):
    """A non-200 answer from an instance, relayed to the client as it came."""

    def __init__(self, status, payload, content_type):
        super().__init__(f"upstream answered {status}")
        self.status = status
        self.payload = payload
        self.content_type = content_type


class Unavailable(Exception):
    """The instances are not all registered yet."""


async def streamable_response(response):
    """``response`` when it is a 200 to stream on; any other status is read, released and raised as UpstreamError."""
    if response.status != 200:
        try:
            payload = await response.read()
        finally:
            response.release()
        raise UpstreamError(response.status, payload, response.content_type)
    return response


async def probe_status(session, url, failures, timeout=_HEALTH_TIMEOUT_S):
    """HTTP status of ``url``, or None when the request raises one of ``failures`` or takes over ``timeout`` seconds."""

    async def get_status():
        async with session.get(url) as upstream:
            return upstream.status

    try:
        return await asyncio.wait_for(get_status(), timeout)
    except (asyncio.TimeoutError, *failures):
        return None


def single_token_request(body):
    """The prefill request: one token, no stream, so the instance only fills the KV cache."""
    request = dict(body)
    request["stream"] = False
    request["max_tokens"] = 1
    if "max_completion_tokens" in request:
        request["max_completion_tokens"] = 1
    # A minimum above the single prefill token would be rejected.
    request.pop("min_tokens", None)
    request.pop("stream_options", None)
    return request


def mooncake_prefill_request(body, transfer_id):
    request = single_token_request(body)
    request["kv_transfer_params"] = {"do_remote_decode": True, "do_remote_prefill": False, "transfer_id": transfer_id}
    return request


def mooncake_decode_request(body, transfer_id, bootstrap_addr, engine_id):
    request = dict(body)
    request["kv_transfer_params"] = {
        "do_remote_decode": False,
        "do_remote_prefill": True,
        "remote_bootstrap_addr": bootstrap_addr,
        "remote_engine_id": engine_id,
        "transfer_id": transfer_id,
    }
    return request


def nixl_prefill_request(body):
    request = single_token_request(body)
    request["kv_transfer_params"] = {
        "do_remote_decode": True,
        "do_remote_prefill": False,
        "remote_engine_id": None,
        "remote_block_ids": None,
        "remote_host": None,
        "remote_port": None,
    }
    return request


def nixl_decode_request(body, prefill_reply):
    """The original request, carrying the ``kv_transfer_params`` the prefill reply returned."""
    reported = (prefill_reply or {}).get("kv_transfer_params")
    # Without them the decode instance would quietly recompute the prompt itself.
    if not reported:
        raise ValueError("the prefill reply carries no kv_transfer_params")
    request = dict(body)
    request["kv_transfer_params"] = reported
    return request


def budget_problem(body):
    """A budget below two cannot be served: the MoRIIO decode leg takes one token off it, leaving zero."""
    field = "max_completion_tokens" if "max_completion_tokens" in body else "max_tokens"
    budget = body.get(field)
    if isinstance(budget, int) and budget < 2:
        return f"{field} must be at least 2 through the disaggregated proxy"
    return None


def moriio_request_id(prefill, decode, unique):
    """The request ID each side parses the peer's handshake address from; ``unique`` is 32 hex digits."""
    return f"___prefill_addr_{prefill['zmq_address']}___decode_addr_{decode['zmq_address']}_{unique}"


def moriio_prefill_request(body, decode, transfer_id):
    request = single_token_request(body)
    request["kv_transfer_params"] = {
        "do_remote_decode": True,
        "do_remote_prefill": False,
        "remote_engine_id": None,
        "remote_block_ids": None,
        "remote_dp_size": decode["dp_size"],
        "remote_tp_size": decode["tp_size"],
        "transfer_id": transfer_id,
    }
    return request


def moriio_decode_request(body, prefill, transfer_id, dp_rank, prefill_reply=None):
    """The decode request; ``prefill_reply`` is given in READ mode, where decode pulls the blocks prefill reports."""
    request = dict(body)
    # The prefill request already produced the first token.
    if "max_completion_tokens" in request:
        request["max_completion_tokens"] -= 1
    elif "max_tokens" in request:
        request["max_tokens"] -= 1
    params = {
        "do_remote_decode": False,
        "do_remote_prefill": True,
        "remote_engine_id": None,
        "remote_block_ids": None,
        "transfer_id": transfer_id,
    }
    if prefill_reply is not None:
        reported = prefill_reply.get("kv_transfer_params")
        if not reported:
            raise ValueError("the prefill reply carries no kv_transfer_params")
        params["remote_engine_id"] = reported["remote_engine_id"]
        params["remote_block_ids"] = reported["remote_block_ids"]
        params["transfer_id"] = reported["transfer_id"]
        if reported.get("tp_size") is not None:
            params["tp_size"] = reported["tp_size"]
    params["remote_dp_size"] = prefill["dp_size"]
    params["remote_tp_size"] = prefill["tp_size"]
    if dp_rank is not None:
        params["remote_dp_rank"] = dp_rank
    request["kv_transfer_params"] = params
    return request


class MoriioRegistry:
    """The prefill and decode instances that have registered with this proxy."""

    def __init__(self):
        self._lock = threading.Lock()
        self._instances = {}

    def register(self, message):
        """Record one instance's registration; False when the message is not a valid one."""
        if not isinstance(message, dict):
            return False
        role = _MORIIO_ROLES.get(message.get("type"))
        if role is None or not _MORIIO_REGISTRATION_KEYS.issubset(message):
            return False
        with self._lock:
            self._instances[role] = {key: message[key] for key in _MORIIO_REGISTRATION_KEYS}
        return True

    def pair(self):
        """The registered (prefill, decode) instances; None for a role not yet registered."""
        with self._lock:
            return self._instances.get("prefill"), self._instances.get("decode")


def start_registration_listener(registry, port):
    """Bind the registration socket, then feed registrations to ``registry`` from a thread.

    Binding happens here so a port that is already taken stops the proxy instead of a thread.
    """
    import msgpack
    import zmq

    socket = zmq.Context().socket(zmq.ROUTER)
    socket.bind(f"tcp://0.0.0.0:{port}")

    def listen():
        while True:
            frames = socket.recv_multipart()
            try:
                registry.register(msgpack.loads(frames[-1]))
            except (msgpack.UnpackException, ValueError) as exc:
                print(f"ignored a malformed registration: {exc}", flush=True)

    threading.Thread(target=listen, daemon=True).start()


def proxy_script():
    """This file's source, for staging into a container."""
    return Path(__file__).read_text(encoding="utf-8")


def build_app(connector, prefill_url, decode_url, bootstrap_port=None, registry=None):
    from aiohttp import ClientError, ClientSession, ClientTimeout, TCPConnector, web

    prefill_url = prefill_url.rstrip("/")
    decode_url = decode_url.rstrip("/")
    bootstrap_addr = None
    if connector == MOONCAKE:
        bootstrap_addr = f"http://{prefill_url.split('://', 1)[-1].rsplit(':', 1)[0]}:{bootstrap_port}"
    engines = {}
    requests_seen = itertools.count()

    async def on_startup(app):
        # The benchmark client bounds the load. aiohttp's default of 100 connections would also cap it, at about
        # 50 requests in flight when both legs are open at once.
        app["session"] = ClientSession(connector=TCPConnector(limit=0), timeout=ClientTimeout(total=None))

    async def on_cleanup(app):
        await app["session"].close()

    def upstream_headers(request, request_id, dp_rank):
        headers = {"X-Request-Id": request_id}
        if request.headers.get("Authorization"):
            headers["Authorization"] = request.headers["Authorization"]
        if dp_rank is not None:
            headers["X-data-parallel-rank"] = str(dp_rank)
        return headers

    def bad_gateway(exc):
        return web.json_response({"error": f"{type(exc).__name__}: {exc}"}, status=502)

    async def mooncake_engines(session):
        """The engine ID of each prefill data-parallel rank, read from the bootstrap server once."""
        if not engines:
            async with session.get(bootstrap_addr + "/query") as upstream:
                upstream.raise_for_status()
                data = json.loads(await upstream.read())
            engines.update({int(rank): entry["engine_id"] for rank, entry in data.items()})
        if not engines:
            raise ValueError(f"the bootstrap server at {bootstrap_addr} reported no prefill engines")
        return engines

    async def mooncake_plan(session, request, body):
        known = await mooncake_engines(session)
        dp_rank = next(requests_seen) % len(known)
        request_id = uuid.uuid4().hex
        transfer_id = f"xfer-{request_id}"
        pinned = dp_rank if len(known) > 1 else None
        return Plan(
            prefill_body=mooncake_prefill_request(body, transfer_id),
            prefill_headers=upstream_headers(request, request_id, pinned),
            decode_body=lambda reply: mooncake_decode_request(body, transfer_id, bootstrap_addr, known[dp_rank]),
            decode_headers=upstream_headers(request, request_id, None),
            needs_reply=False,
        )

    async def moriio_plan(session, request, body):
        prefill, decode = registry.pair()
        if prefill is None or decode is None:
            raise Unavailable("the prefill and decode instances have not both registered with the proxy")
        if prefill["transfer_mode"] != decode["transfer_mode"]:
            raise ValueError(
                f"the instances run different transfer modes: prefill {prefill['transfer_mode']}, "
                f"decode {decode['transfer_mode']}"
            )
        read_mode = prefill["transfer_mode"] == "READ"
        dp_rank = next(requests_seen) % prefill["dp_size"] if prefill["dp_size"] > 1 else None
        request_id = moriio_request_id(prefill, decode, uuid.uuid4().hex)
        transfer_id = f"{MORIIO_TRANSFER_PREFIX}-{uuid.uuid4()}"
        # Both legs run on the same prefill data-parallel rank.
        headers = upstream_headers(request, request_id, dp_rank)
        return Plan(
            prefill_body=moriio_prefill_request(body, decode, transfer_id),
            prefill_headers=headers,
            decode_body=lambda reply: moriio_decode_request(body, prefill, transfer_id, dp_rank, reply),
            decode_headers=headers,
            needs_reply=read_mode,
        )

    async def nixl_plan(session, request, body):
        headers = upstream_headers(request, uuid.uuid4().hex, None)
        return Plan(
            prefill_body=nixl_prefill_request(body),
            prefill_headers=headers,
            decode_body=lambda reply: nixl_decode_request(body, reply),
            decode_headers=headers,
            needs_reply=True,
        )

    make_plan = {MOONCAKE: mooncake_plan, MORIIO: moriio_plan, NIXL: nixl_plan}[connector]

    async def post_json(session, url, body, headers):
        async with session.post(url, json=body, headers=headers) as upstream:
            payload = await upstream.read()
            if upstream.status != 200:
                raise UpstreamError(upstream.status, payload, upstream.content_type)
            return json.loads(payload)

    async def open_decode(session, url, body, headers):
        return await streamable_response(await session.post(url, json=body, headers=headers))

    async def settled(task):
        try:
            await task
        except (UpstreamError, ClientError, ValueError) as exc:
            print(f"prefill request failed after the decode request started: {exc}", flush=True)

    async def completion(request):
        session = request.app["session"]
        try:
            body = await request.json()
        except ValueError as exc:
            return web.json_response({"error": f"request body is not JSON: {exc}"}, status=400)
        problem = budget_problem(body)
        if problem:
            return web.json_response({"error": problem}, status=400)
        try:
            plan = await make_plan(session, request, body)
        except Unavailable as exc:
            return web.json_response({"error": str(exc)}, status=503)
        except (ClientError, KeyError, ValueError) as exc:
            return bad_gateway(exc)

        prefill_task = asyncio.ensure_future(
            post_json(session, prefill_url + request.path, plan.prefill_body, plan.prefill_headers)
        )
        decode_task = None
        try:
            prefill_reply = await prefill_task if plan.needs_reply else None
            decode_task = asyncio.ensure_future(
                open_decode(session, decode_url + request.path, plan.decode_body(prefill_reply), plan.decode_headers)
            )
            # A failed prefill request leaves the decode request waiting for a KV cache that never comes.
            await asyncio.wait({prefill_task, decode_task}, return_when=asyncio.FIRST_COMPLETED)
            if prefill_task.done() and prefill_task.exception() is not None:
                raise prefill_task.exception()
            decoded = await decode_task
        except (UpstreamError, ClientError, KeyError, ValueError) as exc:
            for task in (prefill_task, decode_task):
                if task is not None and not task.done():
                    task.cancel()
            if isinstance(exc, UpstreamError):
                return web.Response(status=exc.status, body=exc.payload, content_type=exc.content_type)
            return bad_gateway(exc)

        try:
            streamed = web.StreamResponse(
                status=decoded.status,
                headers={"Content-Type": decoded.headers.get("Content-Type", "application/json")},
            )
            await streamed.prepare(request)
            async for chunk in decoded.content.iter_any():
                await streamed.write(chunk)
            await streamed.write_eof()
            return streamed
        except ClientError as exc:
            return bad_gateway(exc)
        finally:
            decoded.release()
            await settled(prefill_task)

    def relay(base_url):
        async def handler(request):
            try:
                async with request.app["session"].get(base_url + request.path) as upstream:
                    payload = await upstream.read()
                    return web.Response(status=upstream.status, body=payload, content_type=upstream.content_type)
            except ClientError as exc:
                return bad_gateway(exc)

        return handler

    async def health(request):
        session = request.app["session"]
        states = {}
        for name, base_url in (("prefill", prefill_url), ("decode", decode_url)):
            states[name] = await probe_status(session, base_url + "/health", (ClientError,))
        healthy = all(status == 200 for status in states.values())
        if connector == MOONCAKE:
            try:
                await mooncake_engines(session)
                states["bootstrap"] = True
            except (ClientError, KeyError, ValueError):
                states["bootstrap"] = False
            healthy = healthy and states["bootstrap"]
        elif connector == MORIIO:
            states["registered"] = all(instance is not None for instance in registry.pair())
            healthy = healthy and states["registered"]
        # The pid lets the launcher tell this proxy from another process that holds the port.
        return web.json_response({**states, "pid": os.getpid()}, status=200 if healthy else 503)

    app = web.Application(client_max_size=_MAX_REQUEST_BYTES)
    app.on_startup.append(on_startup)
    app.on_cleanup.append(on_cleanup)
    for path in COMPLETION_PATHS:
        app.router.add_post(path, completion)
    app.router.add_get("/v1/models", relay(decode_url))
    app.router.add_get("/metrics", relay(prefill_url))
    app.router.add_get("/health", health)
    return app


def main():
    parser = argparse.ArgumentParser(description="Proxy completion requests through vLLM prefill and decode instances.")
    parser.add_argument("--connector", required=True, choices=CONNECTORS)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--prefill-url", required=True)
    parser.add_argument("--decode-url", required=True)
    parser.add_argument("--bootstrap-port", type=int, default=8998, help="MooncakeConnector bootstrap server port")
    parser.add_argument("--ping-port", type=int, default=36367, help="MoRIIOConnector registration port")
    args = parser.parse_args()

    registry = None
    if args.connector == MORIIO:
        registry = MoriioRegistry()
        start_registration_listener(registry, args.ping_port)

    from aiohttp import web

    app = build_app(args.connector, args.prefill_url, args.decode_url, args.bootstrap_port, registry)
    web.run_app(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
