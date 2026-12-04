'''
Copyright 2026 Advanced Micro Devices, Inc.
All rights reserved.

Prefill/decode proxy for vLLM disaggregated serving.

CVS copies this file into the vLLM container and runs it there as a script, so it
imports nothing from CVS and needs only aiohttp, which vLLM installs. For each
completion request it runs the prompt on the prefill instance with a single
output token, then sends the original request to the decode instance together with
the ``kv_transfer_params`` the prefill instance returned. The decode instance pulls
the KV cache from the prefill instance and streams the answer back.

    python3 vllm_disagg_proxy.py --port 8888 \\
        --prefill-url http://prefill-host:8100 --decode-url http://decode-host:8200

``GET /health`` is 200 only while both instances answer, ``GET /v1/models`` is
answered by the decode instance, and ``GET /metrics`` by the prefill instance.
'''

import argparse
import json
import uuid
from pathlib import Path

COMPLETION_PATHS = ("/v1/completions", "/v1/chat/completions")
_MAX_REQUEST_BYTES = 256 * 1024 * 1024


def prefill_request(body):
    """The request the prefill instance runs: one token, no stream, KV parked for a remote decode."""
    request = dict(body)
    request["kv_transfer_params"] = {
        "do_remote_decode": True,
        "do_remote_prefill": False,
        "remote_engine_id": None,
        "remote_block_ids": None,
        "remote_host": None,
        "remote_port": None,
    }
    request["stream"] = False
    request["max_tokens"] = 1
    if "max_completion_tokens" in request:
        request["max_completion_tokens"] = 1
    # A minimum above the single prefill token would be rejected.
    request.pop("min_tokens", None)
    request.pop("stream_options", None)
    return request


def decode_request(body, prefill_response):
    """The original request, carrying the KV transfer parameters from the prefill response."""
    request = dict(body)
    params = (prefill_response or {}).get("kv_transfer_params")
    if params:
        request["kv_transfer_params"] = params
    return request


def proxy_script():
    """This file's source, for staging into a container."""
    return Path(__file__).read_text(encoding="utf-8")


def build_app(prefill_url, decode_url):
    from aiohttp import ClientError, ClientSession, ClientTimeout, web

    prefill_url = prefill_url.rstrip("/")
    decode_url = decode_url.rstrip("/")

    async def on_startup(app):
        app["session"] = ClientSession(timeout=ClientTimeout(total=None))

    async def on_cleanup(app):
        await app["session"].close()

    def forwarded_headers(request):
        headers = {"X-Request-Id": request.headers.get("X-Request-Id") or str(uuid.uuid4())}
        if request.headers.get("Authorization"):
            headers["Authorization"] = request.headers["Authorization"]
        return headers

    def bad_gateway(exc):
        return web.json_response({"error": f"{type(exc).__name__}: {exc}"}, status=502)

    async def completion(request):
        session = request.app["session"]
        try:
            body = await request.json()
        except ValueError as exc:
            return web.json_response({"error": f"request body is not JSON: {exc}"}, status=400)
        headers = forwarded_headers(request)
        try:
            async with session.post(
                prefill_url + request.path, json=prefill_request(body), headers=headers
            ) as prefilled:
                payload = await prefilled.read()
                if prefilled.status != 200:
                    return web.Response(status=prefilled.status, body=payload, content_type=prefilled.content_type)
            async with session.post(
                decode_url + request.path,
                json=decode_request(body, json.loads(payload)),
                headers=headers,
            ) as decoded:
                reply = web.StreamResponse(
                    status=decoded.status,
                    headers={"Content-Type": decoded.headers.get("Content-Type", "application/json")},
                )
                await reply.prepare(request)
                async for chunk in decoded.content.iter_any():
                    await reply.write(chunk)
                await reply.write_eof()
                return reply
        except (ClientError, ValueError) as exc:
            return bad_gateway(exc)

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
            try:
                async with session.get(base_url + "/health") as upstream:
                    states[name] = upstream.status
            except ClientError:
                states[name] = None
        healthy = all(status == 200 for status in states.values())
        return web.json_response(states, status=200 if healthy else 503)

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
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--prefill-url", required=True)
    parser.add_argument("--decode-url", required=True)
    args = parser.parse_args()

    from aiohttp import web

    web.run_app(build_app(args.prefill_url, args.decode_url), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
