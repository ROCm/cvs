import asyncio
import os
import unittest
from collections import namedtuple

try:
    import aiohttp
    from aiohttp import test_utils, web
except ImportError:
    # aiohttp comes with the vLLM image the proxy runs in, so CVS does not depend on it; the proxy app is driven
    # for real wherever it is installed (pip install aiohttp) and skipped elsewhere.
    raise unittest.SkipTest("aiohttp is not installed") from None

from cvs.lib.inference import vllm_disagg_proxy

MOONCAKE = vllm_disagg_proxy.MOONCAKE
NIXL = vllm_disagg_proxy.NIXL
MORIIO = vllm_disagg_proxy.MORIIO

PREFILL = {
    "zmq_address": "host:10.0.0.1,handshake:6301,notify:61005",
    "http_address": "10.0.0.1:8100",
    "dp_size": 1,
    "tp_size": 8,
}
DECODE = {
    "zmq_address": "host:10.0.0.2,handshake:6301,notify:61005",
    "http_address": "10.0.0.2:8200",
    "dp_size": 1,
    "tp_size": 4,
}
# Above the 100 connections aiohttp allows a session by default, and below the listen backlog of 128.
MORE_THAN_THE_DEFAULT_POOL = 120

Received = namedtuple("Received", "path headers body")


class FakeInstance:
    """A vLLM instance double: it records the completion requests it gets and answers them with ``respond``."""

    def __init__(self, name, respond=None):
        self.name = name
        self.requests = []
        self.health_status = 200
        self.release = asyncio.Event()
        self.respond = respond or json_reply({})
        self.app = web.Application()
        for path in vllm_disagg_proxy.COMPLETION_PATHS:
            self.app.router.add_post(path, self._completion)
        self.app.router.add_get("/health", self._health)
        self.app.router.add_get("/v1/models", self._models)
        self.app.router.add_get("/metrics", self._metrics)

    async def _completion(self, request):
        body = await request.json()
        self.requests.append(Received(request.path, request.headers.copy(), body))
        return await self.respond(request, body)

    async def _health(self, request):
        return web.Response(status=self.health_status)

    async def _models(self, request):
        return web.json_response({"served_by": self.name})

    async def _metrics(self, request):
        return web.Response(text=f"{self.name} metrics")

    async def hang(self, request, body):
        """Answer only once the test is over, like a decode instance waiting for a KV cache that never comes."""
        await self.release.wait()
        return web.json_response({})


class FakeBootstrap:
    """A Mooncake bootstrap server double: ``/query`` lists the engine ID of each prefill data-parallel rank."""

    def __init__(self, engine_ids, status=200):
        self.status = status
        self._engines = {str(rank): {"engine_id": engine_id} for rank, engine_id in enumerate(engine_ids)}
        self.app = web.Application()
        self.app.router.add_get("/query", self._query)

    async def _query(self, request):
        return web.json_response(self._engines, status=self.status)


def json_reply(payload, status=200):
    async def respond(request, body):
        return web.json_response(payload, status=status)

    return respond


def streamed_reply(chunks):
    async def respond(request, body):
        response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await response.prepare(request)
        for chunk in chunks:
            await response.write(chunk)
        await response.write_eof()
        return response

    return respond


class Handoffs:
    """The KV cache handoff: a decode instance answers a request only once its prefill request has arrived."""

    def __init__(self):
        self._arrived = {}

    def _event(self, body):
        return self._arrived.setdefault(body["kv_transfer_params"]["transfer_id"], asyncio.Event())

    def prefill(self, reply, delay=0):
        async def respond(request, body):
            if delay:
                await asyncio.sleep(delay)
            self._event(body).set()
            return web.json_response(reply)

        return respond

    def decode(self, reply):
        async def respond(request, body):
            await self._event(body).wait()
            return web.json_response(reply)

        return respond


def registry_with(prefill_mode="WRITE", decode_mode="WRITE"):
    registry = vllm_disagg_proxy.MoriioRegistry()
    registry.register({"type": "P", **PREFILL, "transfer_mode": prefill_mode})
    registry.register({"type": "D", **DECODE, "transfer_mode": decode_mode})
    return registry


class ProxyCase(unittest.IsolatedAsyncioTestCase):
    async def start(self, connector, prefill, decode, registry=None, bootstrap=None):
        """Serve both instances and a proxy in front of them; return the client of the proxy."""
        urls = []
        for instance in (prefill, decode):
            server = test_utils.TestServer(instance.app)
            await server.start_server()
            self.addAsyncCleanup(server.close)
            urls.append(str(server.make_url("")))
        bootstrap_port = None
        if bootstrap is not None:
            # The proxy looks for the bootstrap server on the prefill host, which is this machine.
            bootstrap_server = test_utils.TestServer(bootstrap.app)
            await bootstrap_server.start_server()
            self.addAsyncCleanup(bootstrap_server.close)
            bootstrap_port = bootstrap_server.port
        app = vllm_disagg_proxy.build_app(connector, *urls, bootstrap_port=bootstrap_port, registry=registry)
        client = test_utils.TestClient(test_utils.TestServer(app), connector=aiohttp.TCPConnector(limit=0))
        await client.start_server()
        self.addAsyncCleanup(client.close)
        # Cleanups run last-in first-out: hung instances answer before their servers are closed.
        for instance in (prefill, decode):
            self.addCleanup(instance.release.set)
        return client

    async def complete(self, client, body, headers=None, path="/v1/completions"):
        async with client.post(path, json=body, headers=headers) as response:
            return response.status, response.content_type, await response.read()


class TestNixlFlow(ProxyCase):
    async def test_prefill_fills_the_cache_then_decode_streams_the_answer(self):
        reported = {
            "remote_engine_id": "engine-0",
            "remote_block_ids": [[1, 2]],
            "remote_host": "h",
            "remote_port": 5600,
        }
        prefill = FakeInstance("prefill", json_reply({"kv_transfer_params": reported}))
        decode = FakeInstance("decode", streamed_reply([b"data: a\n\n", b"data: b\n\n"]))
        client = await self.start(NIXL, prefill, decode)

        status, content_type, payload = await self.complete(
            client,
            {"model": "m", "prompt": "hi", "max_tokens": 16, "stream": True},
            headers={"Authorization": "Bearer secret"},
        )

        self.assertEqual((status, content_type, payload), (200, "text/event-stream", b"data: a\n\ndata: b\n\n"))
        (to_prefill,), (to_decode,) = prefill.requests, decode.requests
        self.assertEqual((to_prefill.body["max_tokens"], to_prefill.body["stream"]), (1, False))
        self.assertTrue(to_prefill.body["kv_transfer_params"]["do_remote_decode"])
        self.assertEqual((to_decode.body["max_tokens"], to_decode.body["stream"]), (16, True))
        self.assertEqual(to_decode.body["kv_transfer_params"], reported)
        self.assertEqual(to_prefill.headers["X-Request-Id"], to_decode.headers["X-Request-Id"])
        for received in (to_prefill, to_decode):
            self.assertEqual(received.headers["Authorization"], "Bearer secret")

    async def test_chat_completions_take_the_same_path(self):
        prefill = FakeInstance("prefill", json_reply({"kv_transfer_params": {"remote_engine_id": "e"}}))
        decode = FakeInstance("decode", json_reply({"choices": []}))
        client = await self.start(NIXL, prefill, decode)

        status, _, _ = await self.complete(client, {"messages": []}, path="/v1/chat/completions")

        self.assertEqual(status, 200)
        self.assertEqual((prefill.requests[0].path, decode.requests[0].path), ("/v1/chat/completions",) * 2)

    async def test_a_failed_prefill_is_relayed_and_decode_is_never_asked(self):
        prefill = FakeInstance("prefill", json_reply({"error": "out of memory"}, status=500))
        decode = FakeInstance("decode")
        client = await self.start(NIXL, prefill, decode)

        status, content_type, payload = await self.complete(client, {"prompt": "hi"})

        self.assertEqual((status, content_type, payload), (500, "application/json", b'{"error": "out of memory"}'))
        self.assertEqual(decode.requests, [])

    async def test_a_prefill_reply_without_kv_transfer_params_is_a_bad_gateway(self):
        prefill = FakeInstance("prefill", json_reply({"choices": []}))
        decode = FakeInstance("decode")
        client = await self.start(NIXL, prefill, decode)

        status, _, payload = await self.complete(client, {"prompt": "hi"})

        self.assertEqual(status, 502)
        self.assertIn(b"no kv_transfer_params", payload)
        self.assertEqual(decode.requests, [])

    async def test_a_failed_decode_is_relayed(self):
        prefill = FakeInstance("prefill", json_reply({"kv_transfer_params": {"remote_engine_id": "e"}}))
        decode = FakeInstance("decode", json_reply({"error": "busy"}, status=429))
        client = await self.start(NIXL, prefill, decode)

        status, _, payload = await self.complete(client, {"prompt": "hi"})

        self.assertEqual((status, payload), (429, b'{"error": "busy"}'))

    async def test_a_budget_of_one_token_is_refused_before_either_instance_is_asked(self):
        prefill, decode = FakeInstance("prefill"), FakeInstance("decode")
        client = await self.start(MORIIO, prefill, decode)

        status, _, payload = await self.complete(client, {"prompt": "hi", "max_tokens": 1})

        self.assertEqual(status, 400)
        self.assertIn(b"max_tokens must be at least 2", payload)
        self.assertEqual((prefill.requests, decode.requests), ([], []))

    async def test_a_body_that_is_not_json_is_a_bad_request(self):
        prefill, decode = FakeInstance("prefill"), FakeInstance("decode")
        client = await self.start(NIXL, prefill, decode)

        async with client.post("/v1/completions", data=b"not json") as response:
            self.assertEqual(response.status, 400)
        self.assertEqual((prefill.requests, decode.requests), ([], []))

    async def test_more_requests_than_the_connection_pool_holds_all_finish(self):
        prefill = FakeInstance("prefill", json_reply({"kv_transfer_params": {"remote_engine_id": "e"}}))
        decode = FakeInstance("decode", json_reply({"ok": True}))
        client = await self.start(NIXL, prefill, decode)

        results = await asyncio.gather(
            *(self.complete(client, {"prompt": "hi"}) for _ in range(MORE_THAN_THE_DEFAULT_POOL))
        )

        self.assertEqual({status for status, _, _ in results}, {200})
        self.assertEqual((len(prefill.requests), len(decode.requests)), (MORE_THAN_THE_DEFAULT_POOL,) * 2)


class TestMooncakeFlow(ProxyCase):
    async def test_both_requests_go_out_together_and_decode_names_the_prefill_engine(self):
        handoffs = Handoffs()
        prefill = FakeInstance("prefill", handoffs.prefill({}))
        decode = FakeInstance("decode", handoffs.decode({"choices": []}))
        client = await self.start(MOONCAKE, prefill, decode, bootstrap=FakeBootstrap(["engine-0"]))

        status, _, _ = await self.complete(client, {"model": "m", "prompt": "hi", "max_tokens": 16, "stream": True})

        self.assertEqual(status, 200)
        (to_prefill,), (to_decode,) = prefill.requests, decode.requests
        self.assertEqual((to_prefill.body["max_tokens"], to_prefill.body["stream"]), (1, False))
        self.assertEqual((to_decode.body["max_tokens"], to_decode.body["stream"]), (16, True))
        prefill_params, decode_params = to_prefill.body["kv_transfer_params"], to_decode.body["kv_transfer_params"]
        self.assertTrue(prefill_params["do_remote_decode"])
        self.assertTrue(decode_params["do_remote_prefill"])
        self.assertEqual(decode_params["remote_engine_id"], "engine-0")
        self.assertEqual(prefill_params["transfer_id"], decode_params["transfer_id"])
        self.assertTrue(decode_params["remote_bootstrap_addr"].startswith("http://127.0.0.1:"))
        self.assertEqual(to_prefill.headers["X-Request-Id"], to_decode.headers["X-Request-Id"])

    async def test_health_is_503_until_the_bootstrap_server_answers(self):
        client = await self.start(
            MOONCAKE, FakeInstance("prefill"), FakeInstance("decode"), bootstrap=FakeBootstrap(["engine-0"], status=503)
        )
        async with client.get("/health") as response:
            self.assertEqual((response.status, (await response.json())["bootstrap"]), (503, False))

        client = await self.start(
            MOONCAKE, FakeInstance("prefill"), FakeInstance("decode"), bootstrap=FakeBootstrap(["engine-0"])
        )
        async with client.get("/health") as response:
            self.assertEqual((response.status, (await response.json())["bootstrap"]), (200, True))


class TestMoriioFlow(ProxyCase):
    async def test_write_mode_sends_both_requests_without_waiting_for_the_prefill_reply(self):
        handoffs = Handoffs()
        prefill = FakeInstance("prefill", handoffs.prefill({}))
        decode = FakeInstance("decode", handoffs.decode({"choices": []}))
        client = await self.start(MORIIO, prefill, decode, registry_with("WRITE", "WRITE"))

        status, _, _ = await self.complete(client, {"model": "m", "prompt": "hi", "max_tokens": 16})

        self.assertEqual(status, 200)
        (to_prefill,), (to_decode,) = prefill.requests, decode.requests
        prefill_params, decode_params = to_prefill.body["kv_transfer_params"], to_decode.body["kv_transfer_params"]
        self.assertEqual((to_prefill.body["max_tokens"], to_decode.body["max_tokens"]), (1, 15))
        self.assertTrue(prefill_params["do_remote_decode"])
        self.assertEqual((prefill_params["remote_dp_size"], prefill_params["remote_tp_size"]), (1, DECODE["tp_size"]))
        self.assertTrue(decode_params["do_remote_prefill"])
        self.assertEqual((decode_params["remote_dp_size"], decode_params["remote_tp_size"]), (1, PREFILL["tp_size"]))
        self.assertEqual(prefill_params["transfer_id"], decode_params["transfer_id"])
        self.assertEqual(to_prefill.headers["X-Request-Id"], to_decode.headers["X-Request-Id"])
        self.assertTrue(
            to_prefill.headers["X-Request-Id"].startswith(
                f"___prefill_addr_{PREFILL['zmq_address']}___decode_addr_{DECODE['zmq_address']}_"
            )
        )

    async def test_read_mode_decodes_from_the_blocks_the_prefill_reported(self):
        reported = {
            "remote_engine_id": "engine-0",
            "remote_block_ids": [[1, 2]],
            "transfer_id": "tx-from-prefill",
            "tp_size": 8,
        }
        prefill = FakeInstance("prefill", json_reply({"kv_transfer_params": reported}))
        decode = FakeInstance("decode", json_reply({"choices": []}))
        client = await self.start(MORIIO, prefill, decode, registry_with("READ", "READ"))

        status, _, _ = await self.complete(client, {"prompt": "hi", "max_tokens": 16})

        self.assertEqual(status, 200)
        params = decode.requests[0].body["kv_transfer_params"]
        self.assertEqual(
            (params["remote_engine_id"], params["remote_block_ids"], params["transfer_id"]),
            ("engine-0", [[1, 2]], "tx-from-prefill"),
        )

    async def test_requests_are_refused_until_both_instances_have_registered(self):
        prefill, decode = FakeInstance("prefill"), FakeInstance("decode")
        registry = vllm_disagg_proxy.MoriioRegistry()
        registry.register({"type": "P", **PREFILL, "transfer_mode": "WRITE"})
        client = await self.start(MORIIO, prefill, decode, registry)

        status, _, payload = await self.complete(client, {"prompt": "hi"})

        self.assertEqual(status, 503)
        self.assertIn(b"have not both registered", payload)
        self.assertEqual((prefill.requests, decode.requests), ([], []))

    async def test_instances_on_different_transfer_modes_are_a_bad_gateway(self):
        prefill, decode = FakeInstance("prefill"), FakeInstance("decode")
        client = await self.start(MORIIO, prefill, decode, registry_with("WRITE", "READ"))

        status, _, payload = await self.complete(client, {"prompt": "hi"})

        self.assertEqual(status, 502)
        self.assertIn(b"different transfer modes", payload)

    async def test_a_failed_prefill_is_relayed_while_decode_is_still_waiting(self):
        prefill = FakeInstance("prefill", json_reply({"error": "out of memory"}, status=500))
        decode = FakeInstance("decode")
        decode.respond = decode.hang
        client = await self.start(MORIIO, prefill, decode, registry_with("WRITE", "WRITE"))

        status, _, payload = await self.complete(client, {"prompt": "hi", "max_tokens": 16})

        self.assertEqual((status, payload), (500, b'{"error": "out of memory"}'))

    async def test_more_requests_than_the_connection_pool_holds_all_finish(self):
        handoffs = Handoffs()
        prefill = FakeInstance("prefill", handoffs.prefill({}, delay=0.01))
        decode = FakeInstance("decode", handoffs.decode({"ok": True}))
        client = await self.start(MORIIO, prefill, decode, registry_with("WRITE", "WRITE"))

        results = await asyncio.gather(
            *(self.complete(client, {"prompt": "hi", "max_tokens": 4}) for _ in range(MORE_THAN_THE_DEFAULT_POOL))
        )

        self.assertEqual({status for status, _, _ in results}, {200})
        self.assertEqual((len(prefill.requests), len(decode.requests)), (MORE_THAN_THE_DEFAULT_POOL,) * 2)


class TestUpstreamConnections(ProxyCase):
    async def test_the_proxy_leaves_the_connections_to_the_instances_unlimited(self):
        # The benchmark client bounds the load. aiohttp's default of 100 connections, shared by both legs, would hold
        # a Mooncake or MoRIIO run to about 50 requests in flight.
        client = await self.start(NIXL, FakeInstance("prefill"), FakeInstance("decode"))

        self.assertEqual(client.app["session"].connector.limit, 0)


class TestHealthAndRelays(ProxyCase):
    async def health(self, client):
        async with client.get("/health") as response:
            return response.status, await response.json()

    async def test_health_is_200_with_the_proxy_pid_while_both_instances_answer(self):
        client = await self.start(NIXL, FakeInstance("prefill"), FakeInstance("decode"))

        status, states = await self.health(client)

        self.assertEqual(status, 200)
        self.assertEqual(states, {"prefill": 200, "decode": 200, "pid": os.getpid()})

    async def test_health_is_503_naming_the_instance_that_does_not_answer(self):
        decode = FakeInstance("decode")
        decode.health_status = 503
        client = await self.start(NIXL, FakeInstance("prefill"), decode)

        status, states = await self.health(client)

        self.assertEqual((status, states["prefill"], states["decode"]), (503, 200, 503))

    async def test_moriio_health_waits_for_both_registrations(self):
        client = await self.start(
            MORIIO, FakeInstance("prefill"), FakeInstance("decode"), vllm_disagg_proxy.MoriioRegistry()
        )
        status, states = await self.health(client)
        self.assertEqual((status, states["registered"]), (503, False))

        client = await self.start(MORIIO, FakeInstance("prefill"), FakeInstance("decode"), registry_with())
        status, states = await self.health(client)
        self.assertEqual((status, states["registered"]), (200, True))

    async def test_models_come_from_decode_and_metrics_from_prefill(self):
        client = await self.start(NIXL, FakeInstance("prefill"), FakeInstance("decode"))

        async with client.get("/v1/models") as response:
            self.assertEqual(await response.json(), {"served_by": "decode"})
        async with client.get("/metrics") as response:
            self.assertEqual(await response.text(), "prefill metrics")


if __name__ == "__main__":
    unittest.main()
