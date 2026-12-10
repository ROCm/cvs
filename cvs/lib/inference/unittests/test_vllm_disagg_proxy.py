import asyncio
import types
import unittest

from cvs.lib.inference import vllm_disagg_proxy
from cvs.lib.inference.utils.vllm_config_loader import CONNECTOR_BY_BACKEND

PREFILL = {
    "zmq_address": "host:10.0.0.1,handshake:6301,notify:61005",
    "http_address": "10.0.0.1:8100",
    "dp_size": 1,
    "tp_size": 8,
    "transfer_mode": "WRITE",
}
DECODE = {
    "zmq_address": "host:10.0.0.2,handshake:6301,notify:61005",
    "http_address": "10.0.0.2:8200",
    "dp_size": 1,
    "tp_size": 4,
    "transfer_mode": "WRITE",
}


class TestSingleTokenRequest(unittest.TestCase):
    def test_runs_one_token_without_streaming(self):
        body = {"model": "m", "prompt": "hi", "max_tokens": 128, "stream": True, "stream_options": {"x": 1}}
        request = vllm_disagg_proxy.single_token_request(body)
        self.assertEqual((request["max_tokens"], request["stream"]), (1, False))
        self.assertNotIn("stream_options", request)
        self.assertEqual(request["prompt"], "hi")

    def test_chat_token_limit_and_minimum_are_adjusted(self):
        request = vllm_disagg_proxy.single_token_request(
            {"messages": [], "max_completion_tokens": 64, "min_tokens": 64, "max_tokens": 64}
        )
        self.assertEqual(request["max_completion_tokens"], 1)
        self.assertNotIn("min_tokens", request)

    def test_only_sets_max_completion_tokens_when_the_request_has_it(self):
        self.assertNotIn("max_completion_tokens", vllm_disagg_proxy.single_token_request({"prompt": "hi"}))

    def test_does_not_modify_the_original_body(self):
        body = {"prompt": "hi", "max_tokens": 128, "stream": True}
        vllm_disagg_proxy.single_token_request(body)
        self.assertEqual(body, {"prompt": "hi", "max_tokens": 128, "stream": True})


class TestBudgetProblem(unittest.TestCase):
    def test_a_budget_below_two_is_refused_for_either_field(self):
        for body in ({"max_tokens": 1}, {"max_tokens": 0}, {"max_completion_tokens": 1}):
            with self.subTest(body=body):
                self.assertIn("at least 2", vllm_disagg_proxy.budget_problem(body))

    def test_a_budget_of_two_or_more_passes(self):
        self.assertIsNone(vllm_disagg_proxy.budget_problem({"max_tokens": 2}))
        self.assertIsNone(vllm_disagg_proxy.budget_problem({"prompt": "hi"}))

    def test_the_field_the_decode_leg_reads_is_the_one_checked(self):
        self.assertIsNone(vllm_disagg_proxy.budget_problem({"max_completion_tokens": 8, "max_tokens": 1}))


class TestMooncakeRequests(unittest.TestCase):
    def test_prefill_request_parks_the_kv_cache_for_a_remote_decode(self):
        request = vllm_disagg_proxy.mooncake_prefill_request({"prompt": "hi", "max_tokens": 128}, "xfer-1")
        self.assertEqual(request["max_tokens"], 1)
        self.assertEqual(
            request["kv_transfer_params"],
            {"do_remote_decode": True, "do_remote_prefill": False, "transfer_id": "xfer-1"},
        )

    def test_decode_request_names_the_prefill_bootstrap_server_and_engine(self):
        body = {"prompt": "hi", "max_tokens": 128, "stream": True}
        request = vllm_disagg_proxy.mooncake_decode_request(body, "xfer-1", "http://10.0.0.1:8998", "engine-0")
        self.assertEqual(
            request["kv_transfer_params"],
            {
                "do_remote_decode": False,
                "do_remote_prefill": True,
                "remote_bootstrap_addr": "http://10.0.0.1:8998",
                "remote_engine_id": "engine-0",
                "transfer_id": "xfer-1",
            },
        )
        self.assertEqual((request["max_tokens"], request["stream"]), (128, True))
        self.assertNotIn("kv_transfer_params", body)


class TestNixlRequests(unittest.TestCase):
    def test_prefill_request_parks_the_kv_cache_for_a_remote_decode(self):
        request = vllm_disagg_proxy.nixl_prefill_request({"prompt": "hi", "max_tokens": 128, "stream": True})
        self.assertEqual((request["max_tokens"], request["stream"]), (1, False))
        self.assertEqual(
            request["kv_transfer_params"],
            {
                "do_remote_decode": True,
                "do_remote_prefill": False,
                "remote_engine_id": None,
                "remote_block_ids": None,
                "remote_host": None,
                "remote_port": None,
            },
        )

    def test_decode_request_carries_what_the_prefill_reported(self):
        reported = {"remote_engine_id": "engine-0", "remote_block_ids": [1, 2], "remote_host": "10.0.0.1"}
        body = {"prompt": "hi", "max_tokens": 128, "stream": True}
        request = vllm_disagg_proxy.nixl_decode_request(body, {"kv_transfer_params": reported})
        self.assertEqual(request["kv_transfer_params"], reported)
        self.assertEqual((request["max_tokens"], request["stream"]), (128, True))
        self.assertNotIn("kv_transfer_params", body)

    def test_a_prefill_reply_without_transfer_params_is_an_error(self):
        for reply in (None, {}, {"kv_transfer_params": None}, {"kv_transfer_params": {}}):
            with self.subTest(reply=reply):
                with self.assertRaisesRegex(ValueError, "no kv_transfer_params"):
                    vllm_disagg_proxy.nixl_decode_request({"prompt": "hi"}, reply)


class TestMoriioRequests(unittest.TestCase):
    def test_request_id_carries_both_handshake_addresses(self):
        request_id = vllm_disagg_proxy.moriio_request_id(PREFILL, DECODE, "a" * 32)
        self.assertEqual(
            request_id,
            "___prefill_addr_host:10.0.0.1,handshake:6301,notify:61005"
            "___decode_addr_host:10.0.0.2,handshake:6301,notify:61005_" + "a" * 32,
        )

    def test_prefill_request_names_the_decode_parallelism(self):
        request = vllm_disagg_proxy.moriio_prefill_request({"prompt": "hi", "max_tokens": 128}, DECODE, "tx-1")
        self.assertEqual(request["max_tokens"], 1)
        self.assertEqual(
            request["kv_transfer_params"],
            {
                "do_remote_decode": True,
                "do_remote_prefill": False,
                "remote_engine_id": None,
                "remote_block_ids": None,
                "remote_dp_size": 1,
                "remote_tp_size": 4,
                "transfer_id": "tx-1",
            },
        )

    def test_write_mode_decode_request_leaves_the_blocks_to_the_connector(self):
        body = {"prompt": "hi", "max_tokens": 128}
        request = vllm_disagg_proxy.moriio_decode_request(body, PREFILL, "tx-1", None)
        self.assertEqual(
            request["kv_transfer_params"],
            {
                "do_remote_decode": False,
                "do_remote_prefill": True,
                "remote_engine_id": None,
                "remote_block_ids": None,
                "transfer_id": "tx-1",
                "remote_dp_size": 1,
                "remote_tp_size": 8,
            },
        )
        self.assertEqual(request["max_tokens"], 127)
        self.assertEqual(body["max_tokens"], 128)

    def test_decode_request_pins_the_prefill_data_parallel_rank(self):
        request = vllm_disagg_proxy.moriio_decode_request({"prompt": "hi"}, PREFILL, "tx-1", 3)
        self.assertEqual(request["kv_transfer_params"]["remote_dp_rank"], 3)

    def test_the_first_token_comes_off_the_chat_limit_when_there_is_one(self):
        request = vllm_disagg_proxy.moriio_decode_request(
            {"messages": [], "max_completion_tokens": 64, "max_tokens": 64}, PREFILL, "tx-1", None
        )
        self.assertEqual((request["max_completion_tokens"], request["max_tokens"]), (63, 64))

    def test_a_request_without_a_limit_keeps_none(self):
        request = vllm_disagg_proxy.moriio_decode_request({"prompt": "hi"}, PREFILL, "tx-1", None)
        self.assertNotIn("max_tokens", request)
        self.assertNotIn("max_completion_tokens", request)

    def test_read_mode_decode_request_takes_the_blocks_the_prefill_reported(self):
        reply = {
            "kv_transfer_params": {
                "remote_engine_id": "engine-0",
                "remote_block_ids": [[1, 2]],
                "transfer_id": "tx-from-prefill",
                "tp_size": 8,
            }
        }
        request = vllm_disagg_proxy.moriio_decode_request({"prompt": "hi"}, PREFILL, "tx-1", None, reply)
        params = request["kv_transfer_params"]
        self.assertEqual(
            (params["remote_engine_id"], params["remote_block_ids"], params["transfer_id"], params["tp_size"]),
            ("engine-0", [[1, 2]], "tx-from-prefill", 8),
        )

    def test_read_mode_without_reported_blocks_is_an_error(self):
        for reply in ({}, {"kv_transfer_params": None}):
            with self.subTest(reply=reply):
                with self.assertRaisesRegex(ValueError, "no kv_transfer_params"):
                    vllm_disagg_proxy.moriio_decode_request({"prompt": "hi"}, PREFILL, "tx-1", None, reply)


class TestMoriioRegistry(unittest.TestCase):
    def test_instances_register_by_role(self):
        registry = vllm_disagg_proxy.MoriioRegistry()
        self.assertEqual(registry.pair(), (None, None))
        self.assertTrue(registry.register({"type": "P", **PREFILL}))
        self.assertEqual(registry.pair()[1], None)
        self.assertTrue(registry.register({"type": "D", **DECODE}))
        prefill, decode = registry.pair()
        self.assertEqual((prefill["tp_size"], decode["tp_size"]), (8, 4))
        self.assertEqual(prefill["zmq_address"], PREFILL["zmq_address"])

    def test_registering_again_replaces_the_instance(self):
        registry = vllm_disagg_proxy.MoriioRegistry()
        registry.register({"type": "P", **PREFILL})
        registry.register({"type": "P", **{**PREFILL, "transfer_mode": "READ"}})
        self.assertEqual(registry.pair()[0]["transfer_mode"], "READ")

    def test_invalid_messages_are_ignored(self):
        registry = vllm_disagg_proxy.MoriioRegistry()
        missing_key = {"type": "P", **{k: v for k, v in PREFILL.items() if k != "transfer_mode"}}
        for name, message in {
            "hello": {"type": "HELLO"},
            "unknown role": {"type": "X", **PREFILL},
            "missing key": missing_key,
            "not a map": ["P"],
            "none": None,
        }.items():
            with self.subTest(name=name):
                self.assertFalse(registry.register(message))
        self.assertEqual(registry.pair(), (None, None))


class _FakeResponse:
    def __init__(self, status, payload=b"", read_error=None):
        self.status = status
        self.content_type = "application/json"
        self.released = False
        self.reads = 0
        self._payload = payload
        self._read_error = read_error

    async def read(self):
        self.reads += 1
        if self._read_error:
            raise self._read_error
        return self._payload

    def release(self):
        self.released = True


class TestStreamableResponse(unittest.IsolatedAsyncioTestCase):
    async def test_a_200_response_is_returned_unread(self):
        response = _FakeResponse(200)
        self.assertIs(await vllm_disagg_proxy.streamable_response(response), response)
        self.assertEqual((response.reads, response.released), (0, False))

    async def test_another_status_is_released_and_relayed_as_it_came(self):
        for status in (400, 503):
            with self.subTest(status=status):
                response = _FakeResponse(status, b'{"error": "busy"}')
                with self.assertRaises(vllm_disagg_proxy.UpstreamError) as raised:
                    await vllm_disagg_proxy.streamable_response(response)
                error = raised.exception
                self.assertEqual(
                    (error.status, error.payload, error.content_type),
                    (status, b'{"error": "busy"}', "application/json"),
                )
                self.assertTrue(response.released)

    async def test_the_response_is_released_when_its_body_cannot_be_read(self):
        response = _FakeResponse(500, read_error=ConnectionResetError("reset"))
        with self.assertRaises(ConnectionResetError):
            await vllm_disagg_proxy.streamable_response(response)
        self.assertTrue(response.released)


class _Unreachable(Exception):
    pass


class _FakeGet:
    def __init__(self, status, error, hang, log):
        self._status = status
        self._error = error
        self._hang = hang
        self._log = log

    async def __aenter__(self):
        if self._error:
            raise self._error
        if self._hang:
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                self._log.append("cancelled")
                raise
        return types.SimpleNamespace(status=self._status)

    async def __aexit__(self, *exc_info):
        return False


class _FakeSession:
    def __init__(self, status=200, error=None, hang=False):
        self.log = []
        self._args = (status, error, hang, self.log)

    def get(self, url):
        self.log.append(url)
        return _FakeGet(*self._args)


class TestProbeStatus(unittest.IsolatedAsyncioTestCase):
    async def test_returns_the_status_the_instance_answered(self):
        for status in (200, 503):
            with self.subTest(status=status):
                session = _FakeSession(status=status)
                self.assertEqual(await vllm_disagg_proxy.probe_status(session, "http://p/health", ()), status)
                self.assertEqual(session.log, ["http://p/health"])

    async def test_a_listed_failure_gives_none(self):
        session = _FakeSession(error=_Unreachable())
        self.assertIsNone(await vllm_disagg_proxy.probe_status(session, "http://p/health", (_Unreachable,)))

    async def test_an_unlisted_failure_is_raised(self):
        session = _FakeSession(error=KeyError("x"))
        with self.assertRaises(KeyError):
            await vllm_disagg_proxy.probe_status(session, "http://p/health", (_Unreachable,))

    async def test_a_hung_instance_gives_none_and_the_request_is_cancelled(self):
        session = _FakeSession(hang=True)
        self.assertIsNone(await vllm_disagg_proxy.probe_status(session, "http://p/health", (), timeout=0.01))
        self.assertEqual(session.log, ["http://p/health", "cancelled"])


class TestProxyScript(unittest.TestCase):
    def test_script_is_this_module_source_with_an_entry_point(self):
        script = vllm_disagg_proxy.proxy_script()
        self.assertIn('if __name__ == "__main__":', script)
        compile(script, "vllm_disagg_proxy.py", "exec")

    def test_script_imports_nothing_from_cvs(self):
        self.assertNotIn("from cvs", vllm_disagg_proxy.proxy_script())
        self.assertNotIn("import cvs", vllm_disagg_proxy.proxy_script())

    def test_proxy_speaks_the_connectors_the_config_allows(self):
        self.assertEqual(set(vllm_disagg_proxy.CONNECTORS), set(CONNECTOR_BY_BACKEND.values()))


if __name__ == "__main__":
    unittest.main()
