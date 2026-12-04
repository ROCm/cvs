import unittest

from cvs.lib.inference import vllm_disagg_proxy


class TestPrefillRequest(unittest.TestCase):
    def test_runs_one_token_without_streaming_and_parks_the_kv_cache(self):
        body = {"model": "m", "prompt": "hi", "max_tokens": 128, "stream": True, "stream_options": {"x": 1}}
        request = vllm_disagg_proxy.prefill_request(body)
        self.assertEqual((request["max_tokens"], request["stream"]), (1, False))
        self.assertNotIn("stream_options", request)
        self.assertTrue(request["kv_transfer_params"]["do_remote_decode"])
        self.assertFalse(request["kv_transfer_params"]["do_remote_prefill"])
        self.assertEqual(request["prompt"], "hi")

    def test_chat_token_limit_and_minimum_are_adjusted(self):
        request = vllm_disagg_proxy.prefill_request(
            {"messages": [], "max_completion_tokens": 64, "min_tokens": 64, "max_tokens": 64}
        )
        self.assertEqual(request["max_completion_tokens"], 1)
        self.assertNotIn("min_tokens", request)

    def test_only_sets_max_completion_tokens_when_the_request_has_it(self):
        self.assertNotIn("max_completion_tokens", vllm_disagg_proxy.prefill_request({"prompt": "hi"}))

    def test_does_not_modify_the_original_body(self):
        body = {"prompt": "hi", "max_tokens": 128, "stream": True}
        vllm_disagg_proxy.prefill_request(body)
        self.assertEqual(body, {"prompt": "hi", "max_tokens": 128, "stream": True})


class TestDecodeRequest(unittest.TestCase):
    def test_carries_the_prefill_transfer_params_and_keeps_the_request(self):
        body = {"prompt": "hi", "max_tokens": 128, "stream": True}
        params = {"do_remote_prefill": True, "remote_host": "10.0.0.1", "remote_port": 5600}
        request = vllm_disagg_proxy.decode_request(body, {"kv_transfer_params": params, "choices": []})
        self.assertEqual(request["kv_transfer_params"], params)
        self.assertEqual((request["max_tokens"], request["stream"]), (128, True))
        self.assertNotIn("kv_transfer_params", body)

    def test_request_is_unchanged_when_the_prefill_returned_no_params(self):
        body = {"prompt": "hi"}
        for response in ({}, {"kv_transfer_params": None}, None):
            with self.subTest(response=response):
                self.assertEqual(vllm_disagg_proxy.decode_request(body, response), body)


class TestProxyScript(unittest.TestCase):
    def test_script_is_this_module_source_with_an_entry_point(self):
        script = vllm_disagg_proxy.proxy_script()
        self.assertIn("def build_app(", script)
        self.assertIn('if __name__ == "__main__":', script)
        compile(script, "vllm_disagg_proxy.py", "exec")

    def test_script_imports_nothing_from_cvs(self):
        self.assertNotIn("from cvs", vllm_disagg_proxy.proxy_script())
        self.assertNotIn("import cvs", vllm_disagg_proxy.proxy_script())


if __name__ == "__main__":
    unittest.main()
