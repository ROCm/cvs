'''
Copyright 2026 Advanced Micro Devices, Inc.
All rights reserved.

Unit tests for how AtomJob reads the shared config: flag rendering, each
driver's server flags, the client flags, and the waits.
'''

import unittest

from cvs.lib.inference.atom.atom_config_loader import wait_schedule
from cvs.lib.inference.atom.atom_orch import AtomJob, atom_engine_argv
from cvs.lib.inference.atom.unittests.atom_variants import make_variant
from cvs.lib.inference.unittests.fake_orch import FakeOrch
from cvs.parsers.schemas import Timeouts


def _job(variant, **kwargs):
    return AtomJob(
        orch=FakeOrch(hosts=["10.0.0.1"]),
        variant=variant,
        isl="1024",
        osl="1024",
        concurrency=8,
        num_prompts=16,
        **kwargs,
    )


class TestAtomEngineArgv(unittest.TestCase):
    def test_every_flag_is_dashed_by_the_shared_renderer(self):
        argv = atom_engine_argv(
            {
                "kv_cache_dtype": "fp8",
                "online_quant_config": '{"a": 1}',
                "enable_prefix_caching": True,
                "no_enable_prefix_caching": True,
            }
        )
        self.assertEqual(
            argv,
            [
                "--kv-cache-dtype",
                "fp8",
                "--online-quant-config",
                '{"a": 1}',
                "--enable-prefix-caching",
                "--no-enable-prefix-caching",
            ],
        )

    def test_every_other_flag_is_rendered_with_dashes(self):
        argv = atom_engine_argv({"max_model_len": 4096, "enforce_eager": True, "trust_remote_code": True})
        self.assertEqual(argv, ["--max-model-len", "4096", "--enforce-eager", "--trust-remote-code"])

    def test_a_json_object_value_is_written_compact(self):
        argv = atom_engine_argv({"compilation_config": {"cudagraph_mode": "FULL"}})
        self.assertEqual(argv, ["--compilation-config", '{"cudagraph_mode":"FULL"}'])

    def test_a_null_value_writes_nothing(self):
        self.assertEqual(atom_engine_argv({"kv_cache_dtype": None}), [])


class TestServerFlagsByDriver(unittest.TestCase):
    def test_the_atom_driver_leads_with_tp_then_the_engine_flags(self):
        job = _job(make_variant(driver="atom", tp=4, engine_args={"kv_cache_dtype": "fp8"}, max_model_length=4096))
        self.assertEqual(job.atom_server_args, ["-tp", "4", "--kv-cache-dtype", "fp8"])
        self.assertEqual(job.max_model_length, "4096")
        self.assertEqual(job.sglang_server_args, [])

    def test_the_sglang_driver_renders_its_flags_with_the_shared_renderer(self):
        job = _job(make_variant(driver="sglang", engine_args={"trust_remote_code": True}))
        self.assertEqual(job.sglang_server_args, ["--trust-remote-code"])
        self.assertEqual(job.atom_server_args, [])

    def test_the_vllm_atom_driver_dashes_its_flags_over_the_defaults(self):
        job = _job(make_variant(driver="vllm_atom", engine_args={"kv_cache_dtype": "fp8"}))
        self.assertEqual(job.serve_args["kv_cache_dtype"], "fp8")
        self.assertEqual(job.serve_args["block_size"], 64)
        self.assertEqual(job.atom_server_args, [])


class TestContextLengthFlag(unittest.TestCase):
    def test_the_atom_and_vllm_atom_servers_take_the_length_when_it_is_set(self):
        atom = _job(make_variant(driver="atom", max_model_length=4096))._server_argv_for_driver()
        vllm_atom = _job(make_variant(driver="vllm_atom", max_model_length=4096))._server_argv_for_driver()
        self.assertEqual(atom[atom.index("--max-model-len") + 1], "4096")
        self.assertEqual(vllm_atom[vllm_atom.index("--max-model-len") + 1], "4096")

    def test_the_sglang_server_takes_its_context_length_only_from_engine_args(self):
        bounded = _job(make_variant(driver="sglang", max_model_length=4096))
        argv = bounded._server_argv_for_driver()
        self.assertNotIn("--context-length", argv)
        self.assertNotIn("--max-model-len", argv)
        self.assertEqual(bounded.max_model_length, "4096")
        flagged = _job(make_variant(driver="sglang", max_model_length=16384, engine_args={"context_length": "16384"}))
        argv = flagged._server_argv_for_driver()
        self.assertEqual(argv[argv.index("--context-length") + 1], "16384")

    def test_no_driver_writes_a_context_flag_when_the_length_is_unset(self):
        for driver in ("atom", "vllm_atom", "sglang"):
            with self.subTest(driver=driver):
                job = _job(make_variant(driver=driver, max_model_length=None))
                argv = job._server_argv_for_driver()
                self.assertIsNone(job.max_model_length)
                self.assertNotIn("--max-model-len", argv)
                self.assertNotIn("--context-length", argv)
                self.assertNotIn("None", argv)

    def test_an_unset_length_leaves_the_client_ratio_alone(self):
        job = _job(make_variant(max_model_length=None))
        self.assertEqual(job._bench_random_range_ratio(), "0.8")


class TestClientFlags(unittest.TestCase):
    def test_client_args_become_extra_client_flags_except_the_dataset(self):
        job = _job(make_variant(client_args={"dataset_name": "sharegpt", "disable_tqdm": True, "ignore_eos": True}))
        self.assertEqual(job.dataset_name, "sharegpt")
        self.assertEqual(job.client_extra_argv, ["--disable-tqdm", "--ignore-eos"])

    def test_the_dataset_defaults_to_random(self):
        self.assertEqual(_job(make_variant()).dataset_name, "random")


class TestFromVariant(unittest.TestCase):
    def test_the_job_spends_the_config_timeouts(self):
        variant = make_variant()
        variant.timeouts = Timeouts(server_ready_s=1800, client_s=900)
        job = AtomJob.from_variant(orch=FakeOrch(hosts=["10.0.0.1"]), variant=variant, isl=128, osl=32, concurrency=1)
        schedule = wait_schedule(variant.timeouts)
        self.assertEqual(job._precheck_wait, schedule["server_precheck_wait_s"])
        self.assertEqual(job._warmup_wait, schedule["server_warmup_wait_s"])
        self.assertEqual(job._server_poll_count, schedule["server_poll_count"])
        self.assertEqual(job._client_initial_wait, schedule["client_initial_wait_s"])
        self.assertEqual(job._client_poll_count, schedule["client_poll_count"])
        self.assertEqual(job.num_prompts, "100")

    def test_an_override_wins_over_the_config(self):
        job = AtomJob.from_variant(
            orch=FakeOrch(hosts=["10.0.0.1"]),
            variant=make_variant(),
            isl=128,
            osl=32,
            concurrency=1,
            num_prompts=1,
        )
        self.assertEqual(job.num_prompts, "1")


class TestServerCmdHfToken(unittest.TestCase):
    def test_hub_model_fails_closed_when_token_mount_missing(self):
        job = _job(make_variant(model="openai/gpt-oss-120b", hf_token_file="/home/x/.hf_token"))
        job.build_server_cmd()
        rendered = "\n".join(cmd for cmd, _hosts in job.orch.commands)
        self.assertIn("/run/secrets/hf_token", rendered)
        self.assertIn("server failed to start", rendered)
        self.assertIn("return 1", rendered)

    def test_local_checkpoint_allows_missing_token_mount(self):
        job = _job(make_variant(model="/models/DeepSeek-V4-Pro", hf_token_file=""))
        job.build_server_cmd()
        rendered = "\n".join(cmd for cmd, _hosts in job.orch.commands)
        self.assertIn("/run/secrets/hf_token", rendered)
        self.assertIn("else true; fi", rendered)
        self.assertNotIn("server failed to start", rendered)
        self.assertNotIn("return 1", rendered)


if __name__ == "__main__":
    unittest.main()
