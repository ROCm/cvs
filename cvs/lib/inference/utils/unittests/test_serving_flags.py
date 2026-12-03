'''
Copyright 2026 Advanced Micro Devices, Inc.
All rights reserved.

Unit tests for cvs.lib.inference.utils.serving_flags.
'''

import unittest

from cvs.lib.inference.utils.serving_flags import merged_container, refuse_false, serialize_cli_options
from cvs.parsers.schemas import InferenceVariantConfig

CELL = "ISL=1024,OSL=1024,TP=8,PP=1,CONC=16"


def config_with_container(container):
    return InferenceVariantConfig.model_validate(
        {
            "enforce_thresholds": False,
            "paths": {
                "shared_fs": "/home/u",
                "models_dir": "/models",
                "log_dir": "/home/u/LOGS",
                "hf_token_file": "/t",
            },
            "container": container,
            "server_params": {"model": "meta-llama/Llama-3.3-70B", "tp": 8},
            "benchmark_params": {"num_prompts": 320},
            "sweeps": {CELL: {}},
            "runs": [CELL],
        }
    )


class TestSerializeCliOptions(unittest.TestCase):
    def test_empty_map_renders_nothing(self):
        self.assertEqual(serialize_cli_options({}), [])

    def test_true_renders_bare_flag(self):
        self.assertEqual(serialize_cli_options({"enforce_eager": True}), ["--enforce-eager"])

    def test_none_is_skipped(self):
        self.assertEqual(serialize_cli_options({"quantization": None, "dtype": "bf16"}), ["--dtype", "bf16"])

    def test_list_follows_one_flag(self):
        self.assertEqual(serialize_cli_options({"cuda_graph_sizes": [1, 8]}), ["--cuda-graph-sizes", "1", "8"])

    def test_map_renders_compact_json(self):
        argv = serialize_cli_options({"speculative_config": {"method": "mtp", "num_speculative_tokens": 1}})
        self.assertEqual(argv, ["--speculative-config", '{"method":"mtp","num_speculative_tokens":1}'])

    def test_scalar_renders_as_string(self):
        argv = serialize_cli_options({"max_num_seqs": 256, "gpu_memory_utilization": 0.9, "kv_cache_dtype": "fp8"})
        self.assertEqual(argv, ["--max-num-seqs", "256", "--gpu-memory-utilization", "0.9", "--kv-cache-dtype", "fp8"])

    def test_false_is_refused(self):
        with self.assertRaisesRegex(ValueError, r"^option\.enable_prefix_caching=false is ambiguous"):
            serialize_cli_options({"enforce_eager": True, "enable_prefix_caching": False})

    def test_bad_names_and_shapes_refused(self):
        with self.assertRaisesRegex(ValueError, "^option: flag names must be snake_case$"):
            serialize_cli_options({"enforce-eager": True})
        with self.assertRaisesRegex(ValueError, r"^option\.sizes: lists may hold scalar values only$"):
            serialize_cli_options({"sizes": [[1, 2]]})


class TestRefuseFalse(unittest.TestCase):
    def test_allowed_flag_takes_bool(self):
        refuse_false({"ignore_eos": False}, "client_args", {"ignore_eos"})
        with self.assertRaisesRegex(ValueError, r"^client_args\.ignore_eos must be true or false$"):
            refuse_false({"ignore_eos": "no"}, "client_args", {"ignore_eos"})

    def test_false_is_refused(self):
        with self.assertRaisesRegex(ValueError, r"^engine_args\.enforce_eager=false is ambiguous"):
            refuse_false({"enforce_eager": False}, "engine_args")
        refuse_false({"enforce_eager": True, "max_num_seqs": 0}, "engine_args")


class TestMergedContainer(unittest.TestCase):
    def test_no_cluster_container_gives_config_container(self):
        config = config_with_container({"name": "c", "image": "rocm/vllm:latest", "runtime": {"name": "docker"}})
        expected = config.container.model_dump()
        self.assertEqual(merged_container({}, config), expected)
        self.assertEqual(merged_container({"container": None}, config), expected)

    def test_config_merges_over_cluster(self):
        cluster = {"container": {"image": "old", "runtime": {"args": {"registry": {"username": "jdoe"}}}}}
        config = config_with_container({"name": "c", "image": "rocm/vllm:latest", "runtime": {"name": "docker"}})
        merged = merged_container(cluster, config)
        self.assertEqual(merged["image"], "rocm/vllm:latest")
        self.assertEqual(merged["runtime"]["name"], "docker")
        self.assertEqual(merged["runtime"]["args"]["registry"], {"username": "jdoe"})

    def test_lists_and_scalars_replace(self):
        cluster = {
            "container": {
                "image": {"tag": "old"},
                "runtime": {"args": {"volumes": ["/a:/a", "/b:/b"], "shm_size": "64G"}},
            }
        }
        config = config_with_container(
            {
                "name": "c",
                "image": "i",
                "runtime": {"name": "docker", "args": {"volumes": ["/c:/c"], "shm_size": "128G"}},
            }
        )
        merged = merged_container(cluster, config)
        self.assertEqual(merged["image"], "i")
        args = merged["runtime"]["args"]
        self.assertEqual(args["volumes"], ["/c:/c"])
        self.assertEqual(args["shm_size"], "128G")

    def test_result_is_a_copy(self):
        cluster = {"container": {"runtime": {"args": {"registry": {"username": "jdoe"}}}}}
        config = config_with_container({"name": "c", "image": "i", "runtime": {"name": "docker"}})
        merged = merged_container(cluster, config)
        merged["runtime"]["args"]["registry"]["username"] = "changed"
        self.assertEqual(cluster["container"]["runtime"]["args"]["registry"], {"username": "jdoe"})


if __name__ == "__main__":
    unittest.main()
