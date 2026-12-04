'''
Copyright 2025 Advanced Micro Devices, Inc.
All rights reserved.

Unit tests for cvs.lib.inference.atom.atom_config_loader and the shipped ATOM configs.
'''

import json
import re
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from cvs.lib.inference.atom.atom_config_loader import (
    CONTAINER_HF_TOKEN_PATH,
    atom_container_block,
    bind_hf_token_volume,
    gpu_arch_from_config_path,
    merge_mxfp4_triton_env,
    resolved_atom_image_pin,
)
from cvs.lib.inference.atom.atom_inference_config import ConfigError, load_inference_config
from cvs.lib.inference.atom.unittests.shipped_configs import (
    ATOM_CONFIG_DIR,
    load_shipped,
    shipped_config_paths,
    shipped_profiles,
)
from cvs.parsers.schemas import ServingContainerSpec


def _variant(env=None, volumes=None, image="img", pin=""):
    args = {"volumes": volumes} if volumes is not None else {}
    return SimpleNamespace(
        container=ServingContainerSpec(name="c", image=image, runtime={"name": "docker", "args": args}, env=env or {}),
        paths=SimpleNamespace(hf_token_file="/home/x/.hf"),
        run_card=SimpleNamespace(atom_image_pin=pin),
    )


class TestGpuArch(unittest.TestCase):
    def test_family_stem(self):
        self.assertEqual(gpu_arch_from_config_path("mi3xx_atom_example.json"), "mi3xx")
        self.assertEqual(gpu_arch_from_config_path("mi355x_atom_example.json"), "mi355x")

    def test_a_stem_without_the_atom_prefix_is_rejected(self):
        with self.assertRaises(ValueError):
            gpu_arch_from_config_path("custom_workload.json")


class TestMxfp4TritonEnv(unittest.TestCase):
    def test_skips_mi355x_and_normalizes_true(self):
        gfx942 = merge_mxfp4_triton_env("mxfp4", {}, gpu_arch="mi3xx")
        self.assertEqual(gfx942["ATOM_USE_TRITON_MOE"], "1")
        self.assertEqual(gfx942["ATOM_USE_TRITON_GEMM"], "1")
        gfx950 = merge_mxfp4_triton_env("mxfp4", {}, gpu_arch="mi355x")
        self.assertNotIn("ATOM_USE_TRITON_MOE", gfx950)
        self.assertNotIn("ATOM_USE_TRITON_GEMM", gfx950)
        opted_in = merge_mxfp4_triton_env(
            "mxfp4", {"ATOM_USE_TRITON_MOE": "true", "ATOM_USE_TRITON_GEMM": "true"}, gpu_arch="mi355x"
        )
        self.assertEqual(opted_in["ATOM_USE_TRITON_MOE"], "1")
        self.assertEqual(opted_in["ATOM_USE_TRITON_GEMM"], "1")

    def test_leaves_other_precisions_alone(self):
        self.assertEqual(merge_mxfp4_triton_env("fp8", {"A": "1"}, gpu_arch="mi3xx"), {"A": "1"})


class TestImagePin(unittest.TestCase):
    def test_the_pin_wins_over_the_container_image(self):
        self.assertEqual(resolved_atom_image_pin(_variant(image="img", pin="pinned")), "pinned")

    def test_the_container_image_is_the_fallback(self):
        self.assertEqual(resolved_atom_image_pin(_variant(image="img")), "img")


class TestContainerBlock(unittest.TestCase):
    def test_server_env_becomes_container_env_without_tokens(self):
        variant = _variant(env={"VLLM_ROCM_USE_AITER": "1"}, volumes=["/home/x:/home/x"])
        cluster = {"env": {"HF_TOKEN": "hf_secret_value", "HUGGINGFACE_HUB_TOKEN": "hf_alias_secret"}}
        block = atom_container_block(cluster, variant)
        self.assertEqual(block["env"], {"VLLM_ROCM_USE_AITER": "1"})
        self.assertNotIn("hf_secret_value", str(block))
        self.assertNotIn("hf_alias_secret", str(block))
        self.assertEqual(
            block["runtime"]["args"]["volumes"],
            ["/home/x:/home/x", f"/home/x/.hf:{CONTAINER_HF_TOKEN_PATH}:ro"],
        )

    def test_unset_runtime_args_leave_the_cluster_values(self):
        cluster = {"runtime": {"name": "docker", "args": {"network": "bridge", "volumes": ["/cluster:/cluster"]}}}
        block = atom_container_block(cluster, _variant())
        self.assertEqual(block["runtime"]["args"]["network"], "bridge")
        self.assertEqual(
            block["runtime"]["args"]["volumes"],
            ["/cluster:/cluster", f"/home/x/.hf:{CONTAINER_HF_TOKEN_PATH}:ro"],
        )

    def test_a_cluster_env_token_is_stripped(self):
        cluster = {
            "env": {"HF_TOKEN": "from-cluster", "KEEP_ME": "1"},
            "runtime": {"name": "docker", "args": {}},
        }
        block = atom_container_block(cluster, _variant())
        self.assertEqual(block["env"], {"KEEP_ME": "1"})
        self.assertNotIn("from-cluster", str(block))

    def test_bind_hf_token_volume_rewrites_writable_mount(self):
        block = {
            "runtime": {
                "args": {
                    "volumes": [
                        "/cluster/data:/data",
                        "/host/token:/run/secrets/hf_token",
                        "/host/token-ro:/run/secrets/hf_token:ro",
                    ]
                }
            }
        }
        bind_hf_token_volume(block, "/home/x/.hf")
        self.assertEqual(
            block["runtime"]["args"]["volumes"],
            [
                "/cluster/data:/data",
                f"/host/token:{CONTAINER_HF_TOKEN_PATH}:ro",
                f"/host/token-ro:{CONTAINER_HF_TOKEN_PATH}:ro",
            ],
        )


def _string_values(node, path=""):
    """Every string value under ``node`` with its path, skipping ``_`` comment and example keys."""
    if isinstance(node, dict):
        for key, value in node.items():
            if not str(key).startswith("_"):
                yield from _string_values(value, f"{path}.{key}" if path else str(key))
    elif isinstance(node, list):
        for index, value in enumerate(node):
            yield from _string_values(value, f"{path}[{index}]")
    elif isinstance(node, str):
        yield path, node


class TestShippedPlaceholders(unittest.TestCase):
    def test_every_value_to_fill_is_a_bare_changeme(self):
        for path in shipped_config_paths():
            raw = json.loads(path.read_text(encoding="utf-8"))
            for field, value in _string_values(raw):
                if "<changeme" in value.lower():
                    with self.subTest(config=path.name, field=field):
                        self.assertEqual(value, "<changeme>")

    def test_an_unfilled_shipped_config_fails_naming_each_field_to_fill(self):
        name = "mi355x_atom_vllm_qwen3.5-397b-a17b_fp8_distributed.json"
        with tempfile.TemporaryDirectory() as tmp:
            shutil.copy(ATOM_CONFIG_DIR / name, Path(tmp) / name)
            threshold_name = json.loads((ATOM_CONFIG_DIR / name).read_text(encoding="utf-8"))["threshold_json"]
            shutil.copy(ATOM_CONFIG_DIR / threshold_name, Path(tmp) / threshold_name)
            with self.assertRaises(ConfigError) as caught:
                load_inference_config(Path(tmp) / name, {"username": "u"}, warn=False)
        message = str(caught.exception)
        for field in ("image", "runtime.args.volumes[1]", "env.NCCL_IB_HCA", "env.NCCL_SOCKET_IFNAME"):
            self.assertIn(field, message)
        self.assertNotIn("ionic_0", message)


class TestShippedConfigs(unittest.TestCase):
    def test_every_shipped_config_loads_and_has_a_threshold_cell_for_each_run(self):
        loaded = 0
        for path in shipped_config_paths():
            for profile in shipped_profiles(path.name):
                with self.subTest(config=path.name, profile=profile):
                    variant = load_shipped(path.name, profile=profile)
                    loaded += 1
                    if not variant.threshold_json:
                        continue
                    for cell in variant.expected_cells():
                        self.assertIn(cell, variant.thresholds.cells, f"missing threshold cell {cell!r}")
        self.assertGreater(loaded, 0)

    def test_the_gpu_arch_comes_from_the_file_name(self):
        self.assertEqual(load_shipped("mi3xx_atom_qwen3.5-397b-a17b_fp8_single.json").gpu_arch, "mi3xx")
        self.assertEqual(load_shipped("mi355x_atom_kimi-k27-code_mxfp4_single.json").gpu_arch, "mi355x")

    def test_a_mi355x_mxfp4_config_gets_no_triton_env(self):
        variant = load_shipped("mi355x_atom_kimi-k27-code_mxfp4_single.json")
        self.assertNotIn("ATOM_USE_TRITON_MOE", variant.container.env)
        self.assertNotIn("ATOM_USE_TRITON_GEMM", variant.container.env)

    def test_the_drivers_come_from_the_file_dialect(self):
        cases = (
            ("mi3xx_atom_deepseek-r1_fp8_single.json", "atom"),
            ("mi3xx_atom_vllm_deepseek-r1_fp8_single.json", "vllm_atom"),
            ("mi3xx_atom_sglang_deepseek-r1_fp8_single.json", "sglang"),
        )
        for name, driver in cases:
            with self.subTest(name=name):
                self.assertEqual(load_shipped(name).atom.driver, driver)

    def test_the_multinode_config_keeps_its_topology(self):
        variant = load_shipped("mi3xx_atom_vllm_deepseek-r1_fp8_distributed.json")
        self.assertEqual((variant.server_params.nnodes, variant.server_params.pp), (2, 2))
        self.assertEqual(variant.container.env["NCCL_IB_GID_INDEX"], "3")
        self.assertNotIn("NCCL_IB_HCA", variant.container.env)
        self.assertNotIn("NCCL_SOCKET_IFNAME", variant.container.env)
        self.assertEqual(variant.benchmark_params.scaling_baseline_output_throughput, 1500)
        self.assertIn("scaling.efficiency_pct", variant.thresholds.get("ISL=512,OSL=512,TP=8,PP=2,CONC=16"))

    def test_the_mtp3_profile_enables_mtp_quality(self):
        variant = load_shipped("mi3xx_atom_deepseek-r1_fp8_single.json", profile="mtp3")
        self.assertIn("--method", variant.atom.atom_args)
        self.assertTrue(variant.accuracy.mtp_quality.enabled)
        self.assertIn("mtp.acceptance_rate", variant.thresholds.accuracy.mtp_quality)
        self.assertEqual(variant.server_params.max_model_length, 4096)
        self.assertEqual(len(variant.expected_cells()), 3)

    def test_the_accuracy_tasks_and_thresholds_load_under_lm_eval(self):
        variant = load_shipped("mi3xx_atom_deepseek-r1_fp8_single.json")
        tasks = variant.lm_eval_tasks()
        self.assertEqual(len(tasks), 9)
        self.assertEqual(tasks[0].id, "gsm8k_flex")
        self.assertIn("gsm8k.exact_match__flexible-extract", variant.lm_eval_thresholds("gsm8k_flex"))
        self.assertTrue(variant.accuracy.quant_parity.enabled)

    def test_the_gpt_oss_config_keeps_its_long_context_cell(self):
        variant = load_shipped("mi3xx_atom_vllm_gpt-oss-120b_mxfp4_single.json")
        self.assertEqual(variant.model.precision, "mxfp4")
        self.assertEqual(variant.server_params.tp, 4)
        self.assertEqual(len(variant.accuracy.custom_eval), 1)
        self.assertTrue(variant.platform.gpu_metrics_poll)

    def test_the_threshold_files_use_aligned_keys_and_bare_metrics(self):
        cell_no_pp = re.compile(r"^ISL=.*,TP=\d+,CONC=")
        for path in sorted(ATOM_CONFIG_DIR.glob("*.json")):
            if "threshold" in path.name:
                self.assertTrue(
                    path.name.startswith(("mi325x_", "mi355x_", "mi300x_")),
                    f"threshold must use a platform prefix: {path.name}",
                )
            else:
                self.assertTrue(
                    path.name.startswith(("mi3xx_", "mi355x_")),
                    f"config must use mi3xx or mi355x: {path.name}",
                )
        for path in sorted(ATOM_CONFIG_DIR.glob("*threshold*.json")):
            text = path.read_text(encoding="utf-8")
            self.assertNotIn("client.", text, path.name)
            self.assertNotIn("NNODES=", text, path.name)

            def walk(obj):
                if isinstance(obj, dict):
                    for key, value in obj.items():
                        if isinstance(key, str) and key.startswith("ISL="):
                            self.assertIn(",PP=", key, f"{path.name}: {key}")
                            self.assertFalse(cell_no_pp.match(key), f"{path.name}: {key}")
                        walk(value)
                elif isinstance(obj, list):
                    for item in obj:
                        walk(item)

            walk(json.loads(text))


if __name__ == "__main__":
    unittest.main()
