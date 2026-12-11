'''
Copyright 2025 Advanced Micro Devices, Inc.
All rights reserved.

Unit tests for the support-matrix compatibility gate. All cluster access is
mocked via a fake handle whose .exec() returns canned per-host output.
'''

import json
import os
import unittest
from unittest.mock import MagicMock, patch

from cvs.lib.support_matrix import support_matrix_lib as sm
from cvs.parsers.schemas import InferenceVariantConfig


def _handle(arch_text, rocm_text, hosts=("node0",)):
    """A fake orchestrator handle: .exec(cmd) -> {host: output}.

    The arch probe contains 'rocm-smi'; the ROCm probe does not.
    """
    handle = MagicMock()

    def _exec(cmd, *args, **kwargs):
        if "rocm-smi" in cmd:
            return {host: arch_text for host in hosts}
        return {host: rocm_text for host in hosts}

    handle.exec.side_effect = _exec
    return handle


class VersionTests(unittest.TestCase):
    def test_parse_variants(self):
        self.assertEqual(sm.parse_version("7.0"), (7, 0, 0))
        self.assertEqual(sm.parse_version("6.4.0-123"), (6, 4, 0))
        self.assertEqual(sm.parse_version("6.4.1"), (6, 4, 1))
        self.assertIsNone(sm.parse_version(""))
        self.assertIsNone(sm.parse_version(None))

    def test_ordering(self):
        self.assertTrue(sm.parse_version("6.4.1") < sm.parse_version("7.0"))
        self.assertTrue(sm.parse_version("7.0") >= sm.parse_version("7.0.0"))


class ArchTests(unittest.TestCase):
    def test_normalize(self):
        self.assertEqual(sm.normalize_arch("MI325"), "mi325x")
        self.assertEqual(sm.normalize_arch("mi355"), "mi355x")
        self.assertEqual(sm.normalize_arch("mi300x"), "mi300x")
        self.assertEqual(sm.normalize_arch(" Mi350 "), "mi350x")


class EnvSwitchTests(unittest.TestCase):
    def test_default_is_enforce(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertTrue(sm.gate_enforced())

    def test_on_values_enforce(self):
        for val in ("1", "ON", "on", "TRUE", "true", "yes"):
            with patch.dict(os.environ, {sm.GATE_ENV: val}, clear=True):
                self.assertTrue(sm.gate_enforced(), val)

    def test_off_values_disable(self):
        for val in ("0", "OFF", "off", "FALSE", "false", "disabled"):
            with patch.dict(os.environ, {sm.GATE_ENV: val}, clear=True):
                self.assertFalse(sm.gate_enforced(), val)


class ExtractRocmTests(unittest.TestCase):
    def test_version_file_text(self):
        self.assertEqual(sm._extract_rocm_version("6.4.0-123\n"), "6.4.0")

    def test_amd_smi_json(self):
        self.assertEqual(sm._extract_rocm_version('[{"rocm_version": "7.0.0"}]'), "7.0.0")

    def test_empty(self):
        self.assertIsNone(sm._extract_rocm_version(""))


class ConfidentArchTests(unittest.TestCase):
    def test_marketing_names(self):
        self.assertEqual(sm._confident_arch("Card series: AMD Instinct MI355X"), "mi355x")
        self.assertEqual(sm._confident_arch("AMD Instinct MI300X"), "mi300x")
        self.assertEqual(sm._confident_arch("Market Name: Instinct MI325X"), "mi325x")

    def test_device_id_fallback(self):
        self.assertEqual(sm._confident_arch("Device ID: 0x75a0\nGFX Version: gfx950"), "mi350x")

    def test_unrecognized_is_none_not_mi300x(self):
        # A banner or an arch the parser does not know must NOT become mi300x.
        self.assertIsNone(sm._confident_arch("============ ROCm System Management ============"))
        self.assertIsNone(sm._confident_arch("Device ID: 0x9999"))
        self.assertIsNone(sm._confident_arch(""))


class DetectPlatformTests(unittest.TestCase):
    def test_detects_arch_and_rocm(self):
        handle = _handle("Card series: AMD Instinct MI355X", "7.0.0-42", hosts=("n0", "n1"))
        platform = sm.detect_platform(handle)
        self.assertEqual(platform["n0"], {"arch": "mi355x", "rocm": "7.0.0"})
        self.assertEqual(platform["n1"]["arch"], "mi355x")

    def test_missing_outputs(self):
        handle = _handle("", "", hosts=("n0",))
        platform = sm.detect_platform(handle)
        self.assertIsNone(platform["n0"]["arch"])
        self.assertIsNone(platform["n0"]["rocm"])

    def test_probe_passes_timeout(self):
        handle = _handle("AMD Instinct MI300X", "7.0.0")
        sm.detect_platform(handle)
        self.assertTrue(all("timeout" in c.kwargs for c in handle.exec.call_args_list))

    def test_probe_suppresses_console_echo(self):
        # The probes dump rocm-smi -a / amd-smi for every GPU on every node; the
        # library parses that itself, so it must not be echoed to the console/log.
        handle = _handle("AMD Instinct MI300X", "7.0.0")
        sm.detect_platform(handle)
        self.assertTrue(all(c.kwargs.get("print_console") is False for c in handle.exec.call_args_list))


_ENTRY = {
    "unsupported_gpu_arch": ["mi300x"],
    "required_rocm_min_version": "7.0",
    "required_rocm_max_version": "",
    "unsupported_params": {"precision": {"mxfp4": ["mi300x", "mi325x"]}},
}


class EvaluateTests(unittest.TestCase):
    def test_model_level_arch_deny(self):
        violations, _ = sm.evaluate(_ENTRY, {}, {"n0": {"arch": "mi300x", "rocm": "7.0"}})
        self.assertTrue(any("not supported for this model" in v for v in violations))

    def test_precision_deny(self):
        violations, _ = sm.evaluate(_ENTRY, {"precision": ["mxfp4"]}, {"n0": {"arch": "mi325x", "rocm": "7.0"}})
        self.assertTrue(any("precision=mxfp4 is not supported on mi325x" in v for v in violations))

    def test_precision_supported_elsewhere(self):
        violations, _ = sm.evaluate(_ENTRY, {"precision": ["mxfp4", "bf16"]}, {"n0": {"arch": "mi355x", "rocm": "7.0"}})
        self.assertEqual(violations, [])

    def test_rocm_below_min(self):
        violations, _ = sm.evaluate(_ENTRY, {}, {"n0": {"arch": "mi355x", "rocm": "6.4.0"}})
        self.assertTrue(any("below the required minimum" in v for v in violations))

    def test_rocm_above_max(self):
        entry = dict(_ENTRY, required_rocm_max_version="7.0", unsupported_gpu_arch=[])
        violations, _ = sm.evaluate(entry, {}, {"n0": {"arch": "mi355x", "rocm": "7.1.0"}})
        self.assertTrue(any("above the supported maximum" in v for v in violations))

    def test_rocm_range_is_inclusive_at_both_bounds(self):
        # The [min, max] contract is inclusive: ROCm exactly at min or max passes.
        entry = {
            "unsupported_gpu_arch": [],
            "required_rocm_min_version": "7.0.0",
            "required_rocm_max_version": "7.2.0",
            "unsupported_params": {},
        }
        at_min, _ = sm.evaluate(entry, {}, {"n0": {"arch": "mi355x", "rocm": "7.0.0"}})
        at_max, _ = sm.evaluate(entry, {}, {"n0": {"arch": "mi355x", "rocm": "7.2.0"}})
        self.assertEqual(at_min, [])
        self.assertEqual(at_max, [])

    def test_multinode_reports_per_node_violation(self):
        # node-0 is fine, node-1 is a denied arch: only node-1 is reported, by name.
        platform = {"n0": {"arch": "mi355x", "rocm": "7.0"}, "n1": {"arch": "mi300x", "rocm": "7.0"}}
        violations, _ = sm.evaluate(_ENTRY, {}, platform)
        self.assertTrue(any(v.startswith("n1:") and "not supported for this model" in v for v in violations))
        self.assertFalse(any(v.startswith("n0:") for v in violations))

    def test_undetected_arch_is_violation(self):
        violations, _ = sm.evaluate(_ENTRY, {"precision": ["mxfp4"]}, {"n0": {"arch": None, "rocm": "7.0"}})
        self.assertTrue(any("could not detect a supported GPU arch" in v for v in violations))

    def test_undetected_rocm_is_warning_only(self):
        entry = {"required_rocm_min_version": "7.0", "unsupported_gpu_arch": [], "unsupported_params": {}}
        violations, warnings = sm.evaluate(entry, {}, {"n0": {"arch": "mi355x", "rocm": None}})
        self.assertEqual(violations, [])
        self.assertTrue(any("could not detect ROCm" in w for w in warnings))


class ServedModelNameTests(unittest.TestCase):
    def test_model_object_with_id(self):
        vc = MagicMock(spec=["model"])
        vc.model = MagicMock(spec=["id"])
        vc.model.id = "llama-3.1-8b"
        self.assertEqual(sm.served_model_name(vc), "llama-3.1-8b")

    def test_server_params_dict(self):
        vc = MagicMock(spec=["model", "server_params"])
        vc.model = None
        vc.server_params = {"model": "openai/gpt-oss-120b"}
        self.assertEqual(sm.served_model_name(vc), "openai/gpt-oss-120b")

    def test_inference_dict_model(self):
        vc = MagicMock(spec=["model", "server_params", "inference"])
        vc.model = None
        vc.server_params = None
        vc.inference = {"model": "deepseek-ai/DeepSeek-R1-0528"}
        self.assertEqual(sm.served_model_name(vc), "deepseek-ai/DeepSeek-R1-0528")

    def test_model_repo_path_is_ignored(self):
        # model_repo is a filesystem path, not a model id, so it is not used.
        vc = MagicMock(spec=["model", "server_params", "inference"])
        vc.model = None
        vc.server_params = None
        vc.inference = {"model_repo": "/data/models/FLUX.1-dev"}
        self.assertEqual(sm.served_model_name(vc), "")

    def test_top_level_model_name(self):
        vc = MagicMock(spec=["model_name"])
        vc.model_name = "llama3.1_8B"
        self.assertEqual(sm.served_model_name(vc), "llama3.1_8B")

    def test_top_level_hf_model_id(self):
        vc = MagicMock(spec=["hf_model_id"])
        vc.hf_model_id = "meta-llama/Llama-3.1-8B"
        self.assertEqual(sm.served_model_name(vc), "meta-llama/Llama-3.1-8B")

    def test_train_params_model_name(self):
        vc = MagicMock(spec=["train_params"])
        vc.train_params = {"model_name": "deepseek_v2_lite"}
        self.assertEqual(sm.served_model_name(vc), "deepseek_v2_lite")

    def test_none_found(self):
        vc = MagicMock(spec=[])
        self.assertEqual(sm.served_model_name(vc), "")


MXFP4_ID = "amd/DeepSeek-R1-0528-MXFP4"
WEIGHTS_PATH = "/models/DeepSeek-R1-0528"


CELL = "ISL=1024,OSL=1024,TP=8,PP=1,CONC=16"


def _inference_variant(model, hf_id=None):
    raw = {
        "enforce_thresholds": True,
        "threshold_json": "threshold.json",
        "paths": {"shared_fs": "/home/u", "models_dir": "/models", "log_dir": "/home/u/LOGS", "hf_token_file": "/t"},
        "container": {
            "name": "vllm_test",
            "image": "rocm/vllm:latest",
            "env": {},
            "runtime": {"name": "docker", "args": {"volumes": ["/data:/models:ro"]}},
        },
        "server_params": {"model": model, "tp": 8},
        "benchmark_params": {"num_prompts": 320},
        "sweeps": {CELL: {}},
        "runs": [CELL],
        "thresholds": {CELL: {"output_throughput": {"kind": "min", "value": 100}}},
    }
    if hf_id is not None:
        raw["hf_id"] = hf_id
    return InferenceVariantConfig.model_validate(raw)


class ServedModelNameHfIdTests(unittest.TestCase):
    def setUp(self):
        self.matrix = sm.load_matrix("inference")

    def test_hf_id_wins_over_weights_path(self):
        name = sm.served_model_name(_inference_variant(WEIGHTS_PATH, hf_id=MXFP4_ID))
        self.assertEqual(name, MXFP4_ID)
        entry = sm.find_model_entry(self.matrix, "vllm", name)
        self.assertIs(entry, self.matrix["frameworks"]["vllm"]["models"]["deepseek-r1-0528-mxfp4"])

    def test_unset_hf_id_keeps_todays_lookup(self):
        self.assertEqual(sm.served_model_name(_inference_variant(WEIGHTS_PATH)), WEIGHTS_PATH)

    def test_unmatched_hf_id_does_not_fall_back(self):
        # The served model matches an entry; an hf_id that matches none must still win.
        self.assertIsNotNone(sm.find_model_entry(self.matrix, "vllm", MXFP4_ID))
        name = sm.served_model_name(_inference_variant(MXFP4_ID, hf_id="acme/not-a-real-model"))
        self.assertEqual(name, "acme/not-a-real-model")
        self.assertIsNone(sm.find_model_entry(self.matrix, "vllm", name))

    def test_nested_hf_id_is_ignored(self):
        vc = MagicMock(spec=["server_params"])
        vc.server_params = {"hf_id": MXFP4_ID}
        self.assertEqual(sm.served_model_name(vc), "")


class FindEntryTests(unittest.TestCase):
    def setUp(self):
        self.matrix = sm.load_matrix("training")

    def test_by_key(self):
        self.assertIsNotNone(sm.find_model_entry(self.matrix, "jaxmaxtext", "llama-3.1-8b"))

    def test_by_alias(self):
        matrix = {"frameworks": {"jaxmaxtext": {"models": {"llama-3.1-8b": {"aliases": ["meta-llama/Llama-3.1-8B"]}}}}}
        self.assertIsNotNone(sm.find_model_entry(matrix, "jaxmaxtext", "meta-llama/Llama-3.1-8B"))
        self.assertIsNotNone(sm.find_model_entry(matrix, "JaxMaxText", "LLAMA-3.1-8B"))

    def test_absent_model(self):
        self.assertIsNone(sm.find_model_entry(self.matrix, "jaxmaxtext", "no-such-model"))

    def test_absent_framework(self):
        self.assertIsNone(sm.find_model_entry(self.matrix, "nope", "llama-3.1-8b"))

    def test_matches_config_spellings(self):
        # The strings the suites actually pass: megatron llama3.1_8B, torchtitan
        # llama3_1_8b, and the jaxmaxtext MaxText preset alias deepseek2-16b.
        self.assertIsNotNone(sm.find_model_entry(self.matrix, "megatron", "llama3.1_8B"))
        self.assertIsNotNone(sm.find_model_entry(self.matrix, "torchtitan", "llama3_1_8b"))
        self.assertIsNotNone(sm.find_model_entry(self.matrix, "jaxmaxtext", "deepseek2-16b"))

    def test_matches_path_basename(self):
        self.assertIsNotNone(sm.find_model_entry(self.matrix, "jaxmaxtext", "/root/models/Llama-3.1-8B"))


class ModelNamesTests(unittest.TestCase):
    MATRIX = {
        "frameworks": {"vllm": {"models": {"llama-3.3-70b-fp8": {"aliases": ["amd/Llama-3.3-70B-FP8", "llama33-70b"]}}}}
    }

    def test_find_model_key(self):
        self.assertEqual(sm.find_model_key(self.MATRIX, "VLLM", "/models/Llama-3.3-70B-FP8"), "llama-3.3-70b-fp8")
        self.assertIsNone(sm.find_model_key(self.MATRIX, "vllm", "other"))
        self.assertIsNone(sm.find_model_key(self.MATRIX, None, "llama33-70b"))
        self.assertIsNone(sm.find_model_key({}, "vllm", "llama33-70b"))

    def test_listed_model_takes_the_key_and_every_alias(self):
        label, names = sm.model_names(self.MATRIX, "vllm", {"model": {"id": "amd/Llama-3.3-70B-FP8"}})
        self.assertEqual(label, "llama-3.3-70b-fp8")
        self.assertEqual(names, {"llama3370bfp8", "llama3370b"})

    def test_unlisted_model_takes_its_lower_cased_basename(self):
        label, names = sm.model_names(self.MATRIX, "vllm", {"model_name": "<changeme> /root/models/DeepSeek-R1"})
        self.assertEqual((label, names), ("deepseek-r1", {"deepseekr1"}))
        self.assertEqual(sm.model_names({}, None, {"model_id": "Org/Name"}), ("name", {"name"}))

    def test_config_without_a_model(self):
        self.assertEqual(sm.model_names(self.MATRIX, "vllm", {"rccl": {}}), ("", set()))

    TRAINING = {
        "frameworks": {
            "jaxmaxtext": {"models": {"llama-3.3-70b": {}, "llama-3.1-8b": {"aliases": ["llama31-8b"]}}},
            "pytorch_vision": {"models": {"vim_small": {}, "resnet50": {}}},
        }
    }

    def test_unlisted_served_name_falls_back_to_a_listed_nested_model_name(self):
        config = {
            "train_params": {
                "hf_model_id": "NousResearch/Meta-Llama-3-70B",
                "maxtext_config": {"model_name": "llama3.3-70b"},
            }
        }
        self.assertEqual(sm.model_names(self.TRAINING, "jaxmaxtext", config), ("llama-3.3-70b", {"llama3370b"}))

    def test_listed_served_name_wins_over_other_model_fields(self):
        config = {"model_id": "llama-3.1-8b", "train_params": {"maxtext_config": {"model_name": "llama3.3-70b"}}}
        self.assertEqual(sm.model_names(self.TRAINING, "jaxmaxtext", config), ("llama-3.1-8b", {"llama318b"}))

    def test_every_listed_sweep_model_labels_the_config(self):
        config = {
            "model": {"model_id": "hustvl/Vim-small-midclstok"},
            "training": {
                "sweeps": [{"model": "vim_small"}, {"model": "resnet50"}, {"model": "vim_small"}, {"model": "other"}]
            },
        }
        self.assertEqual(
            sm.model_names(self.TRAINING, "pytorch_vision", config), ("vim_small,resnet50", {"vimsmall", "resnet50"})
        )

    def test_no_listed_name_anywhere_keeps_the_served_basename(self):
        config = {"model_id": "Org/Unknown-Model", "training": {"sweeps": [{"model": "other"}]}}
        self.assertEqual(sm.model_names(self.TRAINING, "pytorch_vision", config), ("unknown-model", {"unknownmodel"}))


# Suites that pass a model to run_support_matrix_gate; their sample configs must list a
# model the matrix knows, or `cvs config list -l model=` misses configs the gate checks.
GATED_SUITES = {
    "inference": ("vllm",),
    "training": ("jaxmaxtext", "megatron", "pytorch_training", "pytorch_vision", "torchtitan"),
}


class ShippedConfigModelTests(unittest.TestCase):
    def test_gated_sample_configs_list_a_matrix_model(self):
        config_dir = os.path.join(os.path.dirname(sm.__file__), "..", "..", "input", "config_file")
        for category, frameworks in GATED_SUITES.items():
            matrix = sm.load_matrix(category)
            for framework in frameworks:
                folder = os.path.join(config_dir, category, framework)
                for name in sorted(os.listdir(folder)):
                    if not name.endswith(".json") or name.endswith("threshold.json"):
                        continue
                    with open(os.path.join(folder, name)) as f:
                        config = json.load(f)
                    label, _ = sm.model_names(matrix, framework, config)
                    with self.subTest(config=f"{category}/{framework}/{name}", label=label):
                        models = sm._framework_models(matrix, framework)
                        self.assertTrue(label and all(key in models for key in label.split(",")))


class LoadMatrixValidationTests(unittest.TestCase):
    def test_real_files_load(self):
        self.assertIn("jaxmaxtext", sm.load_matrix("training")["frameworks"])
        self.assertIn("vllm", sm.load_matrix("inference")["frameworks"])

    def test_unknown_arch_token_rejected(self):
        bad = {
            "schema_version": 1,
            "known_arch_tokens": ["mi300x"],
            "frameworks": {"f": {"models": {"m": {"unsupported_gpu_arch": ["mi999x"]}}}},
        }
        with patch("builtins.open"), patch("json.load", return_value=bad):
            with self.assertRaises(ValueError):
                sm.load_matrix("training")

    def test_wrong_schema_version_rejected(self):
        # A future v2 data file must not be silently consumed by v1 code.
        future = {"schema_version": 2, "frameworks": {}}
        with patch("builtins.open"), patch("json.load", return_value=future):
            with self.assertRaises(ValueError):
                sm.load_matrix("training")

    def test_missing_schema_version_rejected(self):
        with patch("builtins.open"), patch("json.load", return_value={"frameworks": {}}):
            with self.assertRaises(ValueError):
                sm.load_matrix("training")


class RunGateTests(unittest.TestCase):
    def test_absent_model_allows(self):
        handle = _handle("MI300X", "7.14.0")
        with patch.dict(os.environ, {}, clear=True):
            result = sm.run_support_matrix_gate("training", "jaxmaxtext", "no-such", {}, handle)
        self.assertTrue(result.passed)
        self.assertTrue(result.not_in_matrix)
        handle.exec.assert_not_called()

    def test_empty_model_warns_and_allows(self):
        # A blank model name (config key rename / schema drift) must warn, not pass silently.
        handle = _handle("MI300X", "7.14.0")
        with patch.dict(os.environ, {}, clear=True):
            with self.assertLogs(sm.log, level="WARNING") as cm:
                result = sm.run_support_matrix_gate("training", "jaxmaxtext", "", {}, handle)
        self.assertTrue(result.passed)
        self.assertTrue(result.not_in_matrix)
        self.assertTrue(any("no model name resolved" in line for line in cm.output))

    def test_supported_passes(self):
        handle = _handle("AMD Instinct MI355X", "7.14.0")
        with patch.dict(os.environ, {}, clear=True):
            result = sm.run_support_matrix_gate(
                "training", "jaxmaxtext", "llama-3.1-8b", {"precision": ["mxfp4", "bf16"]}, handle
            )
        self.assertTrue(result.passed)
        self.assertEqual(result.violations, [])

    def test_violation_enforced_blocks(self):
        handle = _handle("AMD Instinct MI300X", "7.14.0")
        with patch.dict(os.environ, {sm.GATE_ENV: "ON"}, clear=True):
            result = sm.run_support_matrix_gate(
                "training", "jaxmaxtext", "llama-3.1-8b", {"precision": ["mxfp4"]}, handle
            )
        self.assertFalse(result.passed)
        self.assertTrue(result.violations)

    def test_violation_disabled_continues(self):
        handle = _handle("AMD Instinct MI300X", "7.14.0")
        with patch.dict(os.environ, {sm.GATE_ENV: "OFF"}, clear=True):
            result = sm.run_support_matrix_gate(
                "training", "jaxmaxtext", "llama-3.1-8b", {"precision": ["mxfp4"]}, handle
            )
        self.assertTrue(result.passed)
        self.assertTrue(result.violations)

    def test_normalized_model_spelling_blocks(self):
        # A different separator spelling of the model still matches the entry.
        handle = _handle("AMD Instinct MI300X", "7.14.0")
        with patch.dict(os.environ, {sm.GATE_ENV: "ON"}, clear=True):
            result = sm.run_support_matrix_gate(
                "training", "jaxmaxtext", "LLAMA3_1_8B", {"precision": ["mxfp4"]}, handle
            )
        self.assertFalse(result.passed)

    def test_undetected_gpu_fails_when_enforced(self):
        handle = _handle("==== ROCm System Management ====", "7.0.0")
        with patch.dict(os.environ, {sm.GATE_ENV: "ON"}, clear=True):
            result = sm.run_support_matrix_gate(
                "training", "jaxmaxtext", "llama-3.1-8b", {"precision": ["bf16"]}, handle
            )
        self.assertFalse(result.passed)
        self.assertTrue(any("could not detect" in v for v in result.violations))

    def test_matrix_load_failure_fails_when_enforced(self):
        handle = _handle("AMD Instinct MI300X", "7.0.0")
        with patch.object(sm, "load_matrix", side_effect=ValueError("bad json")):
            with patch.dict(os.environ, {sm.GATE_ENV: "ON"}, clear=True):
                self.assertFalse(
                    sm.run_support_matrix_gate("training", "jaxmaxtext", "llama-3.1-8b", {}, handle).passed
                )
            with patch.dict(os.environ, {sm.GATE_ENV: "OFF"}, clear=True):
                self.assertTrue(sm.run_support_matrix_gate("training", "jaxmaxtext", "llama-3.1-8b", {}, handle).passed)


if __name__ == "__main__":
    unittest.main()
