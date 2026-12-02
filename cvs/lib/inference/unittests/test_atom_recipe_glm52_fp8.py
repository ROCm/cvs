'''
Copyright 2026 Advanced Micro Devices, Inc.
All rights reserved.

Behavior checks for the GLM-5.2-FP8 recipe stems.
'''

import unittest

from cvs.lib.inference.atom.unittests.shipped_configs import load_shipped


class TestAtomRecipeGlm52Fp8(unittest.TestCase):
    def test_native_perf_omits_mtp(self):
        variant = load_shipped("mi3xx_atom_glm-5.2_fp8_single.json")
        self.assertEqual(variant.atom.driver, "atom")
        self.assertEqual(variant.model.id, "zai-org/GLM-5.2-FP8")
        self.assertEqual(variant.gpu_arch, "mi3xx")
        self.assertEqual(variant.server_params.tp, 8)
        self.assertNotIn("--method", variant.atom.atom_args)
        self.assertFalse(variant.enforce_thresholds)
        self.assertEqual(variant.container.env["AITER_QUICK_REDUCE_QUANTIZATION"], "INT4")
        for cell in variant.expected_cells():
            self.assertIn(cell, variant.thresholds.cells)

    def test_native_mtp3_adds_three_speculative_tokens(self):
        variant = load_shipped("mi3xx_atom_glm-5.2_fp8_single.json", profile="mtp3")
        args = variant.atom.atom_args
        self.assertEqual(variant.model.id, "zai-org/GLM-5.2-FP8")
        self.assertEqual(args[args.index("--method") + 1], "mtp")
        self.assertEqual(args[args.index("--num-speculative-tokens") + 1], "3")

    def test_vllm_single_and_distributed_topology(self):
        single = load_shipped("mi3xx_atom_vllm_glm-5.2_fp8_single.json")
        distributed = load_shipped("mi3xx_atom_vllm_glm-5.2_fp8_distributed.json")
        self.assertEqual(single.server_params.nnodes or 1, 1)
        self.assertEqual(single.server_params.pp, 1)
        self.assertEqual(distributed.server_params.nnodes, 2)
        self.assertEqual(distributed.server_params.pp, 2)
        self.assertEqual(single.server_params.tp, distributed.server_params.tp)
        self.assertIn("ptpc_fp8", single.server_params.engine_args["additional_config"])

    def test_sglang_single_and_distributed_topology(self):
        sglang = load_shipped("mi3xx_atom_sglang_glm-5.2_fp8_single.json")
        sglang_pp = load_shipped("mi3xx_atom_sglang_glm-5.2_fp8_distributed.json")
        self.assertEqual(sglang.atom.driver, "sglang")
        self.assertEqual(sglang.server_params.nnodes or 1, 1)
        self.assertEqual(sglang_pp.server_params.nnodes, 2)
        self.assertEqual(sglang_pp.server_params.pp, 2)
        self.assertEqual(
            sglang.container.env["SGLANG_EXTERNAL_MODEL_PACKAGE"],
            "atom.plugin.sglang.models",
        )
        for stem in (sglang, sglang_pp):
            args = stem.atom.sglang_args
            self.assertEqual(args[args.index("--context-length") + 1], "16384")


if __name__ == "__main__":
    unittest.main()
