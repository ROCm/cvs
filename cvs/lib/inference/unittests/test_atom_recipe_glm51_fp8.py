'''
Copyright 2026 Advanced Micro Devices, Inc.
All rights reserved.

Behavior checks for the GLM-5.1-FP8 vLLM recipe stems.
'''

import unittest

from cvs.lib.inference.atom.unittests.shipped_configs import load_shipped


class TestAtomRecipeGlm51Fp8(unittest.TestCase):
    def test_vllm_single_uses_recipe_checkpoint_and_tp8(self):
        variant = load_shipped("mi3xx_atom_vllm_glm-5.1_fp8_single.json")
        server = variant.server_params
        self.assertEqual(variant.atom.driver, "vllm_atom")
        self.assertEqual(variant.model.id, "zai-org/GLM-5.1-FP8")
        self.assertEqual(variant.gpu_arch, "mi3xx")
        self.assertEqual(server.tp, 8)
        self.assertEqual(server.pp, 1)
        self.assertEqual(server.nnodes or 1, 1)
        self.assertEqual(server.engine_args["kv_cache_dtype"], "fp8")
        self.assertEqual(server.engine_args["gpu_memory_utilization"], "0.9")
        self.assertTrue(server.engine_args["trust_remote_code"])
        self.assertEqual(variant.container.env["AITER_QUICK_REDUCE_QUANTIZATION"], "INT4")
        for cell in variant.expected_cells():
            self.assertIn(cell, variant.thresholds.cells)
        self.assertFalse(variant.enforce_thresholds)

    def test_vllm_distributed_keeps_tp8_and_pp2(self):
        variant = load_shipped("mi3xx_atom_vllm_glm-5.1_fp8_distributed.json")
        server = variant.server_params
        self.assertEqual(variant.atom.driver, "vllm_atom")
        self.assertEqual(variant.model.id, "zai-org/GLM-5.1-FP8")
        self.assertEqual(server.tp, 8)
        self.assertEqual(server.pp, 2)
        self.assertEqual(server.nnodes, 2)
        self.assertFalse(variant.enforce_thresholds)
        for cell in variant.expected_cells():
            self.assertIn(",PP=2,", cell)
            self.assertIn(cell, variant.thresholds.cells)


if __name__ == "__main__":
    unittest.main()
