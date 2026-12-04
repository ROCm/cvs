'''
Copyright 2025 Advanced Micro Devices, Inc.
All rights reserved.

Unit tests for ATOM server-reuse helpers and sweep parametrization.
'''

import unittest
from types import SimpleNamespace

from cvs.lib.inference.atom.atom_config_loader import (
    expand_sweep_parametrize,
    run_cells,
    server_session_key,
)
from cvs.lib.inference.atom.atom_parsing import METRIC_TIER_ORDER


def _variant(*, model_id="model-a", driver="atom", runs=(), engine_args=None, **server_kw):
    server = {"tp": 8, "pp": 1, "nnodes": None, "master_port": 29501, "engine_args": engine_args or {}}
    server.update(server_kw)
    return SimpleNamespace(
        model=SimpleNamespace(id=model_id),
        atom=SimpleNamespace(driver=driver, atom_args=["-tp", "8"], sglang_args=["--tp", "8"], master_addr=""),
        server_params=SimpleNamespace(**server),
        runs=list(runs),
    )


class TestServerSessionKey(unittest.TestCase):
    def test_differs_for_model(self):
        k1 = server_session_key(_variant(model_id="model-a"), 1024, 1024)
        k2 = server_session_key(_variant(model_id="model-b"), 1024, 1024)
        self.assertNotEqual(k1, k2)

    def test_differs_for_shape(self):
        variant = _variant()
        self.assertNotEqual(
            server_session_key(variant, "1024", "1024"),
            server_session_key(variant, "2048", "2048"),
        )

    def test_same_for_the_same_server_and_shape(self):
        self.assertEqual(
            server_session_key(_variant(), 1024, 1024),
            server_session_key(_variant(), "1024", "1024"),
        )

    def test_differs_for_topology(self):
        self.assertNotEqual(
            server_session_key(_variant(), 1024, 1024),
            server_session_key(_variant(nnodes=2, pp=2), 1024, 1024),
        )

    def test_vllm_atom_keys_on_engine_args(self):
        one = _variant(driver="vllm_atom", engine_args={"kv_cache_dtype": "fp8"})
        other = _variant(driver="vllm_atom", engine_args={"kv_cache_dtype": "bf16"})
        self.assertNotEqual(server_session_key(one, 1, 1), server_session_key(other, 1, 1))

    def test_a_native_driver_keys_on_its_own_tokens(self):
        atom = _variant(driver="atom")
        sglang = _variant(driver="sglang")
        self.assertEqual(server_session_key(atom, 1, 1)[4], ("-tp", "8"))
        self.assertEqual(server_session_key(sglang, 1, 1)[4], ("--tp", "8"))


class TestRunCells(unittest.TestCase):
    def test_runs_become_cases_and_ids_in_order(self):
        variant = _variant(
            runs=[
                "ISL=1024,OSL=1024,TP=8,PP=1,CONC=128",
                "ISL=1024,OSL=1024,TP=8,PP=1,CONC=256",
                "ISL=128,OSL=32,TP=8,PP=1,CONC=1",
            ]
        )
        cases, ids = run_cells(variant)
        self.assertEqual(ids, ["isl1024_osl1024-conc128", "isl1024_osl1024-conc256", "isl128_osl32-conc1"])
        self.assertEqual(cases[0], ({"name": "isl1024_osl1024", "isl": "1024", "osl": "1024"}, 128))
        self.assertEqual(cases[2][1], 1)


class TestExpandSweepParametrize(unittest.TestCase):
    def test_metric_tier_expansion_multiplies_cases(self):
        variant = _variant(runs=["ISL=1024,OSL=1024,TP=8,PP=1,CONC=128"])
        argnames, argvalues, ids = expand_sweep_parametrize(variant, ("metric_tier",))
        self.assertEqual(argnames, "seq_combo,concurrency,metric_tier")
        self.assertEqual(len(argvalues), len(METRIC_TIER_ORDER))
        self.assertEqual(len(ids), len(METRIC_TIER_ORDER))
        self.assertEqual(ids[0], "isl1024_osl1024-conc128-throughput")

    def test_inference_only_parametrize_without_metric_tier(self):
        variant = _variant(runs=["ISL=1024,OSL=1024,TP=8,PP=1,CONC=128", "ISL=1024,OSL=1024,TP=8,PP=1,CONC=256"])
        _, argvalues, ids = expand_sweep_parametrize(variant, ("seq_combo", "concurrency"))
        self.assertEqual(len(argvalues), 2)
        self.assertEqual(ids, ["isl1024_osl1024-conc128", "isl1024_osl1024-conc256"])

    def test_no_spec_for_other_fixtures(self):
        variant = _variant(runs=["ISL=1024,OSL=1024,TP=8,PP=1,CONC=128"])
        self.assertIsNone(expand_sweep_parametrize(variant, ("accuracy_task",)))


if __name__ == "__main__":
    unittest.main()
