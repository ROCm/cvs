import unittest
from types import SimpleNamespace
from unittest import mock

import pytest

from cvs.lib.inference import vllm_wide_ep
from cvs.lib.inference.vllm_disagg_job import VllmDisaggJob
from cvs.lib.inference.vllm_job import VllmJob
from cvs.tests.inference.vllm import _common

_REQUEST = SimpleNamespace(node=SimpleNamespace(nodeid="vllm_disagg_distributed.py::test_discover_topology"))


class _Orch:
    def __init__(self, outputs):
        self.outputs = outputs
        self.calls = []

    def exec(self, cmd, hosts=None, **kwargs):
        self.calls.append((cmd, hosts, kwargs))
        return {host: self.outputs[host] for host in hosts}


class _Lifecycle:
    def __init__(self):
        self.failed = False
        self.recorded = []

    def record(self, nodeid, label, value, unit="s"):
        self.recorded.append(label)


def _variant(tp=8, pp=1, suite="disaggregated"):
    return SimpleNamespace(server_params=SimpleNamespace(tp=tp, pp=pp, ep=False, dp=1), _suite=suite)


class TestNewJob(unittest.TestCase):
    def test_disaggregated_variant_gets_the_disaggregated_job(self):
        with mock.patch.object(_common, "VllmDisaggJob") as disagg, mock.patch.object(_common, "VllmJob") as plain:
            _common._new_job("orch", _variant(), isl="1")
        disagg.assert_called_once_with(orch="orch", variant=mock.ANY, isl="1")
        plain.assert_not_called()

    def test_other_variants_get_the_plain_job(self):
        for suite in ("single", "distributed"):
            with self.subTest(suite=suite):
                with (
                    mock.patch.object(_common, "VllmDisaggJob") as disagg,
                    mock.patch.object(_common, "VllmJob") as plain,
                ):
                    _common._new_job("orch", _variant(suite=suite), isl="1")
                plain.assert_called_once_with(orch="orch", variant=mock.ANY, isl="1")
                disagg.assert_not_called()

    def test_job_classes_are_the_real_ones(self):
        self.assertIs(_common.VllmDisaggJob, VllmDisaggJob)
        self.assertIs(_common.VllmJob, VllmJob)


class TestDisaggGpuCheck(unittest.TestCase):
    def test_each_role_is_checked_on_its_own_hosts(self):
        orch = _Orch({"p0": "VLLM_GPUS=8\n", "d0": "VLLM_GPUS=8\n"})
        lifecycle = _Lifecycle()
        _common._check_disagg_gpus(orch, _variant(), (("p0",), ("d0",)), lifecycle, _REQUEST)
        self.assertEqual(
            [(call[0], call[1]) for call in orch.calls],
            [(vllm_wide_ep.GPU_COUNT_CMD, ["p0"]), (vllm_wide_ep.GPU_COUNT_CMD, ["d0"])],
        )
        self.assertFalse(lifecycle.failed)
        self.assertEqual(lifecycle.recorded, ["topology_discovery"])

    def test_a_short_role_fails_and_names_the_role(self):
        orch = _Orch({"p0": "VLLM_GPUS=8\n", "d0": "VLLM_GPUS=4\n"})
        lifecycle = _Lifecycle()
        with self.assertRaises(pytest.fail.Exception) as ctx:
            _common._check_disagg_gpus(orch, _variant(), (("p0",), ("d0",)), lifecycle, _REQUEST)
        message = str(ctx.exception)
        self.assertIn("decode: d0: sees 4 GPUs", message)
        self.assertNotIn("prefill:", message)
        self.assertTrue(lifecycle.failed)

    def test_pipeline_parallel_ranks_are_spread_over_the_role_hosts(self):
        orch = _Orch({"p0": "VLLM_GPUS=8\n", "p1": "VLLM_GPUS=8\n", "d0": "VLLM_GPUS=8\n", "d1": "VLLM_GPUS=8\n"})
        _common._check_disagg_gpus(orch, _variant(tp=8, pp=2), (("p0", "p1"), ("d0", "d1")), _Lifecycle(), _REQUEST)


class TestDiscoverTopologyDisaggregated(unittest.TestCase):
    def test_gpu_check_runs_and_ib_discovery_follows_even_for_single_host_roles(self):
        orch = _Orch({"p0": "VLLM_GPUS=8\n", "d0": "VLLM_GPUS=8\n"})
        lifecycle = _Lifecycle()
        discovered = {"p0": ["ionic_0"], "d0": ["ionic_0"]}
        with mock.patch("cvs.lib.utils.ib_discovery.discover_ib_hca_names", return_value=discovered) as discover:
            variant = _variant()
            variant.container = SimpleNamespace(env={})
            variant.ib_hca_devices = "auto"
            _common.discover_topology(orch, variant, (("p0",), ("d0",)), lifecycle, _REQUEST)
        discover.assert_called_once_with(orch)
        self.assertEqual(lifecycle.ib_hcas, ["ionic_0"])

    def test_gpu_shortfall_stops_before_ib_discovery(self):
        orch = _Orch({"p0": "VLLM_GPUS=2\n", "d0": "VLLM_GPUS=8\n"})
        lifecycle = _Lifecycle()
        with mock.patch("cvs.lib.utils.ib_discovery.discover_ib_hca_names") as discover:
            with self.assertRaises(pytest.fail.Exception):
                _common.discover_topology(orch, _variant(), (("p0",), ("d0",)), lifecycle, _REQUEST)
        discover.assert_not_called()


if __name__ == "__main__":
    unittest.main()
