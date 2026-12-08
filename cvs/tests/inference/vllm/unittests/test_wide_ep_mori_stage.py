import unittest
from types import SimpleNamespace

import pytest

from cvs.lib.inference import vllm_wide_ep
from cvs.tests.inference.vllm import _common

_OK = {"output": "", "exit_code": 0}
_BAD = {"output": "ModuleNotFoundError: No module named 'mori'", "exit_code": 1}


class _Orch:
    def __init__(self, result):
        self.result = result
        self.calls = []

    def exec(self, cmd, **kwargs):
        self.calls.append((cmd, kwargs))
        return self.result


class _RaisingOrch:
    def exec(self, cmd, **kwargs):
        raise RuntimeError("ssh timeout")


class _Lifecycle:
    def __init__(self, failed=False):
        self.failed = failed
        self.recorded = []

    def record(self, nodeid, label, value, unit="s"):
        self.recorded.append((nodeid, label, unit))


def _variant(ep=True, dp=16, backend="mori_high_throughput"):
    return SimpleNamespace(server_params=SimpleNamespace(ep=ep, dp=dp, engine_args={"all2all_backend": backend}))


_REQUEST = SimpleNamespace(node=SimpleNamespace(nodeid="vllm_distributed.py::test_wide_ep_mori"))


class TestWideEpMoriStage(unittest.TestCase):
    def test_skipped_when_wide_ep_is_off(self):
        orch = _Orch({"node-a": _OK})
        with self.assertRaises(pytest.skip.Exception):
            _common.wide_ep_mori(orch, _variant(True, 1), _Lifecycle(), _REQUEST)
        self.assertEqual(orch.calls, [])

    def test_skipped_when_all2all_backend_is_not_mori(self):
        for backend in ("allgather_reducescatter", "deepep_high_throughput"):
            with self.subTest(backend=backend):
                orch = _Orch({"node-a": _BAD})
                with self.assertRaises(pytest.skip.Exception):
                    _common.wide_ep_mori(orch, _variant(backend=backend), _Lifecycle(), _REQUEST)
                self.assertEqual(orch.calls, [])

    def test_skipped_after_a_prior_stage_failed(self):
        orch = _Orch({"node-a": _OK})
        with self.assertRaises(pytest.skip.Exception):
            _common.wide_ep_mori(orch, _variant(), _Lifecycle(failed=True), _REQUEST)
        self.assertEqual(orch.calls, [])

    def test_runs_ensure_command_on_all_nodes_and_passes(self):
        orch = _Orch({"node-a": _OK, "node-b": _OK})
        lifecycle = _Lifecycle()
        _common.wide_ep_mori(orch, _variant(), lifecycle, _REQUEST)
        cmd, kwargs = orch.calls[0]
        self.assertEqual(cmd, vllm_wide_ep.MORI_CHECK_CMD)
        self.assertNotIn("hosts", kwargs)
        self.assertTrue(kwargs["detailed"])
        self.assertEqual(kwargs["timeout"], vllm_wide_ep.MORI_CHECK_TIMEOUT_SEC)
        self.assertFalse(lifecycle.failed)
        self.assertEqual([label for _, label, _ in lifecycle.recorded], ["wide_ep_mori"])

    def test_fails_and_marks_lifecycle_when_a_node_lacks_mori(self):
        orch = _Orch({"node-a": _OK, "node-b": _BAD})
        lifecycle = _Lifecycle()
        with self.assertRaises(pytest.fail.Exception) as ctx:
            _common.wide_ep_mori(orch, _variant(), lifecycle, _REQUEST)
        self.assertIn("node-b", str(ctx.exception))
        self.assertTrue(lifecycle.failed)

    def test_exec_error_marks_lifecycle_and_propagates(self):
        lifecycle = _Lifecycle()
        with self.assertRaises(RuntimeError):
            _common.wide_ep_mori(_RaisingOrch(), _variant(), lifecycle, _REQUEST)
        self.assertTrue(lifecycle.failed)
        self.assertEqual(lifecycle.recorded, [])


def _disagg_variant(kv_connector, ep=False, dp=1, backend=None, suite="disaggregated"):
    engine_args = {"all2all_backend": backend} if backend else {}
    server_params = SimpleNamespace(ep=ep, dp=dp, engine_args=engine_args, kv_connector=kv_connector)
    return SimpleNamespace(_suite=suite, server_params=server_params)


class TestMoriioConnectorMoriCheck(unittest.TestCase):
    def test_moriio_connector_runs_check_on_all_nodes_and_passes(self):
        orch = _Orch({"node-a": _OK, "node-b": _OK})
        lifecycle = _Lifecycle()
        _common.wide_ep_mori(orch, _disagg_variant("MoRIIOConnector"), lifecycle, _REQUEST)
        cmd, kwargs = orch.calls[0]
        self.assertEqual(cmd, vllm_wide_ep.MORI_CHECK_CMD)
        self.assertNotIn("hosts", kwargs)
        self.assertFalse(lifecycle.failed)
        self.assertEqual([label for _, label, _ in lifecycle.recorded], ["wide_ep_mori"])

    def test_moriio_connector_fails_fast_when_a_node_lacks_mori(self):
        orch = _Orch({"node-a": _OK, "node-b": _BAD})
        lifecycle = _Lifecycle()
        with self.assertRaises(pytest.fail.Exception) as ctx:
            _common.wide_ep_mori(orch, _disagg_variant("MoRIIOConnector"), lifecycle, _REQUEST)
        message = str(ctx.exception)
        self.assertIn("node-b", message)
        self.assertNotIn("node-a", message)
        self.assertIn("server_params.kv_connector MoRIIOConnector", message)
        self.assertNotIn("all2all", message)
        self.assertTrue(lifecycle.failed)

    def test_later_stage_skips_after_the_moriio_check_fails(self):
        lifecycle = _Lifecycle()
        with self.assertRaises(pytest.fail.Exception):
            _common.wide_ep_mori(_Orch({"node-a": _BAD}), _disagg_variant("MoRIIOConnector"), lifecycle, _REQUEST)
        orch = _Orch({"node-a": _OK})
        with self.assertRaises(pytest.skip.Exception):
            _common.wide_ep_mori(orch, _disagg_variant("MoRIIOConnector"), lifecycle, _REQUEST)
        self.assertEqual(orch.calls, [])

    def test_other_connectors_skip_without_checking(self):
        for connector in ("NixlConnector", "MooncakeConnector"):
            with self.subTest(connector=connector):
                orch = _Orch({"node-a": _BAD})
                with self.assertRaises(pytest.skip.Exception):
                    _common.wide_ep_mori(orch, _disagg_variant(connector), _Lifecycle(), _REQUEST)
                self.assertEqual(orch.calls, [])

    def test_connector_is_ignored_outside_the_disaggregated_suite(self):
        orch = _Orch({"node-a": _BAD})
        variant = _disagg_variant("MoRIIOConnector", suite="distributed")
        with self.assertRaises(pytest.skip.Exception):
            _common.wide_ep_mori(orch, variant, _Lifecycle(), _REQUEST)
        self.assertEqual(orch.calls, [])

    def test_failure_names_both_reasons_when_backend_and_connector_need_mori(self):
        variant = _disagg_variant("MoRIIOConnector", ep=True, dp=16, backend="mori_high_throughput")
        with self.assertRaises(pytest.fail.Exception) as ctx:
            _common.wide_ep_mori(_Orch({"node-a": _BAD}), variant, _Lifecycle(), _REQUEST)
        message = str(ctx.exception)
        self.assertIn("the MoRI all2all backend", message)
        self.assertIn("server_params.kv_connector MoRIIOConnector", message)

    def test_moriio_connector_with_a_non_mori_wide_ep_backend_still_checks(self):
        orch = _Orch({"node-a": _OK})
        variant = _disagg_variant("MoRIIOConnector", ep=True, dp=16, backend="allgather_reducescatter")
        _common.wide_ep_mori(orch, variant, _Lifecycle(), _REQUEST)
        self.assertEqual(len(orch.calls), 1)


def _gpu_variant(tp=16, dp=16, ep=True):
    return SimpleNamespace(server_params=SimpleNamespace(ep=ep, tp=tp, dp=dp))


class TestWideEpGpuCheckInTopology(unittest.TestCase):
    def test_single_host_wide_ep_checks_gpus_and_passes(self):
        orch = _Orch({"node-a": "VLLM_GPUS=16\n"})
        lifecycle = _Lifecycle()
        _common.discover_topology(orch, _gpu_variant(tp=16, dp=8), [["node-a"]], lifecycle, _REQUEST)
        self.assertEqual(orch.calls, [(vllm_wide_ep.GPU_COUNT_CMD, {"timeout": vllm_wide_ep.GPU_COUNT_TIMEOUT_SEC})])
        self.assertFalse(lifecycle.failed)
        self.assertEqual(lifecycle.ib_hcas, [])

    def test_single_host_wide_ep_fails_before_launch_when_gpus_are_short(self):
        orch = _Orch({"node-a": "VLLM_GPUS=8\n"})
        lifecycle = _Lifecycle()
        with self.assertRaises(pytest.fail.Exception) as ctx:
            _common.discover_topology(orch, _gpu_variant(tp=16, dp=8), [["node-a"]], lifecycle, _REQUEST)
        self.assertIn("node-a: sees 8 GPUs", str(ctx.exception))
        self.assertIn("= 16 per node", str(ctx.exception))
        self.assertTrue(lifecycle.failed)

    def test_no_gpu_probe_when_wide_ep_is_off(self):
        orch = _Orch({"node-a": "VLLM_GPUS=1\n"})
        lifecycle = _Lifecycle()
        _common.discover_topology(orch, _gpu_variant(tp=1, dp=1, ep=False), [["node-a"]], lifecycle, _REQUEST)
        self.assertEqual(orch.calls, [])
        self.assertFalse(lifecycle.failed)


if __name__ == "__main__":
    unittest.main()
