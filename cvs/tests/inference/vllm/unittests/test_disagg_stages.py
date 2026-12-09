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

    def test_the_failure_states_the_role_rule_not_the_wide_ep_one(self):
        orch = _Orch({"p0": "VLLM_GPUS=4\n", "p1": "VLLM_GPUS=8\n", "d0": "VLLM_GPUS=8\n", "d1": "VLLM_GPUS=8\n"})
        with self.assertRaises(pytest.fail.Exception) as ctx:
            _common._check_disagg_gpus(orch, _variant(tp=8, pp=2), (("p0", "p1"), ("d0", "d1")), _Lifecycle(), _REQUEST)
        message = str(ctx.exception)
        self.assertIn(
            "prefill: p0: sees 4 GPUs, the role needs server_params.tp * server_params.pp / hosts = 8", message
        )
        self.assertNotIn("wide-EP", message)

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


class _Job:
    def __init__(self, fail_on=None):
        self.calls = []
        self.fail_on = fail_on

    def _call(self, name):
        self.calls.append(name)
        if name == self.fail_on:
            raise RuntimeError(f"{name} failed")

    def stop_server(self):
        self._call("stop_server")

    def build_server_cmd(self):
        self._call("build_server_cmd")

    def start_prefill(self):
        self._call("start_prefill")

    def start_decode(self):
        self._call("start_decode")

    def wait_servers_ready(self):
        self._call("wait_servers_ready")

    def start_proxy(self):
        self._call("start_proxy")

    def server_signature(self):
        return ("disaggregated", "sig")

    def probe_openai_endpoints(self):
        self._call("probe_openai_endpoints")
        return ["completions ok"]

    def dump_server_log(self):
        self.calls.append("dump_server_log")


class _LaunchLifecycle(_Lifecycle):
    def __init__(self):
        super().__init__()
        self.live_server_sig = None
        self.live_server_job = None
        self.model_load_s = None
        self.model_load_memory_mb = None


def _launch_variant(runs=("run0",)):
    return SimpleNamespace(resolved_runs=lambda: list(runs))


def _launch_all(lifecycle, job):
    with (
        mock.patch.object(_common, "_cell_job", return_value=job) as cell_job,
        mock.patch.object(_common, "_gpu_snap", return_value={}),
    ):
        _common.launch_prefill_servers("orch", _launch_variant(), lifecycle, _REQUEST)
        _common.launch_decode_servers(lifecycle, _REQUEST)
        _common.poll_for_server_ready("orch", lifecycle, _REQUEST)
        _common.launch_proxy_router(lifecycle, _REQUEST)
    return cell_job


class TestDisaggLaunchStages(unittest.TestCase):
    def test_stages_launch_prefill_decode_then_the_proxy_for_the_first_cell(self):
        lifecycle = _LaunchLifecycle()
        job = _Job()
        cell_job = _launch_all(lifecycle, job)
        cell_job.assert_called_once_with("orch", mock.ANY, "run0", lifecycle)
        self.assertEqual(
            job.calls,
            ["stop_server", "build_server_cmd", "start_prefill", "start_decode", "wait_servers_ready", "start_proxy"],
        )
        self.assertEqual(lifecycle.recorded, ["prefill_launch", "decode_launch", "server_ready", "proxy_router_launch"])

    def test_launched_servers_are_left_live_for_the_cells_to_reuse(self):
        lifecycle = _LaunchLifecycle()
        job = _Job()
        _launch_all(lifecycle, job)
        self.assertIs(lifecycle.live_server_job, job)
        self.assertEqual(lifecycle.live_server_sig, job.server_signature())
        self.assertEqual(_common._live_server_measurements(lifecycle, job.server_signature())[1], None)
        self.assertIsNotNone(lifecycle.model_load_s)
        self.assertFalse(lifecycle.failed)

    def test_a_failed_stage_dumps_the_logs_and_skips_the_rest(self):
        lifecycle = _LaunchLifecycle()
        job = _Job(fail_on="start_decode")
        with mock.patch.object(_common, "_cell_job", return_value=job), mock.patch.object(_common, "_gpu_snap"):
            _common.launch_prefill_servers("orch", _launch_variant(), lifecycle, _REQUEST)
            with self.assertRaisesRegex(RuntimeError, "start_decode failed"):
                _common.launch_decode_servers(lifecycle, _REQUEST)
        self.assertTrue(lifecycle.failed)
        self.assertEqual(job.calls[-1], "dump_server_log")
        self.assertIsNone(lifecycle.live_server_job)
        for stage in (
            lambda: _common.poll_for_server_ready("orch", lifecycle, _REQUEST),
            lambda: _common.launch_proxy_router(lifecycle, _REQUEST),
            lambda: _common.disagg_openai_smoke(lifecycle, _REQUEST),
        ):
            with self.assertRaises(pytest.skip.Exception):
                stage()

    def test_later_stages_skip_when_nothing_was_launched(self):
        lifecycle = _LaunchLifecycle()
        with self.assertRaisesRegex(pytest.skip.Exception, "no disaggregated servers"):
            _common.launch_decode_servers(lifecycle, _REQUEST)
        self.assertFalse(lifecycle.failed)

    def test_prefill_launch_skips_without_runs_or_after_a_failure(self):
        lifecycle = _LaunchLifecycle()
        with self.assertRaisesRegex(pytest.skip.Exception, "no runs"):
            _common.launch_prefill_servers("orch", _launch_variant(runs=()), lifecycle, _REQUEST)
        lifecycle.failed = True
        with self.assertRaisesRegex(pytest.skip.Exception, "prior lifecycle stage"):
            _common.launch_prefill_servers("orch", _launch_variant(), lifecycle, _REQUEST)

    def test_smoke_probes_the_live_proxy_without_stopping_it(self):
        lifecycle = _LaunchLifecycle()
        job = _Job()
        _launch_all(lifecycle, job)
        _common.disagg_openai_smoke(lifecycle, _REQUEST)
        self.assertEqual(job.calls[-1], "probe_openai_endpoints")
        self.assertNotIn("stop_server", job.calls[1:])
        self.assertIs(lifecycle.live_server_job, job)
        self.assertEqual(lifecycle.recorded[-1], "openai_smoke")


class TestCellJob(unittest.TestCase):
    def test_cell_job_takes_the_cell_and_the_discovered_hcas(self):
        run = SimpleNamespace(
            cell=SimpleNamespace(isl=128, osl=32, concurrency=4),
            benchmark_params={"num_prompts": 16},
        )
        lifecycle = SimpleNamespace(ib_hcas=["ionic_0"])
        with mock.patch.object(_common, "_new_job") as new_job:
            _common._cell_job("orch", "variant", run, lifecycle)
        new_job.assert_called_once_with(
            "orch",
            "variant",
            isl=128,
            osl=32,
            concurrency=4,
            num_prompts=16,
            benchmark_params={"num_prompts": 16},
            ib_hcas=["ionic_0"],
        )


if __name__ == "__main__":
    unittest.main()
