import shlex
import unittest
from types import SimpleNamespace

from cvs.lib.inference import vllm_wide_ep


def _variant(ep, dp):
    return SimpleNamespace(server_params=SimpleNamespace(ep=ep, dp=dp))


class TestWideEpEnabled(unittest.TestCase):
    def test_enabled_with_expert_parallel_and_multiple_dp_ranks(self):
        self.assertTrue(vllm_wide_ep.wide_ep_enabled(_variant(True, 16)))

    def test_disabled_for_single_dp_rank(self):
        self.assertFalse(vllm_wide_ep.wide_ep_enabled(_variant(True, 1)))

    def test_disabled_without_expert_parallel(self):
        self.assertFalse(vllm_wide_ep.wide_ep_enabled(_variant(False, 1)))
        self.assertFalse(vllm_wide_ep.wide_ep_enabled(_variant(False, 8)))


def _backend_variant(backend):
    return SimpleNamespace(server_params=SimpleNamespace(engine_args={"all2all_backend": backend}))


class TestWideEpUsesMori(unittest.TestCase):
    def test_mori_backends_are_recognised(self):
        self.assertTrue(vllm_wide_ep.wide_ep_uses_mori(_backend_variant("mori")))
        self.assertTrue(vllm_wide_ep.wide_ep_uses_mori(_backend_variant("mori_high_throughput")))
        self.assertTrue(vllm_wide_ep.wide_ep_uses_mori(_backend_variant("MORI_LOW_LATENCY")))

    def test_other_backends_are_not_mori(self):
        for backend in ("allgather_reducescatter", "deepep_high_throughput", "moriarty"):
            with self.subTest(backend=backend):
                self.assertFalse(vllm_wide_ep.wide_ep_uses_mori(_backend_variant(backend)))

    def test_missing_backend_is_not_mori(self):
        self.assertFalse(vllm_wide_ep.wide_ep_uses_mori(_backend_variant(None)))
        self.assertFalse(vllm_wide_ep.wide_ep_uses_mori(SimpleNamespace(server_params=SimpleNamespace(engine_args={}))))


class TestWideEpGpuFailures(unittest.TestCase):
    def test_passes_when_each_node_has_its_share_of_gpus(self):
        out = {"node-a": "VLLM_GPUS=8\n", "node-b": "VLLM_GPUS=8\n"}
        self.assertEqual(vllm_wide_ep.wide_ep_gpu_failures(out, tp=16, nnodes=2), [])

    def test_single_host_needs_the_whole_group(self):
        self.assertEqual(vllm_wide_ep.wide_ep_gpu_failures({"node-a": "VLLM_GPUS=16"}, tp=16, nnodes=1), [])
        failures = vllm_wide_ep.wide_ep_gpu_failures({"node-a": "VLLM_GPUS=8"}, tp=16, nnodes=1)
        self.assertEqual(len(failures), 1)
        self.assertIn("node-a: sees 8 GPUs", failures[0])
        self.assertIn("wide-EP needs server_params.tp / nodes = 16 per node", failures[0])

    def test_the_caller_can_state_its_own_rule(self):
        failures = vllm_wide_ep.wide_ep_gpu_failures(
            {"node-a": "VLLM_GPUS=4"}, tp=16, nnodes=2, needs="the role needs tp * pp / hosts"
        )
        self.assertEqual(failures, ["node-a: sees 4 GPUs, the role needs tp * pp / hosts = 8 per node"])

    def test_each_node_is_judged_on_its_own_count(self):
        out = {"node-a": "VLLM_GPUS=4", "node-b": "VLLM_GPUS=8"}
        failures = vllm_wide_ep.wide_ep_gpu_failures(out, tp=16, nnodes=2)
        self.assertEqual(len(failures), 1)
        self.assertIn("node-a", failures[0])

    def test_marker_is_found_among_other_output(self):
        out = {"node-a": "UserWarning: something\nVLLM_GPUS=8\n"}
        self.assertEqual(vllm_wide_ep.wide_ep_gpu_failures(out, tp=8, nnodes=1), [])

    def test_unreadable_count_fails_with_the_output(self):
        out = {"node-a": "ModuleNotFoundError: No module named 'torch'"}
        failures = vllm_wide_ep.wide_ep_gpu_failures(out, tp=8, nnodes=1)
        self.assertEqual(len(failures), 1)
        self.assertIn("could not read the GPU count", failures[0])
        self.assertIn("torch", failures[0])


class TestMoriCheckCmd(unittest.TestCase):
    def test_imports_mori_from_root_without_installing(self):
        argv = shlex.split(vllm_wide_ep.MORI_CHECK_CMD)
        self.assertEqual(argv[:2], ["bash", "-c"])
        script = argv[2]
        self.assertIn("cd /", script)
        self.assertIn("import mori", script)
        self.assertNotIn("pip", script)


class TestMoriFailures(unittest.TestCase):
    _OK = {"output": "", "exit_code": 0}

    def test_no_failures_when_every_node_imports_mori(self):
        self.assertEqual(vllm_wide_ep.mori_failures({"node-a": self._OK, "node-b": self._OK}), [])

    def test_nonzero_exit_fails_the_node_and_points_at_the_image(self):
        bad = {"output": "ModuleNotFoundError: No module named 'mori'", "exit_code": 1}
        failures = vllm_wide_ep.mori_failures({"node-a": self._OK, "node-b": bad})
        self.assertEqual(len(failures), 1)
        self.assertIn("node-b", failures[0])
        self.assertIn("mori is not importable", failures[0])
        self.assertIn("the image must ship the amd_mori package", failures[0])
        self.assertIn("No module named 'mori'", failures[0])

    def test_failure_names_what_needs_mori(self):
        bad = {"output": "ModuleNotFoundError", "exit_code": 1}
        default = vllm_wide_ep.mori_failures({"node-a": bad})
        self.assertIn("for the MoRI all2all backend", default[0])
        named = vllm_wide_ep.mori_failures({"node-a": bad}, "server_params.kv_connector MoRIIOConnector")
        self.assertIn("for server_params.kv_connector MoRIIOConnector", named[0])
        self.assertNotIn("all2all", named[0])

    def test_missing_exit_code_fails_the_node(self):
        self.assertEqual(len(vllm_wide_ep.mori_failures({"node-a": {"output": ""}})), 1)

    def test_empty_result_has_no_failures(self):
        self.assertEqual(vllm_wide_ep.mori_failures({}), [])
        self.assertEqual(vllm_wide_ep.mori_failures(None), [])

    def test_none_result_for_a_node_fails_it(self):
        self.assertEqual(len(vllm_wide_ep.mori_failures({"node-a": None})), 1)


if __name__ == "__main__":
    unittest.main()
