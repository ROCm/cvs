import unittest
from types import SimpleNamespace

from cvs.lib.inference import vllm_wide_ep


def _variant(enable_expert_parallel, data_parallel_size):
    return SimpleNamespace(
        server_params=SimpleNamespace(
            enable_expert_parallel=enable_expert_parallel,
            data_parallel_size=data_parallel_size,
        )
    )


class TestWideEpEnabled(unittest.TestCase):
    def test_enabled_with_expert_parallel_and_multiple_dp_ranks(self):
        self.assertTrue(vllm_wide_ep.wide_ep_enabled(_variant(True, 16)))

    def test_disabled_for_single_dp_rank(self):
        self.assertFalse(vllm_wide_ep.wide_ep_enabled(_variant(True, 1)))

    def test_disabled_without_expert_parallel(self):
        self.assertFalse(vllm_wide_ep.wide_ep_enabled(_variant(False, 1)))
        self.assertFalse(vllm_wide_ep.wide_ep_enabled(_variant(False, 8)))


class TestMoriEnsureCmd(unittest.TestCase):
    def test_imports_first_then_pip_installs_and_reimports(self):
        cmd = vllm_wide_ep.MORI_ENSURE_CMD
        self.assertTrue(cmd.startswith("bash -c "))
        self.assertIn("import mori", cmd)
        self.assertIn("python3 -m pip install mori", cmd)
        self.assertIn(vllm_wide_ep.MORI_VERSION_MARKER, cmd)
        self.assertLess(cmd.index("import mori"), cmd.index("pip install mori"))


class TestMoriFailures(unittest.TestCase):
    _OK = {"output": "MORI_INSTALL=present\nMORI_VERSION=0.1\n", "exit_code": 0}

    def test_no_failures_when_every_node_imports_mori(self):
        out = {"node-a": self._OK, "node-b": {"output": "MORI_INSTALL=attempted\nMORI_VERSION=unknown", "exit_code": 0}}
        self.assertEqual(vllm_wide_ep.mori_failures(out), [])

    def test_nonzero_exit_fails_the_node(self):
        bad = {"output": "ERROR: No matching distribution\nModuleNotFoundError: No module named 'mori'", "exit_code": 1}
        failures = vllm_wide_ep.mori_failures({"node-a": self._OK, "node-b": bad})
        self.assertEqual(len(failures), 1)
        self.assertIn("node-b", failures[0])
        self.assertIn("No matching distribution", failures[0])

    def test_missing_version_line_fails_even_with_zero_exit(self):
        failures = vllm_wide_ep.mori_failures({"node-a": {"output": "MORI_INSTALL=present", "exit_code": 0}})
        self.assertEqual(len(failures), 1)

    def test_empty_result_has_no_failures(self):
        self.assertEqual(vllm_wide_ep.mori_failures({}), [])
        self.assertEqual(vllm_wide_ep.mori_failures(None), [])

    def test_none_result_for_a_node_fails_it(self):
        self.assertEqual(len(vllm_wide_ep.mori_failures({"node-a": None})), 1)


if __name__ == "__main__":
    unittest.main()
