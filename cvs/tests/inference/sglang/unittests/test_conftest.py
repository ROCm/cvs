"""Unit tests for SGLang pytest fixture wiring."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from cvs.tests.inference.sglang import conftest


class TestOrchFixture(unittest.TestCase):
    def test_selected_hosts_are_recorded_for_single_and_distributed(self):
        cluster = {"node_dict": {"node-a": {}, "node-b": {}, "node-c": {}}}
        for suite, hosts in (("sglang_single", ["node-a"]), ("sglang_distributed", ["node-a", "node-b"])):
            with self.subTest(suite=suite):
                request = SimpleNamespace(module=SimpleNamespace(__name__=suite))
                variant = SimpleNamespace(inference={"_execution_hosts": hosts, "nnodes": len(hosts)})
                orchestrator = Mock()
                lifecycle = SimpleNamespace(torn_down=True)
                with (
                    patch.object(conftest, "_create_container_orchestrator", return_value=orchestrator) as create,
                    patch.object(conftest, "bind_runtime_provenance") as bind,
                ):
                    fixture = conftest.orch.__wrapped__(request, cluster, variant, lifecycle)
                    self.assertIs(next(fixture), orchestrator)
                    with self.assertRaises(StopIteration):
                        next(fixture)
                self.assertEqual(list(create.call_args.args[0]["node_dict"]), hosts)
                bind.assert_called_once_with(run_nodes=",".join(hosts))


if __name__ == "__main__":
    unittest.main()
