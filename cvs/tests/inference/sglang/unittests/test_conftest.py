"""Unit tests for SGLang pytest fixture wiring."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from cvs.tests.inference.sglang import conftest


class TestOrchFixture(unittest.TestCase):
    def test_selected_hosts_are_recorded_for_every_mode(self):
        cluster = {"node_dict": {"node-a": {}, "node-b": {}, "node-c": {}}}
        for suite, hosts in (
            ("sglang_single", ["node-a"]),
            ("sglang_distributed", ["node-a", "node-b"]),
            ("sglang_disagg_distributed", ["node-a", "node-b"]),
        ):
            with self.subTest(suite=suite):
                request = SimpleNamespace(module=SimpleNamespace(__name__=suite))
                variant = SimpleNamespace(hosts=hosts, server_params=SimpleNamespace(nnodes=len(hosts)))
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
                self.assertEqual(create.call_args.args[0]["head_node_dict"], {"mgmt_ip": "node-a"})
                bind.assert_called_once_with(run_nodes=",".join(hosts))


class TestModeAndCollection(unittest.TestCase):
    def test_module_file_name_picks_the_mode(self):
        for name, mode in (
            ("cvs.tests.inference.sglang.sglang_single", "single"),
            ("sglang_distributed", "distributed"),
            ("sglang_disagg_distributed", "disaggregated"),
        ):
            with self.subTest(name=name):
                self.assertEqual(conftest._sglang_mode(SimpleNamespace(__name__=name)), mode)
        with self.assertRaises(conftest.pytest.fail.Exception):
            conftest._sglang_mode(SimpleNamespace(__name__="sglang_wide_ep"))

    def test_only_the_empty_niah_placeholder_is_deselected(self):
        def item(name, acc_cell=None, callspec=True):
            spec = SimpleNamespace(params={"acc_cell": acc_cell}) if callspec else None
            return SimpleNamespace(originalname=name, name=name, callspec=spec, module=SimpleNamespace(__name__="x"))

        placeholder = item("test_run_long_context_accuracy")
        real = item("test_run_long_context_accuracy", {"cell_key": "ACC_ISL=1,OSL=1"})
        other = item("test_launch_server", callspec=False)
        items = [placeholder, real, other]
        config = Mock()
        conftest.pytest_collection_modifyitems(config, items)
        self.assertNotIn(placeholder, items)
        self.assertIn(real, items)
        self.assertIn(other, items)
        config.hook.pytest_deselected.assert_called_once_with(items=[placeholder])

    def test_server_ready_failure_skips_proxy_router_but_keeps_log_scans_and_teardown(self):
        lifecycle = conftest._Lifecycle()
        lifecycle.server_ready_failed = True
        for name in ("test_launch_proxy_router", "test_run_performance_benchmark_test"):
            request = SimpleNamespace(node=SimpleNamespace(originalname=name, name=name))
            with self.subTest(skipped=name), self.assertRaises(conftest.pytest.skip.Exception):
                conftest._skip_after_sglang_fatal_stage_failure.__wrapped__(request, lifecycle)
        for name in ("test_scan_inference_logs_for_failure", "test_teardown"):
            request = SimpleNamespace(node=SimpleNamespace(originalname=name, name=name))
            with self.subTest(kept=name):
                conftest._skip_after_sglang_fatal_stage_failure.__wrapped__(request, lifecycle)


if __name__ == "__main__":
    unittest.main()
