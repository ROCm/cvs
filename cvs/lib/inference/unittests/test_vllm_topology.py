import unittest
from types import SimpleNamespace

from cvs.cli_plugins.list_plugin import ListPlugin
from cvs.lib.inference.vllm_topology import build_vllm_targets, resolve_vllm_topology, scope_vllm_cluster


def _variant(pp="1", ray=False, ib_netdev=None, env=None, dp=1, prefill_nnodes=None, disaggregation=False):
    return SimpleNamespace(
        server_params=SimpleNamespace(
            pp=int(pp),
            dp=dp,
            prefill_nnodes=prefill_nnodes,
            model_fields_set={"prefill_port"} if disaggregation else set(),
        ),
        vllm=SimpleNamespace(distributed_executor_backend="ray" if ray else "mp"),
        ib_netdev=ib_netdev,
        container=SimpleNamespace(env=dict(env or {})),
    )


class TestVllmTopology(unittest.TestCase):
    def test_single_uses_scoped_first_host(self):
        targets, pp = build_vllm_targets("single", _variant(), ["node0"])
        self.assertEqual(targets, (("node0",),))
        self.assertEqual(pp, 1)

    def test_single_rejects_unscoped_orchestrator(self):
        with self.assertRaisesRegex(ValueError, "first host"):
            build_vllm_targets("single", _variant(), ["node0", "node1"])

    def test_single_scope_uses_insertion_order_and_overwrites_configured_head(self):
        cluster = {
            "node_dict": {"node0": {"vpc_ip": "10.0.0.1"}, "node1": {"vpc_ip": "10.0.0.2"}},
            "head_node_dict": {"mgmt_ip": "node1"},
        }
        scoped = scope_vllm_cluster("single", cluster)
        self.assertEqual(list(scoped["node_dict"]), ["node0"])
        self.assertEqual(scoped["head_node_dict"]["mgmt_ip"], "node0")
        self.assertEqual(list(cluster["node_dict"]), ["node0", "node1"])

    def test_distributed_uses_all_hosts(self):
        variant = _variant(pp="2", env={"NCCL_SOCKET_IFNAME": "eno0"})
        targets, pp = build_vllm_targets("distributed", variant, ["node0", "node1"])
        self.assertEqual(targets, (("node0", "node1"),))
        self.assertEqual(pp, 2)

    def test_distributed_accepts_legacy_ib_netdev_fallback(self):
        targets, pp = build_vllm_targets("distributed", _variant(pp="2", ib_netdev="eth0"), ["node0", "node1"])
        self.assertEqual(targets, (("node0", "node1"),))
        self.assertEqual(pp, 2)

    def test_distributed_uses_all_cluster_hosts(self):
        variant = _variant(pp="4", env={"NCCL_SOCKET_IFNAME": "eno0"})
        hosts = ["node0", "node1", "node2", "node3"]
        targets, pp = build_vllm_targets("distributed", variant, hosts)
        self.assertEqual(targets, (tuple(hosts),))
        self.assertEqual(pp, 4)

    def test_one_host_keeps_configured_pipeline_parallelism(self):
        for mode in ("single", "distributed"):
            with self.subTest(mode=mode):
                self.assertEqual(build_vllm_targets(mode, _variant(pp="2"), ["node0"]), ((("node0",),), 2))

    def test_multi_host_mp_requires_pipeline_parallelism(self):
        with self.assertRaisesRegex(ValueError, "server_params.pp>1"):
            build_vllm_targets("distributed", _variant(), ["node0", "node1"])

    def test_multi_host_data_parallel_runs_mp_without_pipeline_parallelism(self):
        variant = _variant(env={"NCCL_SOCKET_IFNAME": "eno0"}, dp=16)
        targets, pp = build_vllm_targets("distributed", variant, ["node0", "node1"])
        self.assertEqual(targets, (("node0", "node1"),))
        self.assertEqual(pp, 1)

    def test_data_parallel_size_must_be_a_multiple_of_the_host_count(self):
        variant = _variant(env={"NCCL_SOCKET_IFNAME": "eno0"}, dp=16)
        with self.assertRaisesRegex(ValueError, r"server_params.dp \(16\).*hosts \(3\)"):
            build_vllm_targets("distributed", variant, ["node0", "node1", "node2"])

    def test_host_count_does_not_constrain_a_run_without_data_parallelism(self):
        variant = _variant(pp="3", env={"NCCL_SOCKET_IFNAME": "eno0"})
        targets, pp = build_vllm_targets("distributed", variant, ["node0", "node1", "node2"])
        self.assertEqual(targets, (("node0", "node1", "node2"),))
        self.assertEqual(pp, 3)

    def test_multi_host_ray_requires_network_interface(self):
        with self.assertRaisesRegex(ValueError, "NCCL_SOCKET_IFNAME"):
            build_vllm_targets("distributed", _variant(ray=True), ["node0", "node1"])

    def test_cli_discovers_split_suites_only(self):
        tests = ListPlugin.discover_tests()["cvs"]
        self.assertIn("vllm_single", tests)
        self.assertIn("vllm_distributed", tests)
        self.assertIn("vllm_disagg_distributed", tests)
        self.assertNotIn("vllm", tests)


class TestVllmDisaggregatedTopology(unittest.TestCase):
    def test_two_hosts_become_single_host_prefill_and_decode(self):
        topology = resolve_vllm_topology("disaggregated", _variant(), ["node0", "node1"])
        self.assertEqual(topology.prefill.hosts, ("node0",))
        self.assertEqual(topology.decode.hosts, ("node1",))
        self.assertEqual((topology.prefill.mode, topology.decode.mode), ("single", "single"))
        self.assertEqual(topology.hosts, ("node0", "node1"))
        self.assertEqual(topology.nnodes, 2)
        self.assertEqual(topology.target_groups, (("node0",), ("node1",)))

    def test_even_host_count_splits_in_half_into_distributed_groups(self):
        variant = _variant(pp="2", env={"NCCL_SOCKET_IFNAME": "eno0"})
        hosts = ["node0", "node1", "node2", "node3"]
        targets, pp = build_vllm_targets("disaggregated", variant, hosts)
        self.assertEqual(targets, (("node0", "node1"), ("node2", "node3")))
        self.assertEqual(pp, 2)

    def test_prefill_nnodes_sets_an_uneven_split(self):
        variant = _variant(pp="2", env={"NCCL_SOCKET_IFNAME": "eno0"}, prefill_nnodes=1)
        topology = resolve_vllm_topology("disaggregated", variant, ["node0", "node1", "node2"])
        self.assertEqual(topology.prefill.hosts, ("node0",))
        self.assertEqual(topology.decode.hosts, ("node1", "node2"))
        self.assertEqual(topology.decode.mode, "distributed")

    def test_requires_two_hosts(self):
        with self.assertRaisesRegex(ValueError, "at least two hosts"):
            resolve_vllm_topology("disaggregated", _variant(), ["node0"])

    def test_odd_host_count_needs_prefill_nnodes(self):
        variant = _variant(pp="2", env={"NCCL_SOCKET_IFNAME": "eno0"})
        with self.assertRaisesRegex(ValueError, "prefill_nnodes"):
            resolve_vllm_topology("disaggregated", variant, ["node0", "node1", "node2"])

    def test_prefill_nnodes_must_leave_a_host_for_each_role(self):
        for nnodes in (0, 2, 5):
            with self.subTest(nnodes=nnodes):
                with self.assertRaisesRegex(ValueError, "must leave at least one"):
                    resolve_vllm_topology("disaggregated", _variant(prefill_nnodes=nnodes), ["node0", "node1"])

    def test_role_errors_name_the_role_and_hosts(self):
        with self.assertRaisesRegex(ValueError, r"prefill hosts \['node0', 'node1'\].*server_params.pp>1"):
            resolve_vllm_topology("disaggregated", _variant(), ["node0", "node1", "node2", "node3"])

    def test_other_suites_reject_disaggregation_fields(self):
        for mode in ("single", "distributed"):
            with self.subTest(mode=mode, field="prefill_nnodes"):
                with self.assertRaisesRegex(ValueError, "prefill_nnodes"):
                    resolve_vllm_topology(mode, _variant(prefill_nnodes=1), ["node0"])
            with self.subTest(mode=mode, field="prefill_port"):
                with self.assertRaisesRegex(ValueError, "apply only to the vllm_disagg_distributed suite"):
                    resolve_vllm_topology(mode, _variant(disaggregation=True), ["node0"])
