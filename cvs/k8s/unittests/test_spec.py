import os
import tempfile
import unittest
from unittest import mock

from cvs.k8s.spec import (
    DEFAULT_DATA_TARGET,
    DEFAULT_WORKSPACE_TARGET,
    HOST_PATHS,
    EnvScript,
    RunSpec,
    SpecError,
    Workspace,
    format_duration,
    image_tag,
    parse_data,
    parse_duration,
    parse_label_value,
    parse_node_selector,
    parse_port,
    parse_resource_name,
    parse_toleration,
    parse_workspace,
    ship_env_scripts,
)


class TestDuration(unittest.TestCase):
    def test_units(self):
        self.assertEqual(parse_duration("90s", "--x"), 90)
        self.assertEqual(parse_duration("30m", "--x"), 1800)
        self.assertEqual(parse_duration("1h", "--x"), 3600)
        self.assertEqual(parse_duration("2d", "--x"), 172800)

    def test_zero_means_no_limit(self):
        self.assertEqual(parse_duration("0", "--x"), 0)

    def test_infinity_only_when_allowed(self):
        self.assertIsNone(parse_duration("infinity", "--ttl", allow_infinity=True))
        with self.assertRaisesRegex(SpecError, "--node-wait"):
            parse_duration("infinity", "--node-wait")

    def test_rejects_missing_unit_and_garbage(self):
        for value in ("30", "1.5h", "-1m", "m", "", "30 m"):
            with self.subTest(value=value), self.assertRaisesRegex(SpecError, "--ttl"):
                parse_duration(value, "--ttl", allow_infinity=True)

    def test_format_picks_largest_unit(self):
        self.assertEqual(format_duration(1800), "30m")
        self.assertEqual(format_duration(90), "90s")
        self.assertEqual(format_duration(7200), "2h")
        self.assertEqual(format_duration(0), "0")

    def test_format_round_trips(self):
        for text in ("45s", "30m", "1h", "3d"):
            self.assertEqual(format_duration(parse_duration(text, "--x")), text)


class TestWorkspace(unittest.TestCase):
    def test_pvc(self):
        self.assertEqual(parse_workspace("pvc=shared"), Workspace("pvc", "shared", None, DEFAULT_WORKSPACE_TARGET))

    def test_nfs_needs_export(self):
        ws = parse_workspace("nfs=nfs.example.com,export=/export/cvs")
        self.assertEqual((ws.kind, ws.value, ws.export), ("nfs", "nfs.example.com", "/export/cvs"))
        with self.assertRaisesRegex(SpecError, "export="):
            parse_workspace("nfs=nfs.example.com")

    def test_hostpath_must_be_absolute(self):
        self.assertEqual(parse_workspace("hostpath=/shared/cvs").value, "/shared/cvs")
        with self.assertRaisesRegex(SpecError, "absolute"):
            parse_workspace("hostpath=shared/cvs")
        with self.assertRaisesRegex(SpecError, "absolute"):
            parse_workspace("nfs=server,export=export/cvs")

    def test_export_only_for_nfs(self):
        with self.assertRaisesRegex(SpecError, "only to nfs"):
            parse_workspace("pvc=shared,export=/x")

    def test_rejects_unknown_kind_and_option(self):
        for value in ("s3=bucket", "pvc", "pvc=", "=x"):
            with self.subTest(value=value), self.assertRaisesRegex(SpecError, "--workspace"):
                parse_workspace(value)
        with self.assertRaisesRegex(SpecError, "unknown option"):
            parse_workspace("pvc=shared,readonly")

    def test_subpath_and_target(self):
        ws = parse_workspace("pvc=shared,subpath=team/cvs,target=/scratch/ws/")
        self.assertEqual((ws.subpath, ws.target, ws.readonly), ("team/cvs", "/scratch/ws", False))
        for bad in ("subpath=/abs", "subpath=a/../b", "target=rel", "target=/", "target=/etc", "target=/etc/cvs/x"):
            with self.subTest(option=bad), self.assertRaisesRegex(SpecError, "--workspace"):
                parse_workspace(f"pvc=shared,{bad}")

    def test_data_defaults_and_readonly(self):
        data = parse_data("hostpath=/models,readonly")
        self.assertEqual((data.target, data.readonly), (DEFAULT_DATA_TARGET, True))

    @mock.patch("cvs.k8s.spec.subprocess.run")
    def test_nfs_local_path_resolved_with_findmnt(self, run):
        run.return_value = mock.Mock(
            returncode=0, stdout='FSTYPE="nfs4" SOURCE="nfs.example.com:/export" TARGET="/mnt/shared"\n'
        )
        ws = parse_workspace("nfs=/mnt/shared/team/")
        self.assertEqual((ws.value, ws.export), ("nfs.example.com", "/export/team"))
        self.assertEqual(run.call_args[0][0][-1], "/mnt/shared/team")

    @mock.patch("cvs.k8s.spec.subprocess.run")
    def test_nfs_local_path_must_be_nfs(self, run):
        run.return_value = mock.Mock(returncode=0, stdout='FSTYPE="ext4" SOURCE="/dev/sda1" TARGET="/"\n')
        with self.assertRaisesRegex(SpecError, "not an NFS mount"):
            parse_workspace("nfs=/home/me")
        run.side_effect = FileNotFoundError(2, "No such file or directory")
        with self.assertRaisesRegex(SpecError, "cannot run findmnt"):
            parse_workspace("nfs=/home/me")


class TestEnvScripts(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.script = os.path.join(tmp.name, "ainic_env.sh")
        with open(self.script, "w") as handle:
            handle.write("export NCCL_IB_HCA=rdma0\n")
        self.other = os.path.join(tmp.name, "sub")
        os.mkdir(self.other)

    def test_copied_and_path_rewritten(self):
        config = {"rccl": {"env_source_script": self.script}, "list": [{"env_source_script": self.script}]}
        shipped, scripts = ship_env_scripts(config)
        self.assertEqual(shipped["rccl"]["env_source_script"], "/etc/cvs/env/ainic_env.sh")
        self.assertEqual(shipped["list"][0]["env_source_script"], "/etc/cvs/env/ainic_env.sh")
        self.assertEqual(scripts, [EnvScript("ainic_env.sh", "export NCCL_IB_HCA=rdma0\n")])
        self.assertEqual(config["rccl"]["env_source_script"], self.script)

    def test_missing_script_names_the_path(self):
        missing = os.path.join(self.other, "gone.sh")
        with self.assertRaisesRegex(SpecError, f"env_source_script {missing}: No such file"):
            ship_env_scripts({"env_source_script": missing})

    def test_same_name_from_two_paths_refused(self):
        twin = os.path.join(self.other, "ainic_env.sh")
        with open(twin, "w") as handle:
            handle.write("")
        with self.assertRaisesRegex(SpecError, "unique file name"):
            ship_env_scripts({"a": {"env_source_script": self.script}, "b": {"env_source_script": twin}})


class TestSelectorsAndTolerations(unittest.TestCase):
    def test_node_selector(self):
        self.assertEqual(parse_node_selector(["a=b", "c="]), {"a": "b", "c": ""})
        self.assertEqual(parse_node_selector(None), {})
        with self.assertRaisesRegex(SpecError, "key=value"):
            parse_node_selector(["novalue"])

    def test_toleration_with_value(self):
        self.assertEqual(
            parse_toleration("amd.com/gpu=present:NoSchedule"),
            {"key": "amd.com/gpu", "operator": "Equal", "value": "present", "effect": "NoSchedule"},
        )

    def test_toleration_any_value(self):
        self.assertEqual(
            parse_toleration("dedicated:NoExecute"), {"key": "dedicated", "operator": "Exists", "effect": "NoExecute"}
        )

    def test_toleration_rejects_bad_effect_or_key(self):
        for value in ("a=b", "a=b:Never", ":NoSchedule", "=b:NoSchedule"):
            with self.subTest(value=value), self.assertRaises(SpecError):
                parse_toleration(value)


class TestImageTag(unittest.TestCase):
    def test_tag_digest_and_registry_port(self):
        self.assertEqual(image_tag("registry.example.com/cvs:0.4.0"), "0.4.0")
        self.assertEqual(image_tag("registry.example.com:5000/cvs:0.4.0"), "0.4.0")
        self.assertIsNone(image_tag("registry.example.com:5000/cvs"))
        self.assertIsNone(image_tag("cvs@sha256:abc"))
        self.assertEqual(image_tag("cvs:0.4.0@sha256:abc"), "0.4.0")


class TestPort(unittest.TestCase):
    def test_range(self):
        self.assertEqual(parse_port("8470", "--agent-port"), 8470)
        for value in ("0", "65536", "http", None):
            with self.subTest(value=value), self.assertRaisesRegex(SpecError, "--agent-port"):
                parse_port(value, "--agent-port")


class TestRunSpec(unittest.TestCase):
    def _spec(self, **overrides):
        args = dict(
            suite="rvs_cvs",
            config={"rvs": {}},
            nodes=2,
            image="registry.example.com/cvs:0.4.0",
            namespace="cvs",
            workspace="pvc=shared",
        )
        args.update(overrides)
        return RunSpec(**args)

    def test_defaults(self):
        spec = self._spec()
        self.assertEqual(spec.nodes, 2)
        self.assertEqual(spec.workspace.kind, "pvc")
        self.assertEqual(spec.ttl_seconds, 60)
        self.assertEqual(spec.node_wait_seconds, 1800)
        self.assertEqual(spec.agent_port, 8470)
        self.assertEqual(spec.node_selector, {})
        self.assertEqual(spec.tolerations, [])
        self.assertIsNone(spec.image_pull_secret)

    def test_ttl_infinity(self):
        self.assertIsNone(self._spec(ttl="infinity").ttl_seconds)

    def test_namespace_is_required(self):
        with self.assertRaisesRegex(SpecError, "context's namespace"):
            self._spec(namespace="")

    def test_image_is_required(self):
        with self.assertRaisesRegex(SpecError, "--image"):
            self._spec(image=None)

    def test_nodes_must_be_positive_integer(self):
        for value in (0, -1, "two", None):
            with self.subTest(value=value), self.assertRaisesRegex(SpecError, "--nodes"):
                self._spec(nodes=value)

    def test_config_must_be_object(self):
        with self.assertRaisesRegex(SpecError, "--config_file"):
            self._spec(config=[])

    def test_shared_fs_points_to_data_else_workspace(self):
        config = {"paths": {"shared_fs": "<changeme>", "log_dir": "{shared_fs}/logs"}}
        self.assertEqual(self._spec(config=config).config["paths"]["shared_fs"], DEFAULT_WORKSPACE_TARGET)
        spec = self._spec(config=config, data="pvc=models,readonly")
        self.assertEqual(spec.config["paths"], {"shared_fs": DEFAULT_DATA_TARGET, "log_dir": "{shared_fs}/logs"})
        self.assertEqual(config["paths"]["shared_fs"], "<changeme>")
        self.assertEqual(self._spec(config={"rvs": {}}).config, {"rvs": {}})

    def test_host_paths(self):
        self.assertEqual(self._spec().host_paths, HOST_PATHS)
        self.assertEqual(self._spec(host_paths="/opt/rocm/, /sys").host_paths, ("/sys", "/opt/rocm"))
        self.assertEqual(self._spec(host_paths="none").host_paths, ())
        for value in ("/etc/passwd", "", "/sys,/root"):
            with self.subTest(value=value), self.assertRaisesRegex(SpecError, "--host-paths"):
                self._spec(host_paths=value)
        with self.assertRaisesRegex(SpecError, "only to host-check suites"):
            self._spec(suite="rccl_perf", config={}, host_paths="/sys")

    def test_nic_count(self):
        self.assertEqual(self._spec(suite="preflight_checks").nic_count, 1)
        self.assertEqual(self._spec(suite="preflight_checks", nic_count="4").nic_count, 4)
        for value in ("0", "many"):
            with self.subTest(value=value), self.assertRaisesRegex(SpecError, "--nic-count"):
                self._spec(suite="preflight_checks", nic_count=value)
        with self.assertRaisesRegex(SpecError, "backend NICs"):
            self._spec(nic_count=2)
        self.assertEqual(self._spec(suite="rccl_perf", nic_count="2").nic_count, 2)
        with self.assertRaisesRegex(SpecError, "'rccl_perf' on 1 nodes"):
            self._spec(suite="rccl_perf", nodes=1, nic_count="2")

    def test_resource_name_and_label_value(self):
        self.assertEqual(parse_resource_name("rdma/rdma_ionic", "--nic-resource"), "rdma/rdma_ionic")
        for value in ("rdma_ionic", "/x", "Amd.com/nic"):
            with self.subTest(value=value), self.assertRaisesRegex(SpecError, "--nic-resource"):
                parse_resource_name(value, "--nic-resource")
        self.assertEqual(parse_label_value("team-a.gpu", "--queue"), "team-a.gpu")
        for value in ("-a", "a" * 64, "team a"):
            with self.subTest(value=value), self.assertRaisesRegex(SpecError, "--queue"):
                parse_label_value(value, "--queue")

    def test_nodelist_sets_the_count(self):
        spec = self._spec(nodes=None, nodelist="gpu-a, gpu-b,gpu-c")
        self.assertEqual((spec.nodes, spec.nodelist), (3, ["gpu-a", "gpu-b", "gpu-c"]))
        self.assertIsNone(self._spec().nodelist)
        for value in ("gpu-a,,gpu-b", "", "gpu-a,gpu-a"):
            with self.subTest(value=value), self.assertRaisesRegex(SpecError, "--nodelist"):
                self._spec(nodes=None, nodelist=value)

    def test_nodes_and_nodelist_exclusive(self):
        for nodes, nodelist in ((None, None), (2, "gpu-a,gpu-b")):
            with self.subTest(nodes=nodes), self.assertRaisesRegex(SpecError, "exactly one"):
                self._spec(nodes=nodes, nodelist=nodelist)

    def test_config_node_count_must_match(self):
        config = {"rccl": {"mpi_params": {"no_of_nodes": "3"}}}
        with self.assertRaisesRegex(SpecError, "rccl.mpi_params.no_of_nodes to 3"):
            self._spec(suite="rccl_perf", config=config)
        self.assertEqual(self._spec(suite="rccl_perf", config=config, nodes=3).nodes, 3)
        self.assertEqual(self._spec(suite="rccl_pairwise", config=config).nodes, 2)
        self.assertEqual(self._spec(suite="rccl_perf", config={"rccl": {}}).config, {"rccl": {}})

    def test_config_node_count_filled_in_when_missing_or_changeme(self):
        for value in ({"no_of_nodes": "<changeme>"}, {}):
            config = {"rccl": {"mpi_params": dict(value, timeout=5)}, "paths": {}}
            with self.subTest(value=value):
                spec = self._spec(suite="rccl_perf", config=config, nodes=4)
                self.assertEqual(spec.config["rccl"]["mpi_params"], {"no_of_nodes": "4", "timeout": 5})
                self.assertEqual(config["rccl"]["mpi_params"], dict(value, timeout=5))
        spec = self._spec(suite="torchtitan_single", config={"container": {"env": {"NNODES": "{nodes}"}}})
        self.assertEqual(spec.config["container"]["env"]["NNODES"], "{nodes}")

    def test_data_must_not_overlap_workspace(self):
        with self.assertRaisesRegex(SpecError, "overlaps the workspace"):
            self._spec(data="pvc=models,target=/cvs/workspace/data")


if __name__ == "__main__":
    unittest.main()
