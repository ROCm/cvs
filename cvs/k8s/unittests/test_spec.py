import subprocess
import unittest
from unittest import mock

from cvs.k8s.spec import (
    DEFAULT_DATA_TARGET,
    DEFAULT_WORKSPACE_TARGET,
    RunSpec,
    SpecError,
    Volume,
    image_tag,
    parse_duration,
    parse_host_paths,
    parse_node_selector,
    parse_nodelist,
    parse_port,
    parse_toleration,
    parse_volume,
    with_shared_fs,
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


def _volume(text, readonly_ok=False):
    return parse_volume(text, "--data" if readonly_ok else "--workspace", "/t", allow_readonly=readonly_ok)


def _findmnt(stdout):
    return mock.patch.object(subprocess, "run", return_value=subprocess.CompletedProcess([], 0, stdout, ""))


class TestVolume(unittest.TestCase):
    def test_kinds_and_options(self):
        cases = (
            ("pvc=shared", Volume("pvc", "shared", None, "/t", None, False)),
            ("nfs=srv,export=/export/cvs", Volume("nfs", "srv", "/export/cvs", "/t", None, False)),
            (
                "hostpath=/shared/cvs,subpath=run1,target=/cvs/ws",
                Volume("hostpath", "/shared/cvs", None, "/cvs/ws", "run1", False),
            ),
        )
        for text, expected in cases:
            with self.subTest(text=text):
                self.assertEqual(_volume(text), expected)
        self.assertTrue(_volume("pvc=models,readonly", readonly_ok=True).readonly)

    def test_rejects(self):
        cases = (
            ("s3=bucket", "expected"),
            ("pvc=", "expected"),
            ("pvc=shared,mode=rw", "expected"),
            ("pvc=shared,readonly", "expected"),
            ("pvc=shared,export=/x", "expected"),
            ("pvc=shared,subpath=", "expected"),
            ("nfs=srv", "nfs needs export="),
            ("hostpath=shared/cvs", "absolute"),
        )
        for text, regex in cases:
            with self.subTest(text=text), self.assertRaisesRegex(SpecError, regex):
                _volume(text)

    def test_nfs_mount_path_resolves_with_findmnt(self):
        with _findmnt('FSTYPE="nfs4" SOURCE="srv:/export" TARGET="/mnt/shared"\n'):
            self.assertEqual(_volume("nfs=/mnt/shared/cvs")[:3], ("nfs", "srv", "/export/cvs"))
        with (
            _findmnt('FSTYPE="ext4" SOURCE="/dev/sda1" TARGET="/"\n'),
            self.assertRaisesRegex(SpecError, "not an NFS mount"),
        ):
            _volume("nfs=/home/me")

    def test_shared_fs_points_at_the_mount(self):
        self.assertEqual(
            with_shared_fs({"paths": {"shared_fs": "<changeme>", "x": 1}}, "/cvs/data"),
            {"paths": {"shared_fs": "/cvs/data", "x": 1}},
        )
        self.assertEqual(with_shared_fs({"rvs": {}}, "/cvs/data"), {"rvs": {}})


class TestSelectorsAndTolerations(unittest.TestCase):
    def test_nodelist(self):
        self.assertEqual(parse_nodelist("n2, n1"), ["n2", "n1"])
        for text, regex in (("n1,,n2", "separated by commas"), ("n1,n1", "listed twice")):
            with self.subTest(text=text), self.assertRaisesRegex(SpecError, regex):
                parse_nodelist(text)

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


class TestHostPaths(unittest.TestCase):
    def test_subset_in_shipped_order_or_none(self):
        self.assertEqual(parse_host_paths("/opt/rocm,/sys/"), ("/sys", "/opt/rocm"))
        self.assertEqual(parse_host_paths("none"), ())
        with self.assertRaisesRegex(SpecError, "--host-paths"):
            parse_host_paths("/sys,/etc/passwd")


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

    def test_nodelist_sets_the_node_count(self):
        self.assertEqual(self._spec(nodes=None, nodelist="n1,n2,n3").nodes, 3)

    def test_ttl_infinity(self):
        self.assertIsNone(self._spec(ttl="infinity").ttl_seconds)

    def test_shared_fs_is_the_data_mount_else_the_workspace(self):
        config = {"paths": {"shared_fs": "<changeme>"}}
        self.assertEqual(self._spec(config=config).config["paths"]["shared_fs"], DEFAULT_WORKSPACE_TARGET)
        self.assertEqual(self._spec(config=config, data="pvc=models").config["paths"]["shared_fs"], DEFAULT_DATA_TARGET)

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

    def test_nic_count_must_be_positive(self):
        with self.assertRaisesRegex(SpecError, "--nic-count"):
            self._spec(nic_count=0)

    def test_config_must_be_object(self):
        with self.assertRaisesRegex(SpecError, "--config_file"):
            self._spec(config=[])


if __name__ == "__main__":
    unittest.main()
