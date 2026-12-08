import unittest

from cvs.k8s.spec import (
    DEFAULT_WORKSPACE_TARGET,
    RunSpec,
    SpecError,
    Workspace,
    format_duration,
    image_tag,
    parse_duration,
    parse_node_selector,
    parse_port,
    parse_toleration,
    parse_workspace,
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


if __name__ == "__main__":
    unittest.main()
