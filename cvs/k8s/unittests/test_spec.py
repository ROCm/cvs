import unittest

from cvs.k8s.spec import (
    DEFAULT_WORKSPACE_TARGET,
    RunSpec,
    SpecError,
    Workspace,
    parse_duration,
    parse_port,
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


class TestWorkspace(unittest.TestCase):
    def test_kinds(self):
        cases = (
            ("pvc=shared", ("pvc", "shared", None)),
            ("nfs=nfs.example.com,export=/export/cvs", ("nfs", "nfs.example.com", "/export/cvs")),
            ("hostpath=/shared/cvs", ("hostpath", "/shared/cvs", None)),
        )
        for text, (kind, value, export) in cases:
            with self.subTest(text=text):
                self.assertEqual(parse_workspace(text), Workspace(kind, value, export, DEFAULT_WORKSPACE_TARGET))

    def test_rejects(self):
        cases = (
            ("s3=bucket", "expected"),
            ("pvc", "expected"),
            ("pvc=", "expected"),
            ("pvc=shared,readonly", "expected"),
            ("pvc=shared,export=/x", "expected"),
            ("nfs=nfs.example.com", "expected"),
            ("hostpath=shared/cvs", "absolute"),
            ("nfs=server,export=export/cvs", "absolute"),
        )
        for text, regex in cases:
            with self.subTest(text=text), self.assertRaisesRegex(SpecError, regex):
                parse_workspace(text)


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
