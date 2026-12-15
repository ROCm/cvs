import os
import tempfile
import textwrap
import unittest
from unittest import mock

from cvs.core.feature.suite_metadata import NEEDS, MetadataError, SuiteMetadata, expand

ROOT = """
schema_version: 1
platforms: {mi300x: supported, mi355x: supported, mi450x: preview, mi455x: preview}
schedulers: {bare_metal: supported, slurm: supported, kubernetes: unsupported}
"""
KNOWN = ["mi300x", "mi325x", "mi350x", "mi355x", "mi450x", "mi455x"]
KNOWN_HERE = ["mi300x", "mi355x", "mi450x", "mi455x"]
NO_SWITCHES = {"CVS_BETA": "", "CVS_PREVIEW": ""}


class _Tree(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = tmp.name
        self.tests = os.path.join(self.base, "tests")
        self.configs = os.path.join(self.base, "configs")
        self.suites = {
            "rvs_cvs": os.path.join(self.tests, "health"),
            "rccl_perf": os.path.join(self.tests, "rccl"),
            "rccl_regression": os.path.join(self.tests, "rccl"),
            "vllm_single": os.path.join(self.tests, "inference", "vllm"),
        }
        for config in ("rccl/rccl_config.json", "rccl/mi300x_single.json", "other.json", "health/health.json"):
            self.write(os.path.join("configs", config), "{}")
        self.write("tests/_metadata_defaults.yaml", ROOT)
        patcher = mock.patch.dict(os.environ, NO_SWITCHES)
        patcher.start()
        self.addCleanup(patcher.stop)

    def write(self, rel, text):
        path = os.path.join(self.base, rel)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            f.write(textwrap.dedent(text))
        return path

    def load(self, extra_tests=(), extra_configs=(), suites=None):
        return SuiteMetadata.load([self.tests, *extra_tests], [self.configs, *extra_configs], suites or self.suites)


class TestExpand(unittest.TestCase):
    def test_patterns(self):
        cases = (
            ("mi455x", ["mi455x"]),
            ("mi35x", ["mi350x", "mi355x"]),
            ("mi4xx", ["mi450x", "mi455x"]),
            ("mi3xx", ["mi300x", "mi325x", "mi350x", "mi355x"]),
            ("mi5xx", []),
            ("gfx942", []),
        )
        for pattern, expected in cases:
            with self.subTest(pattern=pattern):
                self.assertEqual(expand(pattern, KNOWN), expected)

    def test_platform_name_maps_a_value_to_its_one_known_platform(self):
        metadata = SuiteMetadata({"mi300x": "supported", "mi355x": "supported", "mi45xx": "beta"}, {}, {}, [], {})
        for value, expected in (("mi455x", "mi45xx"), ("mi4xx", "mi45xx"), ("mi300x", "mi300x"), ("mi3xx", "mi3xx")):
            with self.subTest(value=value):
                self.assertEqual(metadata.platform_name(value), expected)
        self.assertEqual(metadata.platform_name("gfx942"), "gfx942")

    def test_a_known_family_name_overlaps_patterns(self):
        known = ["mi300x", "mi355x", "mi45xx"]
        for pattern, expected in (
            ("mi45xx", ["mi45xx"]),
            ("mi455x", ["mi45xx"]),
            ("mi450x", ["mi45xx"]),
            ("mi4xx", ["mi45xx"]),
            ("mi460x", []),
            ("mi3xx", ["mi300x", "mi355x"]),
        ):
            with self.subTest(pattern=pattern):
                self.assertEqual(expand(pattern, known), expected)


class TestLoadRules(_Tree):
    def assertRefused(self, regex):
        with self.assertRaisesRegex(MetadataError, regex):
            self.load()

    def test_missing_root(self):
        os.remove(os.path.join(self.tests, "_metadata_defaults.yaml"))
        self.assertRefused(r"_metadata_defaults.yaml: missing")

    def test_root_rules(self):
        cases = (
            (
                "schema_version: 2\nplatforms: {mi300x: supported}\nschedulers: {slurm: supported}\n",
                "schema_version must be 1",
            ),
            ("- a list\n", "expected a mapping"),
            ("schema_version: 1\nplatforms: [\n", "cannot read"),
            ("schema_version: 1\nschedulers: {slurm: supported}\n", "platforms is required"),
            (ROOT + "suites: {}\n", r"unknown key\(s\) suites"),
            (
                "schema_version: 1\nplatforms: {mi300x: stable}\nschedulers: {slurm: supported}\n",
                "unknown status 'stable'",
            ),
        )
        for text, regex in cases:
            with self.subTest(regex=regex):
                self.write("tests/_metadata_defaults.yaml", text)
                self.assertRefused(regex)

    def test_category_defaults_rules(self):
        cases = (
            ("schema_version: 1\nsuites: {}\n", r"unknown key\(s\) suites"),
            ("schema_version: 1\nplatforms: {mi999x: beta}\n", "unknown name 'mi999x'"),
            ("schema_version: 1\nschedulers: {pbs: beta}\n", "unknown name 'pbs'"),
        )
        for text, regex in cases:
            with self.subTest(regex=regex):
                self.write("tests/inference/_metadata_defaults.yaml", text)
                self.assertRefused(regex)

    def test_suite_file_rules(self):
        cases = (
            ("platforms: {mi300x: beta}\n", r"unknown key\(s\) platforms"),
            ("suites: {vllm_single: {}}\n", "'vllm_single' is not a suite in this directory; suites here: rccl_perf"),
            ("suites: {rccl_perf: {owner: me}}\n", r"suites.rccl_perf: unknown key\(s\) owner"),
            ("suites: {rccl_perf: {platforms: {mi3xx: beta}}}\n", "unknown name 'mi3xx'"),
            ("suites: {rccl_perf: {configs: {rccl/missing.json: {platforms: [mi300x]}}}}\n", "no such config"),
            ("suites: {rccl_perf: {configs: {rccl/*_nope.json: }}}\n", "no such config"),
            ("suites: {rccl_perf: {configs: {rccl/rccl_config.json: [mi300x]}}}\n", "must be a mapping"),
            (
                "suites: {rccl_perf: {configs: {rccl/rccl_config.json: {platforms: [mi9xx]}}}}\n",
                "matches no known platform",
            ),
            ("suites: {rccl_perf: {configs: {rccl/rccl_config.json: {platforms: []}}}}\n", "non-empty list"),
            ("suites: {rccl_perf: {configs: [rccl/rccl_config.json]}}\n", "must map config paths"),
            ("suites: {rccl_perf: {needs: {bmc: true}}}\n", r"needs: unknown key\(s\) bmc"),
            ("suites: {rccl_perf: {needs: {nics: per_node}}}\n", r"needs.nics: invalid value 'per_node'"),
        )
        for text, regex in cases:
            with self.subTest(regex=regex):
                self.write("tests/rccl/_metadata.yaml", "schema_version: 1\n" + text)
                self.assertRefused(regex)

    def test_needs_apply_over_the_defaults(self):
        self.write("tests/rccl/_metadata.yaml", "schema_version: 1\nsuites: {rccl_perf: {needs: {nics: true}}}\n")
        metadata = self.load()
        self.assertEqual(metadata.needs("rccl_perf"), {**NEEDS, "nics": True})
        self.assertEqual(metadata.needs("rvs_cvs"), NEEDS)

    def test_config_listed_by_two_suites_serves_both(self):
        listing = "  {name}:\n    configs:\n      other.json: {{platforms: [{gpu}]}}\n"
        self.write(
            "tests/rccl/_metadata.yaml", "schema_version: 1\nsuites:\n" + listing.format(name="rccl_perf", gpu="mi355x")
        )
        self.write(
            "tests/health/_metadata.yaml", "schema_version: 1\nsuites:\n" + listing.format(name="rvs_cvs", gpu="mi300x")
        )
        self.assertEqual(self.load().config_owner("other.json"), (["rccl_perf", "rvs_cvs"], ["mi300x", "mi355x"]))

    def test_patterns_and_platforms_from_the_file_name(self):
        self.write("configs/rccl/mi300x_perf_single.json", "{}")
        self.write(
            "tests/rccl/_metadata.yaml",
            """
            schema_version: 1
            suites:
              rccl_perf:
                configs:
                  "rccl/*_single*.json":
              rccl_regression:
                configs:
                  "*/rccl_config.json": {}
            """,
        )
        metadata = self.load()
        self.assertEqual(metadata.config_owner("rccl/mi300x_perf_single.json"), (["rccl_perf"], ["mi300x"]))
        self.assertEqual(metadata.config_owner("rccl/mi300x_single.json"), (["rccl_perf"], ["mi300x"]))
        self.assertEqual(metadata.config_owner("rccl/rccl_config.json"), (["rccl_regression"], KNOWN_HERE))
        self.assertEqual(metadata.config_owner("rccl/other.json"), (["rccl_perf", "rccl_regression"], KNOWN_HERE))
        self.assertEqual(metadata.configs[0]["platforms"], None)

    def test_config_may_be_under_any_config_dir(self):
        self.write("ext/configs/ext_only.json", "{}")
        self.write(
            "tests/rccl/_metadata.yaml",
            "schema_version: 1\nsuites:\n  rccl_perf:\n    configs:\n      ext_only.json: {platforms: [mi300x]}\n",
        )
        self.assertRefused("no such config")
        metadata = self.load(extra_configs=[os.path.join(self.base, "ext", "configs")])
        self.assertEqual(metadata.config_owner("ext_only.json"), (["rccl_perf"], ["mi300x"]))

    def test_skipped_directories_are_not_read(self):
        self.write("tests/rccl/unittests/_metadata.yaml", "not: valid")
        self.load()


class TestResolution(_Tree):
    def test_suite_entry_then_category_then_root_per_name(self):
        category = self.write(
            "tests/inference/_metadata_defaults.yaml", "schema_version: 1\nschedulers: {kubernetes: preview}\n"
        )
        own = self.write(
            "tests/inference/vllm/_metadata.yaml",
            "schema_version: 1\nsuites:\n  vllm_single:\n    platforms: {mi355x: beta}\n",
        )
        root = os.path.join(self.tests, "_metadata_defaults.yaml")
        parts = self.load().resolve("vllm_single")
        self.assertEqual(parts["platforms"]["mi355x"], ("beta", own))
        self.assertEqual(parts["platforms"]["mi300x"], ("supported", root))
        self.assertEqual(parts["schedulers"]["kubernetes"], ("preview", category))
        self.assertEqual(parts["schedulers"]["slurm"], ("supported", root))

    def test_suite_without_metadata_inherits_the_root(self):
        metadata = self.load()
        self.assertEqual(metadata.status("rvs_cvs", "mi355x", "slurm"), ("supported", "supported"))
        self.assertEqual(metadata.status("rvs_cvs", "mi455x", "kubernetes"), ("preview", "unsupported"))

    def test_extension_defaults_sit_under_the_core_root(self):
        ext_tests = os.path.join(self.base, "ext", "tests")
        ext_defaults = self.write("ext/tests/_metadata_defaults.yaml", "schema_version: 1\nplatforms: {mi300x: beta}\n")
        self.suites["ext_suite"] = os.path.join(ext_tests, "net")
        metadata = self.load(extra_tests=[ext_tests])
        parts = metadata.resolve("ext_suite")
        self.assertEqual(parts["platforms"]["mi300x"], ("beta", ext_defaults))
        self.assertEqual(parts["platforms"]["mi455x"][0], "preview")

    def test_unknown_names_are_refused(self):
        metadata = self.load()
        with self.assertRaisesRegex(ValueError, "unknown platform 'mi999x'"):
            metadata.status("rvs_cvs", "mi999x", "slurm")
        with self.assertRaisesRegex(ValueError, "unknown scheduler 'pbs'"):
            metadata.visible_suites(scheduler="pbs")


class TestFilters(_Tree):
    def setUp(self):
        super().setUp()
        self.write(
            "tests/rccl/_metadata.yaml",
            """
            schema_version: 1
            suites:
              rccl_perf:
                platforms: {mi355x: beta}
                schedulers: {kubernetes: preview}
                configs:
                  rccl/rccl_config.json: {platforms: [mi3xx]}
                  rccl/mi300x_single.json: {platforms: [mi300x]}
              rccl_regression:
                platforms: {mi300x: unsupported, mi355x: unsupported}
            """,
        )

    def test_visible_and_hidden_with_the_switches_that_show_them(self):
        metadata = self.load()
        self.assertEqual(
            metadata.visible_suites(platform="mi355x"), (["rvs_cvs", "vllm_single"], {"rccl_perf": ["CVS_BETA"]})
        )
        self.assertEqual(
            metadata.visible_suites(platform="mi355x", scheduler="kubernetes")[1],
            {"rccl_perf": ["CVS_BETA", "CVS_PREVIEW"]},
        )
        with mock.patch.dict(os.environ, {"CVS_BETA": "1"}):
            self.assertIn("rccl_perf", metadata.visible_suites(platform="mi355x")[0])

    def test_unsupported_is_never_shown_or_hinted(self):
        metadata = self.load()
        with mock.patch.dict(os.environ, {"CVS_BETA": "1", "CVS_PREVIEW": "1"}):
            visible, hidden = metadata.visible_suites(platform="mi300x")
            self.assertTrue(metadata.allowed("rccl_regression", platform="mi455x"))
        self.assertNotIn("rccl_regression", visible)
        self.assertNotIn("rccl_regression", hidden)

    def test_allowed_parts_lists_only_allowed_names(self):
        metadata = self.load()
        platforms, schedulers = metadata.allowed_parts("rccl_perf")
        self.assertEqual(list(platforms), ["mi300x"])
        self.assertEqual(list(schedulers), ["bare_metal", "slurm"])
        with mock.patch.dict(os.environ, {"CVS_BETA": "1", "CVS_PREVIEW": "1"}):
            platforms, schedulers = metadata.allowed_parts("rccl_perf")
        self.assertEqual(list(platforms), ["mi300x", "mi355x", "mi450x", "mi455x"])
        self.assertEqual(schedulers["kubernetes"][0], "preview")

    def test_suite_configs(self):
        metadata = self.load()
        configs = ["rccl/rccl_config.json", "rccl/mi300x_single.json", "other.json"]
        self.assertEqual(metadata.suite_configs(configs), configs)
        self.assertEqual(metadata.suite_configs(configs, suite="rccl_perf", platform="mi300x"), configs[:2])
        self.assertEqual(metadata.suite_configs(configs, platform="mi355x"), ["other.json"])
        with mock.patch.dict(os.environ, {"CVS_BETA": "1"}):
            self.assertEqual(
                metadata.suite_configs(configs, platform="mi355x"), ["rccl/rccl_config.json", "other.json"]
            )
        self.assertEqual(metadata.suite_configs(configs, suite="rvs_cvs"), [])
        self.assertEqual(metadata.suite_configs(configs, suite="rccl_regression"), [])
        with self.assertRaisesRegex(ValueError, "unknown suite 'nope'"):
            metadata.suite_configs(configs, suite="nope")

    def test_folder_suites(self):
        metadata = self.load(suites={**self.suites, "install_rvs": os.path.join(self.tests, "health", "install")})
        self.assertEqual(metadata.folder_suites("rccl/x.json"), ["rccl_perf", "rccl_regression"])
        self.assertEqual(metadata.folder_suites("rccl/sub/x.json"), ["rccl_perf", "rccl_regression"])
        self.assertEqual(metadata.folder_suites("health/x.json"), ["install_rvs", "rvs_cvs"])
        self.assertEqual(metadata.folder_suites("inference/x.json"), ["vllm_single"])
        self.assertEqual(metadata.folder_suites("x.json"), [])
        self.assertEqual(metadata.folder_suites("ompi/x.json"), [])

    def test_name_platforms(self):
        metadata = self.load()
        cases = (
            ("rccl/mi300x_single.json", ["mi300x"]),
            ("a/mi355_perf.json", ["mi355x"]),
            ("a/mi35x_perf.json", ["mi355x"]),
            ("a/mi4xx_perf.json", ["mi450x", "mi455x"]),
            ("a/mi200x_perf.json", []),
            ("rccl/rccl_config.json", None),
            ("mi300x.json", None),
        )
        for config, expected in cases:
            with self.subTest(config=config):
                self.assertEqual(metadata.name_platforms(config), expected)

    def test_unlisted_configs_follow_their_name_prefix(self):
        metadata = self.load()
        configs = ["health/mi300x_h.json", "health/mi35x_h.json", "health/h.json", "health/mi200x_h.json"]
        self.assertEqual(metadata.suite_configs(configs), configs)
        self.assertEqual(metadata.suite_configs(configs, platform="mi300x"), configs[:1] + configs[2:3])
        self.assertEqual(metadata.suite_configs(configs, suite="rvs_cvs", platform="mi355x"), configs[1:3])

    def test_config_owner(self):
        metadata = self.load()
        self.assertEqual(metadata.config_owner("rccl/mi300x_single.json"), (["rccl_perf"], ["mi300x"]))
        self.assertEqual(metadata.config_owner("rccl/mi35x_x.json"), (["rccl_perf", "rccl_regression"], ["mi355x"]))
        self.assertEqual(metadata.config_owner("health/h.json"), (["rvs_cvs"], KNOWN_HERE))
        self.assertEqual(metadata.config_owner("other.json"), ([], KNOWN_HERE))

    def test_suite_configs_by_folder(self):
        metadata = self.load()
        configs = ["rccl/rccl_config.json", "rccl/install.json", "health/health.json", "other.json"]
        self.assertEqual(metadata.suite_configs(configs, suite="rvs_cvs"), ["health/health.json"])
        self.assertEqual(metadata.suite_configs(configs, suite="rccl_regression"), [])
        with mock.patch.dict(os.environ, {"CVS_BETA": "1", "CVS_PREVIEW": "1"}):
            self.assertEqual(metadata.suite_configs(configs, suite="rccl_regression"), ["rccl/install.json"])
        self.assertEqual(
            metadata.suite_configs(configs, suite="rccl_perf"), ["rccl/rccl_config.json", "rccl/install.json"]
        )
        self.assertEqual(metadata.suite_configs(configs, platform="mi355x"), ["health/health.json", "other.json"])
        with mock.patch.dict(os.environ, {"CVS_BETA": "1"}):
            self.assertEqual(
                metadata.suite_configs(configs, platform="mi355x"),
                ["rccl/rccl_config.json", "rccl/install.json", "health/health.json", "other.json"],
            )
        self.assertEqual(metadata.suite_configs(configs, suite="rccl_regression", platform="mi355x"), [])


if __name__ == "__main__":
    unittest.main()
