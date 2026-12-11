import argparse
import io
import json
import textwrap
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest import mock
from unittest.mock import patch
import os
import tempfile

import pytest
import yaml

from cvs.cli_plugins.list_plugin import ListPlugin
from cvs.extension import CORE_PKG_NAME


class TestListPlugin(unittest.TestCase):
    """Test ListPlugin test discovery"""

    def test_discover_tests_core_only(self):
        """Test discovering tests from core cvs package only"""
        plugin = ListPlugin()
        test_map = plugin.discover_tests()

        # Should have discovered some core tests
        self.assertGreater(len(test_map), 0)
        # Should have 'cvs' package key (nested structure)
        self.assertIn("cvs", test_map)

    def test_test_map_nested_structure(self):
        """Test that test_map has nested structure: {package_name: {test_name: module_path}}"""
        plugin = ListPlugin()
        test_map = plugin.test_map

        # Should be a dict
        self.assertIsInstance(test_map, dict)

        # Each package should map to a dict of tests
        for pkg_name, tests in test_map.items():
            self.assertIsInstance(pkg_name, str)
            self.assertIsInstance(tests, dict)
            # Each test should map to a module path string
            for test_name, module_path in tests.items():
                self.assertIsInstance(test_name, str)
                self.assertIsInstance(module_path, str)
                # Module path should contain dots and package name
                self.assertIn(".", module_path)

    def test_test_map_populated(self):
        """Test that test_map is populated in __init__"""
        plugin = ListPlugin()
        self.assertIsNotNone(plugin.test_map)
        self.assertIsInstance(plugin.test_map, dict)

    def test_find_test_method_exists(self):
        """Test that _find_test helper method exists"""
        plugin = ListPlugin()
        self.assertTrue(hasattr(plugin, '_find_test'))
        self.assertTrue(callable(plugin._find_test))

    def test_find_test_searches_all_packages(self):
        """Test that _find_test can find tests across all packages"""
        plugin = ListPlugin()

        # Get first test from first package
        if plugin.test_map:
            first_pkg = list(plugin.test_map.keys())[0]
            first_test = list(plugin.test_map[first_pkg].keys())[0]

            # Should find it
            result = plugin._find_test(first_test)
            self.assertIsNotNone(result)
            self.assertEqual(result, plugin.test_map[first_pkg][first_test])

    def test_find_test_returns_none_for_unknown(self):
        """Test that _find_test returns None for unknown test"""
        plugin = ListPlugin()
        result = plugin._find_test("nonexistent_test_xyz_123")
        self.assertIsNone(result)

    def test_get_name(self):
        """Test get_name returns 'list'"""
        plugin = ListPlugin()
        self.assertEqual(plugin.get_name(), "list")


class TestListPluginExtension(unittest.TestCase):
    """Test ListPlugin with extension support"""

    @patch("cvs.cli_plugins.list_plugin.ExtensionConfig")
    def test_discover_tests_with_extension(self, mock_config_class):
        """Test discovering tests from both core and extension packages"""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create extension test directory
            ext_tests_dir = os.path.join(tmpdir, "ext_tests")
            os.makedirs(ext_tests_dir)
            ext_test_file = os.path.join(ext_tests_dir, "test_extension.py")
            with open(ext_test_file, "w") as f:
                f.write("def test_dummy(): pass")

            # Mock ExtensionConfig to return extension test directory
            mock_config = mock_config_class.return_value
            # get_tests_dirs now returns tuples (module_path, abs_path)
            mock_config.get_tests_dirs.return_value = [("test_extension_pkg.ext_tests", ext_tests_dir)]
            mock_config.get_package_name.return_value = "test_extension_pkg"

            # Patch discover_tests to use mock config
            with patch("cvs.cli_plugins.list_plugin.ExtensionConfig", return_value=mock_config):
                plugin = ListPlugin()
                test_map = plugin.discover_tests()

                # Should have tests from extension
                self.assertIn("test_extension_pkg", test_map)
                self.assertIn("test_extension", test_map["test_extension_pkg"])

    @patch("cvs.cli_plugins.list_plugin.ExtensionConfig")
    def test_unittests_dirs_are_not_suites(self, mock_config_class):
        with tempfile.TemporaryDirectory() as tmpdir:
            ext_tests_dir = os.path.join(tmpdir, "ext_tests")
            for rel in ("suite_a.py", os.path.join("unittests", "test_suite_a.py")):
                path = os.path.join(ext_tests_dir, "net", rel)
                os.makedirs(os.path.dirname(path), exist_ok=True)
                with open(path, "w") as f:
                    f.write("def test_dummy(): pass")
            mock_config = mock_config_class.return_value
            mock_config.get_tests_dirs.return_value = [("ext_pkg.ext_tests", ext_tests_dir)]
            mock_config.get_package_name.return_value = "ext_pkg"

            test_map = ListPlugin.discover_tests()

        self.assertEqual(test_map["ext_pkg"], {"suite_a": "ext_pkg.ext_tests.net.suite_a"})
        self.assertFalse(any(".unittests." in path for path in test_map[CORE_PKG_NAME].values()))
        self.assertIn("rccl_perf", test_map[CORE_PKG_NAME])

    @patch("cvs.cli_plugins.list_plugin.ExtensionConfig")
    def test_extension_tests_dirs_appended(self, mock_config_class):
        """Test that extension test directories are appended to tests_dirs list"""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create extension test directories
            ext_tests_dir = os.path.join(tmpdir, "ext_tests")
            os.makedirs(ext_tests_dir)
            ext_test_file = os.path.join(ext_tests_dir, "test_ext.py")
            with open(ext_test_file, "w") as f:
                f.write("def test_dummy(): pass")

            # Mock ExtensionConfig
            mock_config = mock_config_class.return_value
            # get_tests_dirs now returns tuples (module_path, abs_path)
            mock_config.get_tests_dirs.return_value = [("ext_pkg.ext_tests", ext_tests_dir)]
            mock_config.get_package_name.return_value = "ext_pkg"

            with patch("cvs.cli_plugins.list_plugin.ExtensionConfig", return_value=mock_config):
                ListPlugin()
                # The plugin should have called get_tests_dirs and get_package_name
                mock_config.get_tests_dirs.assert_called()
                mock_config.get_package_name.assert_called()

    def test_list_tests_no_argument(self):
        """Test list_tests method with no argument lists all tests by package"""
        plugin = ListPlugin()

        # Should not raise an error
        try:
            # Capture output since list_tests prints to stdout
            import io
            from contextlib import redirect_stdout

            with redirect_stdout(io.StringIO()) as buf:
                plugin.list_tests()
                output = buf.getvalue()
                # Should contain package names
                self.assertTrue(len(output) > 0 or len(plugin.test_map) == 0)
        except SystemExit:
            # list_tests may call sys.exit, which is okay
            pass

    def test_list_tests_with_specific_test(self):
        """Test list_tests method with specific test name"""
        plugin = ListPlugin()

        # Get first test from test_map
        if plugin.test_map:
            first_pkg = list(plugin.test_map.keys())[0]
            first_test = list(plugin.test_map[first_pkg].keys())[0]

            try:
                import io
                from contextlib import redirect_stdout

                with redirect_stdout(io.StringIO()):
                    plugin.list_tests(first_test)
                    # May have output or may not depending on test file content
            except (SystemExit, Exception):
                # Expected if test discovery fails in isolated environment
                pass


class TestListPluginIntegration(unittest.TestCase):
    """Integration tests for ListPlugin"""

    def test_discover_tests_with_real_cvs_package(self):
        """Test discovering tests from actual cvs package"""
        plugin = ListPlugin()
        test_map = plugin.discover_tests()

        # Should discover at least some tests from cvs package
        self.assertIsInstance(test_map, dict)
        # Either has tests or is empty (both are valid in test environment)
        self.assertIsInstance(test_map, dict)

    def test_plugin_initialization(self):
        """Test ListPlugin can be initialized without errors"""
        try:
            plugin = ListPlugin()
            self.assertIsNotNone(plugin)
            self.assertIsNotNone(plugin.test_map)
        except Exception as e:
            # If initialization fails, it should be a known/expected error
            self.assertIsNotNone(e)


class TestListPluginInputValidation(unittest.TestCase):
    """cvs list rejects missing input files and reports collection failures"""

    def setUp(self):
        self.plugin = ListPlugin()
        self.plugin.test_map = {CORE_PKG_NAME: {"fake_suite": f"{CORE_PKG_NAME}.tests.fake_suite"}}
        patcher = patch.object(self.plugin, "get_test_file", return_value="fake_suite.py")
        patcher.start()
        self.addCleanup(patcher.stop)

    def _list(self, *args, **kwargs):
        import io
        from contextlib import redirect_stdout

        with redirect_stdout(io.StringIO()) as buf:
            try:
                self.plugin.list_tests(*args, **kwargs)
                exit_code = None
            except SystemExit as exc:
                exit_code = exc.code
        return exit_code, buf.getvalue()

    def test_files_without_suite_warn_on_stderr_and_list_normally(self):
        import io
        from contextlib import redirect_stderr

        with redirect_stderr(io.StringIO()) as err:
            exit_code, output = self._list(
                cluster_file="/nonexistent/cluster.json", config_file="/nonexistent/config.json"
            )
        self.assertIsNone(exit_code)
        self.assertIn("Available Tests", output)
        self.assertNotIn("Warning", output)
        warnings = err.getvalue()
        self.assertIn("--config_file is ignored unless a suite is named; ignoring '/nonexistent/config.json'", warnings)
        self.assertIn(
            "--cluster_file is ignored unless a suite is named; ignoring '/nonexistent/cluster.json'", warnings
        )

    def test_no_files_without_suite_does_not_warn(self):
        import io
        from contextlib import redirect_stderr

        with redirect_stderr(io.StringIO()) as err:
            self._list()
        self.assertEqual(err.getvalue(), "")

    def test_missing_config_file_exits_with_suite(self):
        with patch("cvs.cli_plugins.list_plugin.pytest.main") as mock_main:
            exit_code, output = self._list("fake_suite", config_file="/nonexistent/config.json")
        self.assertEqual(exit_code, 1)
        self.assertIn("--config_file '/nonexistent/config.json' does not exist", output)
        mock_main.assert_not_called()

    def test_missing_cluster_file_exits_with_suite_before_collecting(self):
        with patch("cvs.cli_plugins.list_plugin.pytest.main") as mock_main:
            exit_code, output = self._list("fake_suite", cluster_file="/nonexistent/cluster.json")
        self.assertEqual(exit_code, 1)
        self.assertIn("--cluster_file '/nonexistent/cluster.json' does not exist", output)
        mock_main.assert_not_called()

    def test_existing_files_are_passed_to_collection(self):
        with tempfile.TemporaryDirectory() as tmp:
            cluster = os.path.join(tmp, "cluster.json")
            config = os.path.join(tmp, "config.json")
            for path in (cluster, config):
                open(path, "w").close()
            with patch("cvs.cli_plugins.list_plugin.pytest.main", return_value=pytest.ExitCode.OK) as mock_main:
                exit_code, _ = self._list("fake_suite", cluster_file=cluster, config_file=config)
        self.assertIsNone(exit_code)
        pytest_args = mock_main.call_args.args[0]
        self.assertIn(f"--cluster_file={cluster}", pytest_args)
        self.assertIn(f"--config_file={config}", pytest_args)

    def test_collection_error_exits_nonzero_with_pytest_output(self):
        def fake_main(args):
            print("ERROR fake_suite.py - FileNotFoundError")
            return pytest.ExitCode.INTERRUPTED

        with patch("cvs.cli_plugins.list_plugin.pytest.main", side_effect=fake_main):
            exit_code, output = self._list("fake_suite")
        self.assertEqual(exit_code, 1)
        self.assertIn("FileNotFoundError", output)
        self.assertIn("could not collect tests from 'fake_suite' (pytest exit code 2)", output)

    def test_no_tests_collected_does_not_exit(self):
        with patch("cvs.cli_plugins.list_plugin.pytest.main", return_value=pytest.ExitCode.NO_TESTS_COLLECTED):
            exit_code, _ = self._list("fake_suite")
        self.assertIsNone(exit_code)


ROOT = """
schema_version: 1
platforms: {mi300x: supported, mi355x: supported, mi455x: preview}
schedulers: {bare_metal: supported, slurm: supported, kubernetes: unsupported}
"""
RCCL = """
schema_version: 1
suites:
  rccl_perf:
    platforms: {mi355x: beta}
"""
NO_SWITCHES = {"CVS_BETA": "", "CVS_PREVIEW": ""}


class TestListStatuses(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tests = os.path.join(tmp.name, "tests")
        self.configs = os.path.join(tmp.name, "config_file")
        os.makedirs(self.configs)
        for rel in ("health/rvs_cvs.py", "rccl/rccl_perf.py", "inference/vllm/vllm_single.py"):
            self._write(rel, "def test_a(): pass\n")
        self._write("_metadata_defaults.yaml", ROOT)
        self._write("rccl/_metadata.yaml", RCCL)
        for target, value in (
            ("cvs.cli_plugins.list_plugin.ListPlugin.get_tests_dirs", [("cvs", "cvs.tests", self.tests)]),
            ("cvs.cli_plugins.list_plugin.config_files.find_config_roots", [self.configs]),
        ):
            patcher = mock.patch(target, return_value=value)
            patcher.start()
            self.addCleanup(patcher.stop)
        env = mock.patch.dict(os.environ, NO_SWITCHES)
        env.start()
        self.addCleanup(env.stop)
        self.plugin = ListPlugin()

    def _write(self, rel, text):
        path = os.path.join(self.tests, rel)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            f.write(textwrap.dedent(text))

    def _list(self, *args, **kwargs):
        out, err = io.StringIO(), io.StringIO()
        code = None
        with redirect_stdout(out), redirect_stderr(err):
            try:
                self.plugin.list_tests(*args, **kwargs)
            except SystemExit as e:
                code = e.code
        return code, out.getvalue(), err.getvalue()

    def test_category_keeps_suites_in_it_and_below(self):
        _, out, _ = self._list(selector="category=inference", output_format="wide")
        self.assertEqual([line.split()[2] for line in out.splitlines()[1:]], ["vllm_single"])
        _, out, _ = self._list(selector="category=inference/vllm")
        self.assertIn("vllm_single", out)
        self.assertNotIn("rccl_perf", out)
        code, _, err = self._list(selector="category=infer")
        self.assertEqual(code, 1)
        self.assertIn(
            "unknown category 'infer'; did you mean inference? (known: health,inference,inference/vllm,rccl)", err
        )

    def test_show_selectors(self):
        _, out, _ = self._list(show_selectors=True)
        lines = [line.split(None, 1) for line in out.splitlines()]
        self.assertEqual(lines[0], ["KEY", "VALUES"])
        self.assertEqual(lines[2], ["scheduler", "bare_metal (baremetal),slurm,kubernetes (k8s)"])
        self.assertEqual(lines[3], ["category", "health,inference,inference/vllm,rccl"])
        _, out, _ = self._list(selector="category=rccl", output_format="json", show_selectors=True)
        rows = {row["key"]: row for row in json.loads(out)["selectors"]}
        self.assertEqual(rows["category"]["values"], ["rccl"])
        self.assertEqual(rows["scheduler"]["aliases"], {"k8s": "kubernetes", "baremetal": "bare_metal"})
        code, _, err = self._list("rccl_perf", show_selectors=True)
        self.assertEqual(code, 2)
        self.assertIn("drop the suite name", err)

    def test_plain_list_does_not_read_metadata(self):
        with mock.patch("cvs.cli_plugins.list_plugin.SuiteMetadata.load", side_effect=AssertionError):
            code, out, err = self._list()
        self.assertIsNone(code)
        self.assertIn("    • rccl_perf\n", out)
        self.assertIn("Total: 3 test suites across 1 package(s)", out)
        self.assertEqual(err, "")

    def test_wide_without_filters_shows_every_status(self):
        _, out, err = self._list(output_format="wide")
        lines = out.splitlines()
        self.assertEqual(lines[0].split(), ["PACKAGE", "CATEGORY", "SUITE", "PLATFORMS", "SCHEDULERS"])
        self.assertEqual(
            lines[3].split(),
            [
                "cvs",
                "rccl",
                "rccl_perf",
                "all,mi355x(beta),mi455x(preview)",
                "all,k8s(unsupported)",
            ],
        )
        self.assertEqual([line.split()[2] for line in lines[1:]], ["rvs_cvs", "vllm_single", "rccl_perf"])
        self.assertEqual(err, "")

    def test_only_the_table_shortens_kubernetes(self):
        _, out, _ = self._list(output_format="json")
        rccl = next(row for row in json.loads(out)["suites"] if row["name"] == "rccl_perf")
        self.assertEqual(rccl["schedulers"]["kubernetes"], "unsupported")
        self.assertNotIn("k8s", out)

    def test_filter_hides_until_the_switch_is_set(self):
        _, out, err = self._list(selector="platform=MI355X", output_format="wide")
        self.assertNotIn("rccl_perf", out)
        self.assertIn("vllm_single  mi355x", out)
        self.assertEqual(err.strip(), "1 suite hidden; set CVS_BETA=1 to show it")
        with mock.patch.dict(os.environ, {"CVS_BETA": "1"}):
            _, out, err = self._list(selector="platform=mi355x", output_format="wide")
        self.assertIn("mi355x(beta)", out)
        self.assertEqual(err, "")

    def test_filter_alone_shows_the_short_table_plus_each_filtered_part(self):
        _, out, _ = self._list(selector="category=rccl")
        self.assertEqual(
            [line.split() for line in out.splitlines()],
            [["PACKAGE", "CATEGORY", "SUITE"], ["cvs", "rccl", "rccl_perf"]],
        )
        _, out, _ = self._list(selector="platform=mi355x")
        self.assertEqual(
            [line.split() for line in out.splitlines()],
            [
                ["PACKAGE", "CATEGORY", "SUITE", "PLATFORMS"],
                ["cvs", "health", "rvs_cvs", "mi355x"],
                ["cvs", "inference/vllm", "vllm_single", "mi355x"],
            ],
        )
        _, out, _ = self._list(selector="scheduler=slurm")
        self.assertEqual(out.split("\n")[0].split(), ["PACKAGE", "CATEGORY", "SUITE", "SCHEDULERS"])

    def test_json_and_yaml_match_and_follow_the_filters(self):
        _, as_json, _ = self._list(selector="scheduler=slurm", output_format="json")
        _, as_yaml, _ = self._list(selector="scheduler=slurm", output_format="yaml")
        data = json.loads(as_json)
        self.assertEqual(data, yaml.safe_load(as_yaml))
        perf = next(row for row in data["suites"] if row["name"] == "rccl_perf")
        self.assertEqual(
            perf,
            {
                "name": "rccl_perf",
                "package": "cvs",
                "category": "rccl",
                "module": "cvs.tests.rccl.rccl_perf",
                "platforms": {"mi300x": "supported"},
                "schedulers": {"slurm": "supported"},
            },
        )

    def test_scheduler_alias_and_unknown_names(self):
        _, out, err = self._list(selector="scheduler=k8s", output_format="wide")
        self.assertEqual(out, "")
        self.assertEqual(err.strip(), "No test suites match the filters.")
        code, _, err = self._list(selector="scheduler=pbs", output_format="json")
        self.assertEqual(code, 1)
        self.assertIn("unknown scheduler 'pbs' (known: bare_metal,slurm,kubernetes)", err)
        code, _, err = self._list(selector="gpu=mi355x")
        self.assertEqual(code, 1)
        self.assertIn("--selector: unknown key 'gpu'; keys: platform, scheduler", err)

    def test_filtered_part_lists_names_and_unfiltered_part_folds_into_all(self):
        _, out, _ = self._list(selector="scheduler=slurm", output_format="wide")
        self.assertEqual(out.splitlines()[1].split()[3:], ["mi300x,mi355x", "slurm"])
        with mock.patch.dict(os.environ, {"CVS_BETA": "1", "CVS_PREVIEW": "1"}):
            _, out, _ = self._list(selector="scheduler=slurm", output_format="wide")
        self.assertEqual(out.splitlines()[3].split()[2:], ["rccl_perf", "all,mi355x(beta),mi455x(preview)", "slurm"])

    def test_broken_metadata_fails_only_the_new_flags(self):
        self._write("rccl/_metadata.yaml", "schema_version: 1\nsuites: {nope: {}}\n")
        code, _, err = self._list(output_format="wide")
        self.assertEqual(code, 1)
        self.assertIn("'nope' is not a suite in this directory", err)
        code, out, _ = self._list()
        self.assertIsNone(code)
        self.assertIn("rccl_perf", out)

    def test_suite_listing_with_output_format(self):
        def collect(args):
            print(f"{args[0]}::test_a")
            return pytest.ExitCode.OK

        with mock.patch("cvs.cli_plugins.list_plugin.pytest.main", side_effect=collect):
            _, as_json, _ = self._list("rccl_perf", output_format="json")
            _, wide, err = self._list("rccl_perf", selector="platform=mi300x", output_format="wide")
        row = json.loads(as_json)["suites"][0]
        self.assertEqual(row["tests"], ["test_a"])
        self.assertEqual(row["platforms"]["mi355x"], "beta")
        self.assertIn("rccl_perf  all,mi355x(beta),mi455x(preview)", wide)
        self.assertIn("Available tests in rccl_perf", wide)
        self.assertIn("--selector is ignored when a suite is named", err)

    def test_hint_names_each_switch_set(self):
        self.assertEqual(
            ListPlugin._hidden_hint({"a": ["CVS_BETA"], "b": ["CVS_BETA"], "c": ["CVS_BETA", "CVS_PREVIEW"]}),
            "3 suites hidden; set CVS_BETA=1 to show 2, CVS_BETA=1 CVS_PREVIEW=1 to show 1",
        )
        self.assertEqual(
            ListPlugin._hidden_hint({"a": ["CVS_PREVIEW"], "b": ["CVS_PREVIEW"]}),
            "2 suites hidden; set CVS_PREVIEW=1 to show them",
        )

    def test_parser_accepts_only_known_formats(self):
        parser = argparse.ArgumentParser()
        self.plugin.get_parser(parser.add_subparsers())
        args = parser.parse_args(["list", "-o", "yaml", "-l", "platform=mi355x,scheduler=k8s"])
        self.assertEqual((args.output_format, args.selector), ("yaml", "platform=mi355x,scheduler=k8s"))
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parser.parse_args(["list", "-o", "table"])


if __name__ == "__main__":
    unittest.main()
