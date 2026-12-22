import io
import types
import unittest
from unittest.mock import MagicMock, patch
import sys
import os
from pkgutil import ModuleInfo
from importlib.machinery import FileFinder

# Add the parent directory to sys.path to import main
sys.path.insert(0, os.path.dirname(__file__))

import cvs.main as main
from cvs.cli_plugins.base import SubcommandPlugin


class TestMain(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        """Set up shared test data"""
        cls.expected_ordered_plugins = [
            "accept",
            "config",
            "consolidate-report",
            "copy-config",
            "generate",
            "k8s-job",
            "list",
            "run",
            "scp",
            "monitor",
            "exec",
        ]

    def test_get_version_success(self):
        """Test successful version retrieval"""
        # Read the expected version from version.txt
        version_file = os.path.join(os.path.dirname(__file__), "..", "..", "version.txt")
        with open(version_file) as f:
            expected_version = f.read().strip()

        version = main.get_version()
        # get_version() now returns 'cvs: <version>' format
        self.assertIn(f"cvs: {expected_version}", version)

    @patch("cvs.main.metadata.version", side_effect=main.metadata.PackageNotFoundError)
    def test_get_version_fallback_package_dir(self, mock_version):
        """Test version fallback when metadata fails - checks package dir first"""
        # Read the expected version from version.txt in package directory
        version_file = os.path.join(os.path.dirname(__file__), "..", "version.txt")
        # If it exists, it should be used
        if os.path.exists(version_file):
            with open(version_file) as f:
                expected_version = f.read().strip()
            version = main.get_version()
            self.assertIn(f"cvs: {expected_version}", version)

    @patch("cvs.main.metadata.version", side_effect=main.metadata.PackageNotFoundError)
    def test_get_version_fallback_parent_dir(self, mock_version):
        """Test version fallback to parent directory when package dir version.txt missing"""
        # This tests the fallback logic: tries package dir first, then parent
        version = main.get_version()
        # Should contain a version (either from parent dir or "unknown")
        self.assertIn("cvs:", version)
        # Version should not be empty
        self.assertTrue(len(version) > 5)

    @patch.dict(os.environ, {"CVS_BETA": "", "CVS_PREVIEW": ""})
    def test_load_plugins_success(self):
        """Test successful plugin loading"""
        plugins = main.discover_plugins()
        self.assertIsInstance(plugins, list)
        # Ensure all expected plugins are loaded in the correct order
        plugin_names = [plugin.get_name() for plugin in plugins]
        self.assertEqual(plugin_names, self.expected_ordered_plugins)

    def test_accept_is_shown_only_with_cvs_preview(self):
        plugins = main.discover_plugins()
        for value, shown in (("", False), ("1", True)):
            with self.subTest(CVS_PREVIEW=value), patch.dict(os.environ, {"CVS_BETA": "", "CVS_PREVIEW": value}):
                names = [plugin.get_name() for plugin in main.visible_plugins(plugins, "cvs")]
                self.assertEqual("accept" in names, shown)

    @patch("cvs.main.pkgutil.iter_modules")
    def test_partial_loading_of_plugins(self, mock_iter_modules):
        """Test plugin loading with only a subset of modules present"""
        mock_iter_modules.return_value = [
            ModuleInfo(FileFinder("/fake/path"), "generate_plugin", False),
            ModuleInfo(FileFinder("/fake/path"), "list_plugin", False),
            ModuleInfo(FileFinder("/fake/path"), "run_plugin", False),
        ]

        plugins = main.discover_plugins()

        plugin_names = [plugin.get_name() for plugin in plugins]
        expected_plugins = ["generate", "list", "run"]
        self.assertEqual(plugin_names, expected_plugins)

    @patch.object(main.pkgutil, "iter_modules")
    @patch.object(main.importlib, "import_module")
    def test_failed_plugin_import_exits(self, mock_import, mock_iter_modules):
        """A plugin that raises on import must abort with exit code 1 and name the plugin"""
        mock_iter_modules.return_value = [
            ModuleInfo(FileFinder("/fake/path"), "bad_plugin", False),
        ]
        mock_import.side_effect = TypeError("unsupported operand type(s) for |: 'type' and 'NoneType'")

        with patch.object(sys, "stderr", new_callable=io.StringIO) as stderr:
            with self.assertRaises(SystemExit) as ctx:
                main.discover_plugins()
        self.assertEqual(ctx.exception.code, 1)
        self.assertIn("bad_plugin", stderr.getvalue())

    @patch.dict(os.environ, {"CVS_BETA": "", "CVS_PREVIEW": ""})
    def test_main_plugin_execution(self):
        """Test main function with plugin execution using real plugins with mocked run methods"""
        # Discover real plugins
        real_plugins = main.discover_plugins()

        # Check that all expected plugins are loaded
        plugin_names = [plugin.get_name() for plugin in real_plugins]
        self.assertEqual(plugin_names, self.expected_ordered_plugins)

        # Mock the run method for each plugin
        for plugin in real_plugins:
            plugin.run = MagicMock()

        # Test each plugin dispatch
        for plugin in real_plugins:
            with self.subTest(plugin_name=plugin.get_name()):
                # Reset all run mocks
                for p in real_plugins:
                    p.run.reset_mock()

                # Mock args to point to this plugin
                mock_args = MagicMock()
                mock_args._plugin = plugin

                with patch("cvs.main.build_arg_parser") as mock_build_parser:
                    mock_parser = MagicMock()
                    mock_parser.parse_known_args.return_value = (mock_args, [])
                    mock_build_parser.return_value = mock_parser

                    with patch("cvs.main.sys.argv", ["cvs", plugin.get_name()]):
                        main.main(plugins=real_plugins)

                        # Only this plugin's run method should be called
                        plugin.run.assert_called_once_with(mock_args)

                        # Other plugins' run methods should not be called
                        for other_plugin in real_plugins:
                            if other_plugin is not plugin:
                                other_plugin.run.assert_not_called()


def _fake_plugin_class(status):
    class Plugin(SubcommandPlugin):
        run = MagicMock()

        def get_name(self):
            return status

        def get_cli_status(self):
            return status

        def get_parser(self, subparsers):
            parser = subparsers.add_parser(status, help=f"the {status} command")
            parser.set_defaults(_plugin=self)

    Plugin.__name__ = f"{status.capitalize()}Plugin"
    return Plugin


def _fake_plugin_module(*classes):
    module = types.ModuleType("cvs.cli_plugins.fake_plugin")
    for cls in classes:
        cls.__module__ = module.__name__
        setattr(module, cls.__name__, cls)
    return module


class TestDiscoverPlugins(unittest.TestCase):
    def test_discovery_returns_every_status(self):
        classes = [_fake_plugin_class(status) for status in ("supported", "beta", "preview")]
        modules = [ModuleInfo(FileFinder("/fake"), "fake_plugin", False)]
        with (
            patch.dict(os.environ, {}, clear=True),
            patch("cvs.main.pkgutil.iter_modules", return_value=modules),
            patch("cvs.main.importlib.import_module", return_value=_fake_plugin_module(*classes)),
        ):
            self.assertEqual([p.get_name() for p in main.discover_plugins()], ["beta", "preview", "supported"])


class TestCliStatusGate(unittest.TestCase):
    """main() with the real parser, for explicitly passed plugins and for discovered ones."""

    def setUp(self):
        self.classes = {status: _fake_plugin_class(status) for status in ("supported", "beta", "preview")}

    def _main(self, source, argv, env):
        """Run main() and return (exit code or None, stdout, stderr)."""
        plugins = [cls() for cls in self.classes.values()] if source == "explicit" else None
        modules = [ModuleInfo(FileFinder("/fake"), "fake_plugin", False)]
        with (
            patch.dict(os.environ, env, clear=True),
            patch("sys.argv", ["cvs", *argv]),
            patch("sys.stdout", new_callable=io.StringIO) as stdout,
            patch("sys.stderr", new_callable=io.StringIO) as stderr,
            # Last: patch() resolves its targets through importlib.import_module.
            patch("cvs.main.pkgutil.iter_modules", return_value=modules),
            patch("cvs.main.importlib.import_module", return_value=_fake_plugin_module(*self.classes.values())),
        ):
            try:
                main.main(plugins=plugins)
                code = None
            except SystemExit as e:
                code = e.code
        return code, stdout.getvalue(), stderr.getvalue()

    def test_hidden_command_is_absent_from_help_and_cannot_run(self):
        for source in ("explicit", "discovered"):
            for status, switch in (("beta", "CVS_BETA"), ("preview", "CVS_PREVIEW")):
                with self.subTest(source=source, status=status):
                    self.classes[status].run.reset_mock()
                    code, stdout, _ = self._main(source, ["--help"], {switch: "0"})
                    self.assertEqual(code, 0)
                    self.assertIn("the supported command", stdout)
                    self.assertNotIn(f"the {status} command", stdout)

                    code, _, stderr = self._main(source, [status], {switch: "0"})
                    self.assertEqual(code, 2)
                    self.assertIn("invalid choice", stderr)
                    self.classes[status].run.assert_not_called()

    def test_switch_on_dispatches_once_with_one_warning(self):
        warnings = {
            "beta": "cvs beta is a beta command (complete, but not tested end to end).\n",
            "preview": "cvs preview is a preview command (partly built; may change or break).\n",
        }
        for source in ("explicit", "discovered"):
            for status, switch in (("beta", "CVS_BETA"), ("preview", "CVS_PREVIEW")):
                with self.subTest(source=source, status=status):
                    self.classes[status].run.reset_mock()
                    code, stdout, stderr = self._main(source, ["--help"], {switch: "1"})
                    self.assertIn(f"the {status} command", stdout)

                    code, _, stderr = self._main(source, [status], {switch: "1"})
                    self.assertIsNone(code)
                    self.classes[status].run.assert_called_once()
                    self.assertEqual(stderr, warnings[status])

    def test_supported_command_runs_without_warning(self):
        for source in ("explicit", "discovered"):
            with self.subTest(source=source):
                self.classes["supported"].run.reset_mock()
                code, _, stderr = self._main(source, ["supported"], {})
                self.assertIsNone(code)
                self.classes["supported"].run.assert_called_once()
                self.assertEqual(stderr, "")

    def test_unknown_status_stops_main_before_parsing(self):
        self.classes["alpha"] = _fake_plugin_class("alpha")
        for source in ("explicit", "discovered"):
            with self.subTest(source=source), self.assertRaisesRegex(ValueError, r"^cvs alpha: unknown CLI status"):
                self._main(source, ["supported"], {})


if __name__ == "__main__":
    unittest.main()
