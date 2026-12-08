import argparse
import io
import os
import types
import unittest
from importlib.machinery import FileFinder
from pkgutil import ModuleInfo
from unittest.mock import MagicMock, patch

from cvs.cli_plugins.base import CliStatusMixin
from cvs.cli_plugins.monitor_plugin import MonitorPlugin as MonitorCommand
from cvs.monitors.base import MonitorPlugin, _discover_monitors


def _fake_monitor_class(status):
    class Monitor(MonitorPlugin):
        monitor = MagicMock()

        def get_name(self):
            return f"{status}_mon"

        def get_description(self):
            return f"the {status} monitor"

        def get_cli_status(self):
            return status

        def get_parser(self):
            parser = argparse.ArgumentParser()
            parser.add_argument("--hosts")
            return parser

    Monitor.__name__ = f"{status.capitalize()}Monitor"
    return Monitor


class TestMonitorCliStatus(unittest.TestCase):
    """`cvs monitor` with fake monitors found by the real discovery."""

    def setUp(self):
        self.classes = {status: _fake_monitor_class(status) for status in ("supported", "preview")}

    def _run(self, monitor, monitor_args, env):
        """Run `cvs monitor [monitor] [args]`; return (exit code or None, stdout, stderr)."""
        module = types.ModuleType("cvs.monitors.fake")
        for cls in self.classes.values():
            cls.__module__ = module.__name__
            setattr(module, cls.__name__, cls)
        found = [ModuleInfo(FileFinder("/fake"), "fake", False)]
        args = argparse.Namespace(monitor=monitor, monitor_args=list(monitor_args))
        with (
            patch.dict(os.environ, env, clear=True),
            patch("sys.stdout", new_callable=io.StringIO) as stdout,
            patch("sys.stderr", new_callable=io.StringIO) as stderr,
            # Last: patch() resolves its targets through importlib.import_module.
            patch("cvs.monitors.base.pkgutil.iter_modules", return_value=found),
            patch("cvs.monitors.base.importlib.import_module", return_value=module),
        ):
            try:
                MonitorCommand().run(args)
                code = None
            except SystemExit as e:
                code = e.code
        return code, stdout.getvalue(), stderr.getvalue()

    def test_monitors_are_supported_by_default(self):
        self.assertTrue(issubclass(MonitorPlugin, CliStatusMixin))

        class Plain(MonitorPlugin):
            get_name = get_description = get_parser = monitor = MagicMock()

        self.assertEqual(Plain().get_cli_status(), "supported")

    def test_preview_monitor_hidden_without_switch(self):
        _, stdout, _ = self._run(None, [], {"CVS_PREVIEW": "0"})
        self.assertIn("supported_mon - the supported monitor", stdout)
        self.assertNotIn("preview_mon", stdout)

        code, stdout, _ = self._run("preview_mon", ["--hosts", "h"], {"CVS_PREVIEW": "0"})
        self.assertEqual(code, 1)
        self.assertIn("Error: Monitor 'preview_mon' not found.", stdout)
        self.classes["preview"].monitor.assert_not_called()

    def test_preview_monitor_runs_with_switch_and_one_warning(self):
        _, stdout, _ = self._run(None, [], {"CVS_PREVIEW": "1"})
        self.assertIn("preview_mon - the preview monitor", stdout)

        code, _, stderr = self._run("preview_mon", ["--help"], {"CVS_PREVIEW": "1"})
        self.assertEqual(code, 0)
        self.assertEqual(stderr, "")

        code, _, stderr = self._run("preview_mon", ["--hosts", "h"], {"CVS_PREVIEW": "1"})
        self.assertIsNone(code)
        self.classes["preview"].monitor.assert_called_once()
        self.assertEqual(stderr, "cvs monitor preview_mon is a preview command (partly built; may change or break).\n")

    def test_supported_monitor_runs_without_warning(self):
        code, _, stderr = self._run("supported_mon", ["--hosts", "h"], {})
        self.assertIsNone(code)
        self.classes["supported"].monitor.assert_called_once()
        self.assertEqual(stderr, "")

    def test_unknown_status_names_the_monitor(self):
        self.classes["alpha"] = _fake_monitor_class("alpha")
        with self.assertRaisesRegex(ValueError, r"^cvs monitor alpha_mon: unknown CLI status 'alpha'"):
            self._run(None, [], {})


class TestShippedMonitors(unittest.TestCase):
    def test_every_shipped_monitor_has_a_known_status(self):
        with patch.dict(os.environ, {"CVS_BETA": "1", "CVS_PREVIEW": "1"}):
            names = set(_discover_monitors())
        self.assertIn("check_cluster_health", names)


if __name__ == "__main__":
    unittest.main()
