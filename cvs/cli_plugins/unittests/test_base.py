import io
import os
import unittest
from unittest import mock

from cvs.cli_plugins.base import (
    CLI_STATUSES,
    STATUS_SWITCHES,
    CliStatusMixin,
    SubcommandPlugin,
    cli_status_enabled,
    switch_enabled,
    visible_plugins,
    warn_if_not_supported,
)


class TestSwitchEnabled(unittest.TestCase):
    def test_values(self):
        cases = (
            ("1", True),
            ("on", True),
            (" TRUE ", True),
            ("Yes", True),
            ("0", False),
            ("off", False),
            ("no", False),
            ("2", False),
            ("", False),
        )
        for value, expected in cases:
            with self.subTest(value=value), mock.patch.dict(os.environ, {"CVS_PREVIEW": value}):
                self.assertEqual(switch_enabled("CVS_PREVIEW"), expected)

    def test_unset(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertFalse(switch_enabled("CVS_PREVIEW"))


class TestCliStatusEnabled(unittest.TestCase):
    def test_each_status_needs_only_its_own_switch(self):
        cases = (
            ({}, {"supported": True, "beta": False, "preview": False}),
            ({"CVS_BETA": "1"}, {"supported": True, "beta": True, "preview": False}),
            ({"CVS_PREVIEW": "1"}, {"supported": True, "beta": False, "preview": True}),
            ({"CVS_BETA": "1", "CVS_PREVIEW": "1"}, {"supported": True, "beta": True, "preview": True}),
        )
        for env, expected in cases:
            with mock.patch.dict(os.environ, env, clear=True):
                for status, shown in expected.items():
                    with self.subTest(env=env, status=status):
                        self.assertEqual(cli_status_enabled(status), shown)

    def test_unknown_status_is_refused(self):
        with self.assertRaisesRegex(
            ValueError, r"unknown CLI status 'alpha'; expected one of: supported, beta, preview"
        ):
            cli_status_enabled("alpha")

    def test_non_string_status_is_refused(self):
        for status in (None, ["preview"], 1):
            with self.subTest(status=status), self.assertRaisesRegex(ValueError, r"unknown CLI status"):
                cli_status_enabled(status)

    def test_every_status_has_a_description(self):
        self.assertEqual(set(CLI_STATUSES), {"supported", "beta", "preview"})
        self.assertTrue(all(CLI_STATUSES.values()))
        self.assertLessEqual(set(STATUS_SWITCHES), set(CLI_STATUSES))


class _Plugin(CliStatusMixin):
    def __init__(self, name, status=None):
        self.name = name
        self.status = status

    def get_name(self):
        return self.name

    def get_cli_status(self):
        return super().get_cli_status() if self.status is None else self.status


class _Misspelled(CliStatusMixin):
    def get_name(self):
        return "cluster_json"

    def get_cli_status(self):
        return "previw"


class _InheritsMisspelled(_Misspelled):
    def get_name(self):
        return "rack_cluster_json"


class TestCliStatusMixin(unittest.TestCase):
    def test_default_status_is_supported(self):
        self.assertEqual(_Plugin("demo").get_cli_status(), "supported")
        self.assertTrue(issubclass(SubcommandPlugin, CliStatusMixin))
        self.assertEqual(SubcommandPlugin().get_cli_status(), "supported")


class TestVisiblePlugins(unittest.TestCase):
    def _visible(self, env):
        plugins = [_Plugin(status, status) for status in ("supported", "beta", "preview")]
        with mock.patch.dict(os.environ, env, clear=True):
            return [plugin.get_name() for plugin in visible_plugins(plugins, "cvs")]

    def test_beta_and_preview_hidden_by_default(self):
        self.assertEqual(self._visible({}), ["supported"])
        self.assertEqual(self._visible({"CVS_BETA": "0", "CVS_PREVIEW": "0"}), ["supported"])

    def test_each_switch_shows_only_its_own_status_in_order(self):
        self.assertEqual(self._visible({"CVS_BETA": "1"}), ["supported", "beta"])
        self.assertEqual(self._visible({"CVS_PREVIEW": "1"}), ["supported", "preview"])
        self.assertEqual(self._visible({"CVS_BETA": "1", "CVS_PREVIEW": "1"}), ["supported", "beta", "preview"])

    def test_empty(self):
        self.assertEqual(visible_plugins([], "cvs"), [])

    def test_unknown_status_names_the_parent_and_plugin(self):
        plugins = [_Plugin("ok"), _Plugin("cluster_json", "alpha")]
        with self.assertRaisesRegex(ValueError, r"^cvs generate cluster_json: unknown CLI status 'alpha'"):
            visible_plugins(plugins, "cvs generate")

    def test_unknown_status_names_the_class_that_returns_it(self):
        for plugin in (_Misspelled(), _InheritsMisspelled()):
            with self.subTest(plugin=plugin.get_name()):
                with self.assertRaises(ValueError) as caught:
                    visible_plugins([plugin], "cvs generate")
                self.assertEqual(
                    str(caught.exception),
                    f"cvs generate {plugin.get_name()}: unknown CLI status 'previw'; expected one of: "
                    f"supported, beta, preview (returned by {__name__}._Misspelled.get_cli_status())",
                )


class TestWarnIfNotSupported(unittest.TestCase):
    def test_warning_per_status(self):
        cases = (
            ("supported", ""),
            ("beta", "cvs generate demo is a beta command (complete, but not tested end to end).\n"),
            ("preview", "cvs generate demo is a preview command (partly built; may change or break).\n"),
        )
        for status, expected in cases:
            with self.subTest(status=status), mock.patch("sys.stderr", new_callable=io.StringIO) as stderr:
                warn_if_not_supported(_Plugin("demo", status), "cvs generate")
                self.assertEqual(stderr.getvalue(), expected)


if __name__ == "__main__":
    unittest.main()
