import io
import os
import unittest
from unittest import mock

from cvs.cli_plugins.base import (
    CliStatusMixin,
    SubcommandPlugin,
    check_selector_value,
    parse_selector,
    visible_plugins,
    warn_if_not_supported,
)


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


class TestParseSelector(unittest.TestCase):
    def test_terms(self):
        self.assertEqual(
            parse_selector("platform=MI355X, scheduler = k8s", ("platform", "scheduler")),
            {"platform": "mi355x", "scheduler": "k8s"},
        )

    def test_refused(self):
        cases = (
            ("platform", "expected key=value, got 'platform'"),
            ("platform=", "expected key=value"),
            ("platform=a,", "expected key=value, got ''"),
            ("gpu=a", "unknown key 'gpu'; keys: platform, scheduler"),
            ("platform=a,platform=b", "platform given twice"),
        )
        for text, message in cases:
            with self.subTest(text=text), self.assertRaisesRegex(ValueError, message):
                parse_selector(text, ("platform", "scheduler"))


class TestCheckSelectorValue(unittest.TestCase):
    def test_known_value_passes(self):
        self.assertIsNone(check_selector_value("platform", "mi300x", ["mi300x", "mi355x"]))

    def test_unknown_value_names_the_closest_and_the_known_values(self):
        with self.assertRaises(ValueError) as caught:
            check_selector_value("platform", "mi355", ["mi300x", "mi355x"])
        self.assertEqual(str(caught.exception), "unknown platform 'mi355'; did you mean mi355x? (known: mi300x,mi355x)")
        with self.assertRaises(ValueError) as caught:
            check_selector_value("platform", "zzz", ["mi300x"])
        self.assertEqual(str(caught.exception), "unknown platform 'zzz' (known: mi300x)")

    def test_a_long_known_list_is_cut_and_points_to_show_selectors(self):
        known = [f"suite_{i:02}" for i in range(30)]
        with self.assertRaisesRegex(
            ValueError, r"suite_00,.*\.\.\. \(\+\d+ more\); --show-selectors lists them all\)$"
        ):
            check_selector_value("suite", "nope", known)


if __name__ == "__main__":
    unittest.main()
