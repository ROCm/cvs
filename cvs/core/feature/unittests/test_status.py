import os
import unittest
from unittest import mock

from cvs.core.feature.status import CLI_STATUSES, STATUS_SWITCHES, cli_status_enabled, switch_enabled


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


if __name__ == "__main__":
    unittest.main()
