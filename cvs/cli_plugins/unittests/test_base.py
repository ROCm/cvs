import os
import unittest
from unittest import mock

from cvs.cli_plugins.base import PREVIEW_ENV, SubcommandPlugin, preview_enabled


class TestPreviewEnabled(unittest.TestCase):
    def test_values(self):
        cases = (("1", True), ("on", True), (" TRUE ", True), ("0", False), ("off", False), ("yes", False), ("", False))
        for value, expected in cases:
            with self.subTest(value=value), mock.patch.dict(os.environ, {PREVIEW_ENV: value}):
                self.assertEqual(preview_enabled(), expected)

    def test_unset(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertFalse(preview_enabled())

    def test_plugins_are_not_preview_only_by_default(self):
        self.assertFalse(SubcommandPlugin.preview_only)


if __name__ == "__main__":
    unittest.main()
