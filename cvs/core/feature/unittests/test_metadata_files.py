import os
import unittest
from unittest import mock

import yaml

import cvs
from cvs.cli_plugins.list_plugin import CORE_PKG_NAME, ListPlugin
from cvs.core.feature.suite_metadata import SuiteMetadata, expand
from cvs.core.scheduler import Scheduler

CVS_DIR = os.path.dirname(cvs.__file__)
TESTS_DIR = os.path.join(CVS_DIR, "tests")
CONFIG_DIR = os.path.join(CVS_DIR, "input", "config_file")


def _core_suites():
    """Suites of the cvs package only; an installed extension adds suites whose metadata is not shipped here."""
    with mock.patch("cvs.cli_plugins.list_plugin.ExtensionConfig") as extension_config:
        extension_config.return_value.get_tests_dirs.return_value = []
        modules = ListPlugin.discover_tests()[CORE_PKG_NAME]
    return {name: os.path.join(CVS_DIR, *module.split(".")[1:-1]) for name, module in modules.items()}


class TestShippedMetadata(unittest.TestCase):
    """The shipped metadata files load and stay in step with the code they name."""

    @classmethod
    def setUpClass(cls):
        cls.suites = _core_suites()
        cls.metadata = SuiteMetadata.load([TESTS_DIR], [CONFIG_DIR], cls.suites)

    def test_schedulers_match_the_scheduler_enum(self):
        self.assertEqual(set(self.metadata.schedulers), {s.value for s in Scheduler})

    def test_every_discovered_suite_has_statuses(self):
        self.assertIn("rccl_perf", self.suites)
        for suite in self.suites:
            with self.subTest(suite=suite):
                parts = self.metadata.resolve(suite)
                self.assertEqual(list(parts["platforms"]), self.metadata.platforms)
                self.assertEqual(list(parts["schedulers"]), self.metadata.schedulers)

    def test_every_suite_has_an_entry_in_its_folder(self):
        for suite, directory in self.suites.items():
            path = os.path.join(directory, "_metadata.yaml")
            with self.subTest(suite=suite):
                self.assertTrue(os.path.isfile(path), f"{suite}: add {os.path.relpath(path, CVS_DIR)}")
                with open(path) as f:
                    listed = yaml.safe_load(f).get("suites") or {}
                self.assertIn(suite, listed, f"{suite}: no entry in {os.path.relpath(path, CVS_DIR)}")

    def test_platform_prefixed_configs_list_only_matching_platforms(self):
        for entry in self.metadata.configs:
            prefix = os.path.basename(entry["pattern"]).split("_", 1)[0]
            prefixed = expand(prefix, self.metadata.platforms)
            if prefixed and entry["platforms"] is not None:
                with self.subTest(config=entry["pattern"]):
                    self.assertLessEqual(set(entry["platforms"]), set(prefixed))

    def test_every_sample_config_serves_a_suite(self):
        for dirpath, _, files in os.walk(CONFIG_DIR):
            for name in files:
                config = os.path.relpath(os.path.join(dirpath, name), CONFIG_DIR).replace(os.sep, "/")
                if config.endswith(".json"):
                    with self.subTest(config=config):
                        self.assertTrue(self.metadata.config_owner(config)[0])

    def test_a_suite_is_supported_only_on_gpus_its_sample_configs_cover(self):
        covered = {}
        for dirpath, _, files in os.walk(CONFIG_DIR):
            for name in files:
                config = os.path.relpath(os.path.join(dirpath, name), CONFIG_DIR).replace(os.sep, "/")
                if config.endswith(".json") and not config.endswith("threshold.json"):
                    suites, platforms = self.metadata.config_owner(config)
                    for suite in suites:
                        covered.setdefault(suite, set()).update(platforms)
        self.assertIn("rccl_perf", covered)
        for suite, platforms in covered.items():
            statuses = self.metadata.resolve(suite)["platforms"]
            for platform in set(self.metadata.platforms) - platforms:
                with self.subTest(suite=suite, platform=platform):
                    self.assertNotEqual(statuses[platform][0], "supported")


if __name__ == "__main__":
    unittest.main()
