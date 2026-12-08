import json
import os
import tempfile
import unittest
from unittest import mock

from cvs.cli_plugins.list_plugin import ListPlugin
from cvs.lib.suite_metadata import suite_metadata_lib as metadata
from cvs.lib.suite_metadata.suite_metadata_lib import MetadataError

_CVS_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

_DEFAULTS = """
defaults:
  host_access: false
  gpus: true
  nics: none
  ssh: false
  installs: false
  host_software: false
  bmc: false
  node_count: null
"""


def _listed_suites():
    with mock.patch.dict(os.environ, {}, clear=False):
        os.environ.pop("CVS_EXTENSION_PKG_NAMES", None)
        return set(ListPlugin.discover_tests()["cvs"])


def _sample_config_paths():
    paths = set()

    def walk(node, prefix):
        if isinstance(node, dict):
            for key, value in node.items():
                paths.add(prefix + (key,))
                walk(value, prefix + (key,))

    for root, _, files in os.walk(os.path.join(_CVS_DIR, "input", "config_file")):
        for name in files:
            if name.endswith(".json"):
                with open(os.path.join(root, name)) as handle:
                    try:
                        walk(json.load(handle), ())
                    except ValueError:
                        continue
    return paths


class TestShippedFile(unittest.TestCase):
    def test_every_listed_suite_has_an_entry(self):
        missing = sorted(_listed_suites() - set(metadata.load()))
        self.assertEqual(missing, [], f"add these suites to {metadata.METADATA_FILE}")

    def test_every_entry_is_a_listed_suite(self):
        extra = sorted(set(metadata.load()) - _listed_suites())
        self.assertEqual(extra, [], f"remove or rename these entries in {metadata.METADATA_FILE}")

    def test_node_count_paths_exist_in_sample_configs(self):
        shipped = _sample_config_paths()
        for entry in metadata.load().values():
            if entry.node_count:
                with self.subTest(name=entry.name):
                    self.assertIn(entry.node_count, shipped)

    def test_entries_take_the_defaults(self):
        rvs, rccl, vllm = (metadata.lookup(n) for n in ("rvs_cvs", "rccl_perf", "vllm_single"))
        self.assertEqual((rvs.host_access, rvs.gpus, rvs.nics, rvs.ssh), (True, True, metadata.NICS_NONE, False))
        self.assertEqual(
            (rccl.nics, rccl.ssh, rccl.node_count), ("multi_node", True, ("rccl", "mpi_params", "no_of_nodes"))
        )
        self.assertEqual((vllm.host_access, vllm.nics, vllm.node_count), (False, metadata.NICS_NONE, None))
        self.assertIsNone(metadata.lookup("no_such_suite"))


class TestSchema(unittest.TestCase):
    def _load(self, text):
        handle = tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False)
        with handle:
            handle.write(text)
        self.addCleanup(os.remove, handle.name)
        return metadata.load(handle.name)

    def test_valid_file(self):
        loaded = self._load("schema_version: 1\n" + _DEFAULTS + "suites:\n  a: {}\n  b:\n    nics: per_node\n")
        self.assertEqual((loaded["a"].nics, loaded["b"].nics, loaded["b"].gpus), ("none", "per_node", True))

    def test_schema_errors_name_the_suite_and_key(self):
        cases = {
            "schema_version: 2\n" + _DEFAULTS + "suites:\n  a: {}\n": "schema_version: 1",
            "schema_version: 1\ndefaults:\n  gpus: true\nsuites:\n  a: {}\n": "missing bmc",
            "schema_version: 1\n" + _DEFAULTS + "suites:\n  a:\n    gpu: true\n": "suite a: unknown keys gpu",
            "schema_version: 1\n"
            + _DEFAULTS
            + "suites:\n  a:\n    ssh: yes please\n": "suite a: ssh must be true or false",
            "schema_version: 1\n" + _DEFAULTS + "suites:\n  a:\n    nics: some\n": "nics must be one of",
            "schema_version: 1\n" + _DEFAULTS + "suites:\n  a:\n    node_count: a..b\n": "dotted config key",
            "schema_version: 1\n" + _DEFAULTS + "suites:\n  a:\n": "suite a: expected a mapping",
            "schema_version: 1\n" + _DEFAULTS: "expected a suites mapping",
            "schema_version: [1\n": "while parsing",
        }
        for text, error in cases.items():
            with self.subTest(error=error), self.assertRaisesRegex(MetadataError, error):
                self._load(text)

    def test_missing_file(self):
        with self.assertRaisesRegex(MetadataError, "No such file"):
            metadata.load("/nonexistent/suite_metadata.yaml")


if __name__ == "__main__":
    unittest.main()
