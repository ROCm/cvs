"""``_deep_merge`` combines the cluster file's container block with the variant's.

It runs on every test session, so its shape rules are pinned here.
"""

import importlib.util
import unittest
from pathlib import Path

_CONFTEST = Path(__file__).resolve().parents[4] / "tests" / "training" / "pytorch_vision" / "conftest.py"


def _load():
    spec = importlib.util.spec_from_file_location("_vision_conftest_under_test", _CONFTEST)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_deep_merge = _load()._deep_merge


class TestDeepMerge(unittest.TestCase):
    def test_nested_dicts_merge_key_by_key(self):
        base = {"runtime": {"name": "docker", "args": {"a": 1}}, "image": "x"}
        override = {"runtime": {"args": {"b": 2}}}
        self.assertEqual(
            _deep_merge(base, override),
            {"runtime": {"name": "docker", "args": {"a": 1, "b": 2}}, "image": "x"},
        )

    def test_override_replaces_a_non_dict_base_value_with_a_dict(self):
        self.assertEqual(
            _deep_merge({"launch": "none"}, {"launch": {"mode": "per_run"}}), {"launch": {"mode": "per_run"}}
        )

    def test_override_replaces_a_dict_base_value_with_a_scalar(self):
        self.assertEqual(_deep_merge({"launch": {"mode": "per_run"}}, {"launch": "none"}), {"launch": "none"})

    def test_a_key_only_in_the_override_is_added(self):
        self.assertEqual(_deep_merge({"a": 1}, {"b": 2}), {"a": 1, "b": 2})

    def test_neither_input_is_modified(self):
        base = {"a": {"x": 1}}
        override = {"a": {"y": 2}}
        _deep_merge(base, override)
        self.assertEqual(base, {"a": {"x": 1}})
        self.assertEqual(override, {"a": {"y": 2}})


if __name__ == "__main__":
    unittest.main()
