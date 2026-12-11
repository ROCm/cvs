import os
import tempfile
import unittest
from unittest import mock

from cvs.cli_plugins import config_files


@mock.patch.dict(os.environ, {"CVS_PREVIEW": "1"})
class TestConfigFiles(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import cvs

        cvs_dir = os.path.dirname(cvs.__file__)
        cls.expected_roots = [
            os.path.join(cvs_dir, "input", "config_file"),
            os.path.join(cvs_dir, "input", "cluster_file"),
            os.path.join(cvs_dir, "input", "env_file"),
            os.path.join(cvs_dir, "input", "acceptance_manifest"),
        ]
        cls.manifest_root = cls.expected_roots[3]

    def test_find_config_roots(self):
        roots = config_files.find_config_roots()
        self.assertEqual(sorted(roots), sorted(self.expected_roots))

    def test_parse_scope_with_root_prefix(self):
        root_filter, subpath = config_files.parse_scope("config_file/rccl")
        self.assertEqual(root_filter, "config_file")
        self.assertEqual(subpath, "rccl")

    def test_parse_scope_without_root_prefix(self):
        root_filter, subpath = config_files.parse_scope("training/torchtitan")
        self.assertIsNone(root_filter)
        self.assertEqual(subpath, "training/torchtitan")

    def test_group_files_by_dir(self):
        grouped = config_files.group_files_by_dir(
            [
                "training/jax/a.json",
                "training/jax/b.json",
                "cluster.json",
            ]
        )
        self.assertEqual(grouped["training/jax"], ["training/jax/a.json", "training/jax/b.json"])
        self.assertEqual(grouped[""], ["cluster.json"])

    def test_group_dirs_by_first_segment(self):
        groups = config_files.group_dirs_by_first_segment(["training/jax", "training/torchtitan", "inference/atom"])
        self.assertEqual(
            groups["training"],
            ["training/jax/", "training/torchtitan/"],
        )
        self.assertEqual(groups["inference"], ["inference/atom/"])

    def test_collect_dir_entries(self):
        dirs, root_files = config_files.collect_dir_entries(["rccl/rccl_config.json", "cluster.json"])
        self.assertEqual(dirs, ["rccl"])
        self.assertEqual(root_files, ["cluster.json"])

    def test_list_config_files_training_scope(self):
        root = self.expected_roots[0]
        files = config_files.list_config_files(root, "training/torchtitan")
        self.assertTrue(files)
        self.assertTrue(all(path.startswith("training/torchtitan/") for path in files))

    def test_find_config_file(self):
        found = config_files.find_config_file(
            self.expected_roots,
            "platform/host_config.json",
        )
        self.assertIsNotNone(found)
        self.assertTrue(os.path.isfile(found))

    def test_copy_single_config(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            dest = os.path.join(tmpdir, "host_config.json")
            ok = config_files.copy_single_config(
                self.expected_roots,
                "platform/host_config.json",
                dest,
            )
            self.assertTrue(ok)
            self.assertTrue(os.path.exists(dest))

    def test_parse_scope_acceptance_manifest_prefix(self):
        root_filter, subpath = config_files.parse_scope("acceptance_manifest/mi325x_acceptance_manifest_v1.json")
        self.assertEqual(root_filter, "acceptance_manifest")
        self.assertEqual(subpath, "mi325x_acceptance_manifest_v1.json")

    def test_list_acceptance_manifests(self):
        roots = config_files.filter_roots(config_files.find_config_roots(), "acceptance_manifest")
        self.assertEqual(roots, [self.manifest_root])
        self.assertIn("mi325x_acceptance_manifest_v1.json", config_files.list_config_files(roots[0], ""))

    def test_acceptance_manifest_root_needs_cvs_preview(self):
        with mock.patch.dict(os.environ, {"CVS_PREVIEW": ""}):
            self.assertNotIn("acceptance_manifest", config_files.shown_root_names())
            self.assertNotIn(self.manifest_root, config_files.find_config_roots())
            self.assertEqual(
                config_files.parse_scope("acceptance_manifest/mi325x_acceptance_manifest_v1.json"),
                (None, "acceptance_manifest/mi325x_acceptance_manifest_v1.json"),
            )
        self.assertIn("acceptance_manifest", config_files.shown_root_names())

    def test_copy_acceptance_manifest(self):
        roots = config_files.filter_roots(config_files.find_config_roots(), "acceptance_manifest")
        with tempfile.TemporaryDirectory() as tmpdir:
            dest = os.path.join(tmpdir, "mi325x_acceptance_manifest.json")
            self.assertTrue(config_files.copy_single_config(roots, "mi325x_acceptance_manifest_v1.json", dest))
            with open(dest, "rb") as copied:
                copied_bytes = copied.read()
            with open(os.path.join(self.manifest_root, "mi325x_acceptance_manifest_v1.json"), "rb") as shipped:
                self.assertEqual(copied_bytes, shipped.read())

    def test_copy_all_configs(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            ok = config_files.copy_all_configs(self.expected_roots, tmpdir)
            self.assertTrue(ok)
            for root in self.expected_roots:
                label = os.path.basename(root)
                self.assertTrue(os.path.isdir(os.path.join(tmpdir, label)))


class TestThresholdFiles(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = tmp.name
        os.makedirs(os.path.join(self.root, "vllm"))
        for name, text in (
            ("named.json", '{"threshold_json": " mi325x_x_threshold.json "}'),
            ("placeholder.json", '{"threshold_json": "mi325x_x_threshold.json <changeme>"}'),
            ("only_placeholder.json", '{"threshold_json": "<changeme>"}'),
            ("missing.json", '{"threshold_json": "gone_threshold.json"}'),
            ("none.json", "{}"),
            ("list.json", "[]"),
            ("number.json", '{"threshold_json": 3}'),
            ("broken.json", "{"),
            ("mi325x_x_threshold.json", "{}"),
        ):
            with open(os.path.join(self.root, "vllm", name), "w") as f:
                f.write(text)

    def test_is_threshold_file(self):
        self.assertTrue(config_files.is_threshold_file("vllm/mi325x_x_threshold.json"))
        self.assertFalse(config_files.is_threshold_file("vllm/named.json"))

    def test_named_threshold(self):
        cases = (
            ("named.json", "mi325x_x_threshold.json"),
            ("placeholder.json", "mi325x_x_threshold.json <changeme>"),
            ("none.json", ""),
            ("list.json", ""),
            ("number.json", ""),
            ("broken.json", ""),
            ("absent.json", ""),
        )
        for name, expected in cases:
            with self.subTest(name=name):
                self.assertEqual(config_files.named_threshold(self.root, f"vllm/{name}"), expected)

    def test_threshold_path(self):
        cases = (
            ("named.json", "vllm/mi325x_x_threshold.json"),
            ("placeholder.json", "vllm/mi325x_x_threshold.json"),
            ("only_placeholder.json", ""),
            ("missing.json", ""),
            ("none.json", ""),
        )
        for name, expected in cases:
            with self.subTest(name=name):
                self.assertEqual(config_files.threshold_path(self.root, f"vllm/{name}"), expected)


if __name__ == "__main__":
    unittest.main()
