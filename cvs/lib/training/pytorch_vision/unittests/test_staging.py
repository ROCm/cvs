import json
import os
import shutil
import subprocess  # nosec B404 # fixed argv, no untrusted input
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from cvs.lib.training.pytorch_vision.staging import (
    effective_destination,
    remove_staged_dataset,
    stage_dataset,
    staged_container,
)
from cvs.lib.training.pytorch_vision.unittests.test_config_loader import _config, _thresholds
from cvs.lib.training.pytorch_vision.utils.config_loader import load_vision_variant


class _LocalHosts:
    """Runs the staging command on this machine as if it were one host."""

    def __init__(self):
        self.calls = 0

    def exec(self, command, timeout=None, detailed=False, print_console=True):
        self.calls += 1
        # Same as shell=True (/bin/sh -c) without tripping bandit B602; the command is the staging script under test.
        done = subprocess.run(["/bin/sh", "-c", command], capture_output=True, text=True)  # nosec B603
        return {"node0": {"output": done.stdout + done.stderr, "exit_code": done.returncode}}


def _staging(source, destination, enabled=True, remove_after_run=False):
    return SimpleNamespace(
        enabled=enabled,
        source=str(source),
        destination=str(destination),
        parallel_copies=4,
        timeout_s=60,
        remove_after_run=remove_after_run,
    )


@unittest.skipUnless(shutil.which("flock") and shutil.which("bash"), "needs bash and flock")
class TestStageDataset(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.source = self.root / "imagenet"
        for split, cls, name in (("train", "0001", "a.JPEG"), ("train", "0002", "b.JPEG"), ("val", "0001", "c.JPEG")):
            (self.source / split / cls).mkdir(parents=True, exist_ok=True)
            (self.source / split / cls / name).write_bytes(name.encode() * 100)
        (self.source / "MANIFEST.json").write_text("{}")
        (self.source / "val" / "README").write_text("second level")
        (self.source / "train" / "0001" / "extra").mkdir()
        (self.source / "train" / "0001" / "extra" / "deep.JPEG").write_bytes(b"deep")
        self.destination = self.root / "shm" / "cvs-imagenet"
        self.hosts = _LocalHosts()

    def _stage(self):
        return stage_dataset(self.hosts, ["node0"], _staging(self.source, self.destination))["node0"]

    def test_copies_every_file_and_marks_the_copy(self):
        summary = self._stage()
        self.assertIn("CVS_STAGE copied 6 files", summary)
        self.assertEqual((self.destination / "train/0002/b.JPEG").read_bytes(), b"b.JPEG" * 100)
        self.assertTrue((self.destination / ".cvs_staged").is_file())
        self.assertFalse((self.destination / ".cvs_staging").exists())

    def test_reuses_a_copy_that_still_matches_the_source(self):
        self._stage()
        self.assertIn("CVS_STAGE reused 6 files", self._stage())

    def _assert_cache_kept(self):
        marker = (self.destination / ".cvs_staged").read_text()
        with self.assertRaisesRegex(RuntimeError, "refusing to replace .* may still be reading"):
            self._stage()
        self.assertEqual((self.destination / ".cvs_staged").read_text(), marker)
        self.assertEqual((self.destination / "train/0002/b.JPEG").read_bytes(), b"b.JPEG" * 100)

    def test_refuses_to_replace_a_copy_when_the_source_gains_a_file(self):
        self._stage()
        (self.source / "val/0001/d.JPEG").write_bytes(b"new")
        self._assert_cache_kept()
        self.assertFalse((self.destination / "val/0001/d.JPEG").exists())

    def test_refuses_to_replace_a_copy_when_a_file_moves_to_another_class(self):
        self._stage()
        (self.source / "train/0002").joinpath("a.JPEG").write_bytes((self.source / "train/0001/a.JPEG").read_bytes())
        (self.source / "train/0001/a.JPEG").unlink()
        self._assert_cache_kept()
        self.assertTrue((self.destination / "train/0001/a.JPEG").is_file())

    def test_refuses_to_replace_a_copy_when_a_file_is_replaced_by_one_of_the_same_size(self):
        self._stage()
        target = self.source / "train/0002/b.JPEG"
        size = target.stat().st_size
        target.write_bytes(b"z" * size)
        stat = target.stat()
        os.utime(target, ns=(stat.st_atime_ns, stat.st_mtime_ns + 5_000_000_000))
        self._assert_cache_kept()

    def test_refuses_to_replace_a_copy_when_an_empty_class_directory_appears(self):
        self._stage()
        (self.source / "train/0003").mkdir()
        self._assert_cache_kept()
        self.assertFalse((self.destination / "train/0003").exists())

    def test_a_file_that_vanished_from_the_cache_is_not_reported_as_verified(self):
        self._stage()
        (self.destination / "train/0002/b.JPEG").unlink()
        with self.assertRaisesRegex(RuntimeError, "refusing to reuse .* no longer match the manifest"):
            self._stage()
        self.assertTrue((self.destination / ".cvs_staged").is_file())
        self.assertTrue((self.destination / "train/0001/a.JPEG").is_file())

    def test_a_class_directory_that_vanished_from_the_cache_is_not_reported_as_verified(self):
        self._stage()
        shutil.rmtree(self.destination / "train/0002")
        with self.assertRaisesRegex(RuntimeError, "refusing to reuse"):
            self._stage()
        self.assertTrue((self.destination / "train/0001/a.JPEG").is_file())

    def test_a_destination_that_is_an_ordinary_file_is_left_untouched(self):
        self.destination.parent.mkdir(parents=True)
        self.destination.write_text("not a dataset")
        with self.assertRaisesRegex(RuntimeError, "not a directory"):
            self._stage()
        self.assertEqual(self.destination.read_text(), "not a dataset")

    def test_a_destination_that_is_a_link_is_left_untouched(self):
        elsewhere = self.root / "elsewhere"
        elsewhere.mkdir()
        (elsewhere / "keep").write_text("mine")
        self.destination.parent.mkdir(parents=True)
        self.destination.symlink_to(elsewhere)
        with self.assertRaisesRegex(RuntimeError, "not a directory"):
            self._stage()
        self.assertEqual((elsewhere / "keep").read_text(), "mine")

    def test_an_interrupted_copy_is_still_recovered(self):
        self.destination.mkdir(parents=True)
        (self.destination / ".cvs_staging").write_text("")
        (self.destination / "partial").write_text("half")
        self.assertIn("CVS_STAGE copied 6 files", self._stage())
        self.assertFalse((self.destination / "partial").exists())

    def test_a_run_reading_a_copy_keeps_it_while_another_run_stages_a_changed_source(self):
        staging = _staging(self.source, self.destination, remove_after_run=True)
        stage_dataset(self.hosts, ["node0"], staging, "a")
        (self.source / "val/0001/d.JPEG").write_bytes(b"new")
        self.assertIn("CVS_STAGE copied 7 files", stage_dataset(self.hosts, ["node0"], staging, "b")["node0"])
        reader = Path(effective_destination(staging, "a"))
        self.assertEqual((reader / "train/0002/b.JPEG").read_bytes(), b"b.JPEG" * 100)
        self.assertFalse((reader / "val/0001/d.JPEG").exists())
        self.assertTrue((Path(effective_destination(staging, "b")) / "val/0001/d.JPEG").is_file())

    def test_rejects_a_symlinked_image(self):
        (self.source / "train/0002/link.JPEG").symlink_to(self.source / "train/0002/b.JPEG")
        with self.assertRaisesRegex(RuntimeError, r"symbolic link: \./train/0002/link\.JPEG"):
            self._stage()
        self.assertFalse((self.destination / ".cvs_staged").exists())

    def test_rejects_a_symlinked_class_directory(self):
        real = self.root / "elsewhere" / "0009"
        real.mkdir(parents=True)
        (real / "e.JPEG").write_bytes(b"e")
        (self.source / "train/0009").symlink_to(real)
        with self.assertRaisesRegex(RuntimeError, r"symbolic link: \./train/0009"):
            self._stage()
        self.assertFalse((self.destination / ".cvs_staged").exists())

    def test_rejects_a_destination_that_resolves_into_the_source(self):
        alias = self.root / "alias"
        alias.symlink_to(self.source)
        staging = _staging(self.source, alias / "local")
        with self.assertRaisesRegex(RuntimeError, "inside the source"):
            stage_dataset(self.hosts, ["node0"], staging)
        self.assertFalse((self.source / "local").exists())

    def test_rejects_a_source_that_resolves_into_the_destination(self):
        alias = self.root / "shm"
        nested = alias / "cvs-imagenet" / "images"
        nested.mkdir(parents=True)
        staging = _staging(nested, alias / "cvs-imagenet")
        with self.assertRaisesRegex(RuntimeError, "inside the destination"):
            stage_dataset(self.hosts, ["node0"], staging)

    def test_resumes_over_an_interrupted_copy(self):
        self.destination.mkdir(parents=True)
        (self.destination / ".cvs_staging").touch()
        (self.destination / "partial").write_text("x")
        self.assertIn("CVS_STAGE copied 6 files", self._stage())
        self.assertFalse((self.destination / "partial").exists())

    def test_leaves_a_directory_it_did_not_create(self):
        self.destination.mkdir(parents=True)
        (self.destination / "keep.txt").write_text("user data")
        with self.assertRaisesRegex(RuntimeError, "not created by CVS dataset staging"):
            self._stage()
        self.assertEqual((self.destination / "keep.txt").read_text(), "user data")

    def test_kept_copy_is_shared_across_runs(self):
        staging = _staging(self.source, self.destination)
        self.assertIn("CVS_STAGE copied", stage_dataset(self.hosts, ["node0"], staging, "a")["node0"])
        self.assertIn("CVS_STAGE reused", stage_dataset(self.hosts, ["node0"], staging, "b")["node0"])

    def test_disposable_copy_survives_another_runs_cleanup(self):
        staging = _staging(self.source, self.destination, remove_after_run=True)
        stage_dataset(self.hosts, ["node0"], staging, "a")
        self.assertIn("CVS_STAGE copied", stage_dataset(self.hosts, ["node0"], staging, "b")["node0"])
        remove_staged_dataset(self.hosts, ["node0"], staging, "a")
        reader = Path(effective_destination(staging, "b"))
        self.assertEqual((reader / "train/0002/b.JPEG").read_bytes(), b"b.JPEG" * 100)
        self.assertTrue((reader / ".cvs_staged").is_file())
        self.assertFalse(Path(effective_destination(staging, "a")).exists())

    def test_removes_a_staged_copy_after_the_run(self):
        self._stage()
        summary = remove_staged_dataset(self.hosts, ["node0"], _staging(self.source, self.destination))["node0"]
        self.assertIn("CVS_STAGE removed", summary)
        self.assertFalse(self.destination.exists())
        self.assertTrue((self.source / "train/0001/a.JPEG").is_file())

    def test_removal_keeps_a_directory_it_did_not_create(self):
        self.destination.mkdir(parents=True)
        (self.destination / "keep.txt").write_text("user data")
        summary = remove_staged_dataset(self.hosts, ["node0"], _staging(self.source, self.destination))["node0"]
        self.assertIn("CVS_STAGE kept", summary)
        self.assertTrue((self.destination / "keep.txt").is_file())

    def test_reports_a_missing_source(self):
        shutil.rmtree(self.source)
        with self.assertRaisesRegex(RuntimeError, "is not a directory"):
            self._stage()


class TestStagedContainer(unittest.TestCase):
    def test_mounts_the_staged_copy_in_place_of_the_source(self):
        container = {
            "runtime": {
                "args": {"volumes": ["/home/u:/home/u", "/weka/imagenet/:/datasets/imagenet-1k:ro"]},
            }
        }
        staged = staged_container(container, _staging("/weka/imagenet", "/dev/shm/cvs-imagenet"))  # nosec B108 # path on the target host or a fixture string, not a local temp file
        self.assertEqual(
            staged["runtime"]["args"]["volumes"],
            ["/home/u:/home/u", "/dev/shm/cvs-imagenet:/datasets/imagenet-1k:ro"],  # nosec B108 # path on the target host or a fixture string, not a local temp file
        )
        self.assertEqual(container["runtime"]["args"]["volumes"][1], "/weka/imagenet/:/datasets/imagenet-1k:ro")

    def test_disposable_copy_is_mounted_from_its_per_run_directory(self):
        container = {"runtime": {"args": {"volumes": ["/weka/imagenet:/datasets/imagenet-1k:ro"]}}}
        staging = _staging("/weka/imagenet", "/dev/shm/cvs-imagenet", remove_after_run=True)  # nosec B108 # path on the target host or a fixture string, not a local temp file
        staged = staged_container(container, staging, "abc123")
        expected = "/dev/shm/cvs-imagenet-abc123:/datasets/imagenet-1k:ro"  # nosec B108 # path on the target host or a fixture string, not a local temp file
        self.assertEqual(staged["runtime"]["args"]["volumes"], [expected])

    def test_a_kept_copy_is_mounted_read_only_whatever_the_config_says(self):
        for mode in ("", ":rw", ":ro"):
            with self.subTest(mode=mode):
                container = {"runtime": {"args": {"volumes": [f"/weka/imagenet:/datasets/imagenet-1k{mode}"]}}}
                staged = staged_container(container, _staging("/weka/imagenet", "/dev/shm/cvs-imagenet"))  # nosec B108 # path on the target host or a fixture string, not a local temp file
                self.assertEqual(
                    staged["runtime"]["args"]["volumes"],
                    ["/dev/shm/cvs-imagenet:/datasets/imagenet-1k:ro"],  # nosec B108 # path on the target host or a fixture string, not a local temp file
                )

    def test_a_disposable_copy_keeps_the_configured_mode(self):
        container = {"runtime": {"args": {"volumes": ["/weka/imagenet:/datasets/imagenet-1k:rw"]}}}
        staging = _staging("/weka/imagenet", "/dev/shm/cvs-imagenet", remove_after_run=True)  # nosec B108 # path on the target host or a fixture string, not a local temp file
        staged = staged_container(container, staging, "abc123")
        self.assertEqual(
            staged["runtime"]["args"]["volumes"],
            ["/dev/shm/cvs-imagenet-abc123:/datasets/imagenet-1k:rw"],  # nosec B108 # path on the target host or a fixture string, not a local temp file
        )

    def test_disabled_staging_keeps_the_container_spec(self):
        container = {"runtime": {"args": {"volumes": ["/weka/imagenet:/datasets/imagenet-1k:ro"]}}}
        self.assertIs(staged_container(container, _staging("/weka/imagenet", "/dev/shm/x", enabled=False)), container)  # nosec B108 # path on the target host or a fixture string, not a local temp file


class TestStagingConfig(unittest.TestCase):
    def _load(self, staging, volumes=("/weka/imagenet:/datasets/imagenet-1k:ro",)):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        config = _config()
        config["container"]["runtime"]["args"] = {"volumes": list(volumes)}
        config["training"]["dataset_staging"] = staging
        (root / "w1_config.json").write_text(json.dumps(config))
        (root / "w1_threshold.json").write_text(json.dumps(_thresholds()))
        return load_vision_variant(root / "w1_config.json", {"username": "tester"})

    def test_accepts_a_source_that_is_a_volume(self):
        variant = self._load({"enabled": True, "source": "/weka/imagenet/", "destination": "/dev/shm/cvs-imagenet"})  # nosec B108 # path on the target host or a fixture string, not a local temp file
        self.assertEqual(variant.training.dataset_staging.parallel_copies, 48)
        self.assertFalse(variant.training.dataset_staging.remove_after_run)

    def test_rejects_a_source_that_no_volume_mounts(self):
        with self.assertRaisesRegex(ValueError, "host side of a container volume"):
            self._load({"enabled": True, "source": "/other", "destination": "/dev/shm/cvs-imagenet"})  # nosec B108 # path on the target host or a fixture string, not a local temp file

    def test_rejects_nested_or_top_level_destinations(self):
        for destination, message in (
            ("/weka/imagenet/copy", "must not contain each other"),
            ("/dev", "dedicated directory"),
            ("relative/path", "absolute paths"),
        ):
            with self.subTest(destination=destination), self.assertRaisesRegex(ValueError, message):
                self._load({"enabled": True, "source": "/weka/imagenet", "destination": destination})

    def test_disabled_staging_needs_no_paths(self):
        self.assertFalse(self._load({"enabled": False}).training.dataset_staging.enabled)


if __name__ == "__main__":
    unittest.main()
