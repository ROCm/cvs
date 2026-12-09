import importlib.util
import io
import shutil
import tempfile
import os
import threading
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

try:
    from PIL import Image
except ImportError:
    Image = None

_MODULE = Path(__file__).resolve().parents[1] / "pytorch_vision" / "sanitize_imagefolder.py"
_spec = importlib.util.spec_from_file_location("sanitize_imagefolder", _MODULE)
sanitize = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sanitize)


class _SerialPool:
    """Stand-in for multiprocessing.Pool so the test needs no worker processes."""

    def __init__(self, workers):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def imap_unordered(self, function, items, chunksize=1):
        return map(function, items)


def _png_named_jpeg(path, color):
    """What ImageNet ships: a PNG payload under a .JPEG name."""
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (8, 8), color).save(path, format="PNG")


def _run(root, backup_dir):
    out, err = io.StringIO(), io.StringIO()
    argv = ["sanitize_imagefolder.py", str(root), "--fix", "--backup-dir", str(backup_dir), "--workers", "1"]
    with (
        mock.patch("sys.argv", argv),
        mock.patch.object(sanitize, "Pool", _SerialPool),
        redirect_stdout(out),
        redirect_stderr(err),
    ):
        try:
            sanitize.main()
            code = 0
        except SystemExit as exc:
            code = exc.code
    return code, out.getvalue(), err.getvalue()


def _pixel(path):
    with Image.open(path) as image:
        return image.convert("RGB").getpixel((0, 0))


@unittest.skipIf(Image is None, "needs Pillow")
class TestSanitizeImagefolder(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)

    def _root(self, name, color):
        root = self.tmp / name
        _png_named_jpeg(root / "train" / "class" / "sample.JPEG", color)
        return root

    def test_repairs_a_png_in_place_and_keeps_the_original(self):
        root = self._root("a", (250, 0, 0))
        code, _, _ = _run(root, self.tmp / "backup")
        self.assertEqual(code, 0)
        repaired = root / "train/class/sample.JPEG"
        self.assertEqual(repaired.read_bytes()[:2], b"\xff\xd8")
        self.assertEqual((self.tmp / "backup/train/class/sample.JPEG").read_bytes()[:4], b"\x89PNG")
        self.assertGreater(_pixel(repaired)[0], 200)
        self.assertEqual([p.name for p in repaired.parent.iterdir()], ["sample.JPEG"])

    def test_second_root_with_the_same_backup_dir_is_refused_and_untouched(self):
        red = self._root("red", (250, 0, 0))
        blue = self._root("blue", (0, 0, 250))
        self.assertEqual(_run(red, self.tmp / "backup")[0], 0)
        blue_before = (blue / "train/class/sample.JPEG").read_bytes()
        code, _, err = _run(blue, self.tmp / "backup")
        self.assertEqual(code, 1)
        self.assertIn("already hold different contents", err)
        self.assertEqual((blue / "train/class/sample.JPEG").read_bytes(), blue_before)
        self.assertGreater(_pixel(red / "train/class/sample.JPEG")[0], 200)

    def test_second_root_with_its_own_backup_dir_keeps_its_own_pixels(self):
        red = self._root("red", (250, 0, 0))
        blue = self._root("blue", (0, 0, 250))
        self.assertEqual(_run(red, self.tmp / "backup-red")[0], 0)
        self.assertEqual(_run(blue, self.tmp / "backup-blue")[0], 0)
        self.assertGreater(_pixel(blue / "train/class/sample.JPEG")[2], 200)
        self.assertLess(_pixel(blue / "train/class/sample.JPEG")[0], 60)

    def test_rerun_with_the_same_input_and_backup_is_allowed(self):
        root = self._root("a", (250, 0, 0))
        backup = self.tmp / "backup"
        # An interrupted run left the backup but not the repair.
        (backup / "train/class").mkdir(parents=True)
        (backup / "train/class/sample.JPEG").write_bytes((root / "train/class/sample.JPEG").read_bytes())
        self.assertEqual(_run(root, backup)[0], 0)
        self.assertEqual((root / "train/class/sample.JPEG").read_bytes()[:2], b"\xff\xd8")

    def test_backup_dir_equal_to_the_dataset_root_is_refused_and_the_bytes_are_unchanged(self):
        root = self._root("a", (250, 0, 0))
        original = (root / "train/class/sample.JPEG").read_bytes()
        code, _, _ = _run(root, root)
        self.assertNotEqual(code, 0)
        self.assertEqual((root / "train/class/sample.JPEG").read_bytes(), original)

    def test_an_equivalent_spelling_of_the_root_is_refused(self):
        root = self._root("a", (250, 0, 0))
        original = (root / "train/class/sample.JPEG").read_bytes()
        alias = self.tmp / "alias"
        alias.symlink_to(root)
        for backup in (alias, root / ".." / "a", root / "train"):
            with self.subTest(backup=str(backup)):
                self.assertNotEqual(_run(root, backup)[0], 0)
                self.assertEqual((root / "train/class/sample.JPEG").read_bytes(), original)

    def test_a_backup_that_resolves_to_the_file_itself_is_never_overwritten(self):
        root = self._root("a", (250, 0, 0))
        original = (root / "train/class/sample.JPEG").read_bytes()
        with self.assertRaisesRegex(RuntimeError, "the input itself"):
            sanitize._reencode(str(root / "train/class/sample.JPEG"), root, root)
        self.assertEqual((root / "train/class/sample.JPEG").read_bytes(), original)

    def test_an_overlapping_repair_waits_and_leaves_a_valid_jpeg_and_the_original(self):
        root = self._root("a", (250, 0, 0))
        sample = root / "train/class/sample.JPEG"
        original = sample.read_bytes()
        backup = self.tmp / "backup"
        blocked, outcome = threading.Event(), {}
        real_flock = sanitize.fcntl.flock
        second = threading.Thread(
            target=lambda: outcome.update(done=sanitize._reencode(str(sample), root, backup) or True)
        )

        def flock(handle, operation):
            if threading.current_thread() is second and operation == sanitize.fcntl.LOCK_EX:
                blocked.set()
            return real_flock(handle, operation)

        real_copymode = shutil.copymode

        def copymode_then_let_the_second_run_start(source, target):
            # Still inside the first repair's critical section.
            second.start()
            # Returns once the second repair is waiting on the lock, or has finished
            # without ever waiting, which the next assertion reports as a failure.
            while not blocked.is_set() and second.is_alive():
                pass
            self.assertTrue(blocked.is_set(), "the overlapping repair did not wait for the first one")
            self.assertNotIn("done", outcome)
            real_copymode(source, target)

        with (
            mock.patch.object(sanitize.fcntl, "flock", side_effect=flock),
            mock.patch.object(sanitize.shutil, "copymode", side_effect=copymode_then_let_the_second_run_start),
        ):
            sanitize._reencode(str(sample), root, backup)
        second.join()
        self.assertTrue(outcome["done"])
        self.assertEqual(sample.read_bytes()[:2], b"\xff\xd8")
        self.assertGreater(_pixel(sample)[0], 200)
        self.assertEqual((backup / "train/class/sample.JPEG").read_bytes(), original)
        self.assertEqual(sorted(p.name for p in sample.parent.iterdir()), ["sample.JPEG"])

    def test_two_roots_that_pass_the_preflight_together_cannot_replace_a_foreign_backup(self):
        red = self._root("red", (250, 0, 0))
        blue = self._root("blue", (0, 0, 250))
        backup = self.tmp / "backup"
        red_file, blue_file = red / "train/class/sample.JPEG", blue / "train/class/sample.JPEG"
        red_original, blue_original = red_file.read_bytes(), blue_file.read_bytes()
        # Both invocations see an empty backup directory before either one repairs.
        self.assertEqual(sanitize._backup_collisions([str(red_file)], red, backup), [])
        self.assertEqual(sanitize._backup_collisions([str(blue_file)], blue, backup), [])
        sanitize._reencode(str(red_file), red, backup)
        with self.assertRaisesRegex(sanitize.BackupConflict, "different contents"):
            sanitize._reencode(str(blue_file), blue, backup)
        self.assertEqual(blue_file.read_bytes(), blue_original)
        self.assertEqual((backup / "train/class/sample.JPEG").read_bytes(), red_original)
        self.assertEqual(sorted(p.name for p in blue_file.parent.iterdir()), ["sample.JPEG"])

    def test_a_backup_that_appears_during_the_copy_is_checked_against_the_input(self):
        root = self._root("a", (250, 0, 0))
        sample = root / "train/class/sample.JPEG"
        backup = self.tmp / "backup" / "train/class/sample.JPEG"
        backup.parent.mkdir(parents=True)
        original = sample.read_bytes()
        real_link = os.link

        def foreign_backup_wins(source, target):
            backup.write_bytes(b"another dataset's original")
            return real_link(source, target)

        with mock.patch.object(sanitize.os, "link", side_effect=foreign_backup_wins):
            with self.assertRaises(sanitize.BackupConflict):
                sanitize._backup_once(sample, backup)
        self.assertEqual(sample.read_bytes(), original)
        self.assertEqual(backup.read_bytes(), b"another dataset's original")

    def test_a_dangling_symlink_in_the_backup_slot_stops_the_repair_and_keeps_the_input(self):
        root = self._root("a", (250, 0, 0))
        sample = root / "train/class/sample.JPEG"
        backup = self.tmp / "backup" / "train/class" / "sample.JPEG"
        backup.parent.mkdir(parents=True)
        backup.symlink_to(self.tmp / "missing-original")
        original = sample.read_bytes()
        with self.assertRaises(sanitize.BackupConflict):
            sanitize._reencode(str(sample), root, self.tmp / "backup")
        self.assertEqual(sample.read_bytes(), original)
        self.assertTrue(backup.is_symlink())

    def test_an_existing_backup_is_never_overwritten_by_a_later_repair(self):
        root = self._root("a", (250, 0, 0))
        sample = root / "train/class/sample.JPEG"
        backup = self.tmp / "backup"
        (backup / "train/class").mkdir(parents=True)
        (backup / "train/class/sample.JPEG").write_bytes(sample.read_bytes())
        kept = (backup / "train/class/sample.JPEG").read_bytes()
        sanitize._reencode(str(sample), root, backup)
        self.assertEqual((backup / "train/class/sample.JPEG").read_bytes(), kept)
        self.assertEqual(sample.read_bytes()[:2], b"\xff\xd8")


if __name__ == "__main__":
    unittest.main()
