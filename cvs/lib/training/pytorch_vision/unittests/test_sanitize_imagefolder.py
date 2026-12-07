import importlib.util
import io
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

try:
    from PIL import Image
except ImportError:
    Image = None

_MODULE = Path(__file__).resolve().parents[5] / "build_tools" / "pytorch_vision" / "sanitize_imagefolder.py"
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


if __name__ == "__main__":
    unittest.main()
