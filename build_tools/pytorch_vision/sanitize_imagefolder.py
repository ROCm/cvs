"""Find and re-encode ImageFolder files that rocAL cannot decode.

rocAL decodes every ``.JPEG`` with TurboJPEG. A file whose payload is not a
JPEG aborts the whole training process: ImageNet-1k train ships one PNG named
``.JPEG`` (n02105855_2933, class index 230), and it crashes rocAL partway
through any run long enough to reach it. CMYK/YCCK JPEGs are flagged too.

rocAL decodes into a buffer of at most 1000x1000 (``max_decoded_width`` and
``max_decoded_height``), and TurboJPEG can only scale down by up to 1/8, so a
side longer than 8000 pixels overruns that buffer and segfaults inside
libjpeg. ImageNet-1k train has one such file (9331x2105, class index 718).

The scan reads only file headers. With ``--fix`` each flagged file is copied
to ``--backup-dir`` (same relative path) and rewritten in place as an RGB JPEG,
encoded from the file as it is now. A backup already there with different
contents belongs to another dataset or an earlier repair, so the run stops before
changing any image; use a backup directory per dataset root. The backup directory
must be a different place from the dataset, or the copy would be the only original.
Repairs of one image are serialized with a lock file in the backup directory, so
two overlapping runs cannot lose either the original or a valid result.

usage:
    python sanitize_imagefolder.py <dataset root> [--fix --backup-dir DIR] [--workers N]
"""

import argparse
import contextlib
import fcntl
import filecmp
import os
import shutil
import sys
import tempfile
from multiprocessing import Pool
from pathlib import Path

MAX_SIDE = 8 * 1000
SOF = {0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF}
HEADER_BYTES = 1 << 20


def classify(path):
    """Return a problem string, or None for a 1- or 3-component JPEG."""
    try:
        with open(path, "rb") as handle:
            data = handle.read(HEADER_BYTES)
    except OSError as exc:
        return f"unreadable:{exc.errno}"
    if data[:2] != b"\xff\xd8":
        return "not_jpeg:" + data[:8].hex()
    index = 2
    while index + 4 <= len(data):
        if data[index] != 0xFF:
            return None
        marker = data[index + 1]
        if marker == 0xFF:
            index += 1
            continue
        if marker in SOF:
            if index + 10 > len(data):
                return None
            components = data[index + 9]
            if components not in (1, 3):
                return f"components:{components}"
            height = int.from_bytes(data[index + 5 : index + 7], "big")
            width = int.from_bytes(data[index + 7 : index + 9], "big")
            return f"oversize:{width}x{height}" if max(width, height) > MAX_SIDE else None
        index += 2 + int.from_bytes(data[index + 2 : index + 4], "big")
    return None


def _check(path):
    return path, classify(path)


def _files(root):
    for split in ("train", "val"):
        split_dir = Path(root) / split
        if not split_dir.is_dir():
            continue
        for class_dir in os.scandir(split_dir):
            if class_dir.is_dir():
                for item in os.scandir(class_dir.path):
                    yield item.path


def _backup_path(path, root, backup_dir):
    return Path(backup_dir) / Path(path).relative_to(root)


def _backup_collisions(flagged, root, backup_dir):
    """Backups that exist and do not hold the flagged file's current contents."""
    collisions = []
    for path in flagged:
        backup = _backup_path(path, root, backup_dir)
        if backup.exists() and not filecmp.cmp(path, backup, shallow=False):
            collisions.append(str(backup))
    return collisions


def _reject_aliased_backup(root, backup_dir):
    """Stop before any repair when the backup could be the input itself."""
    real_root, real_backup = Path(root).resolve(), Path(backup_dir).resolve()
    if real_backup == real_root or real_root in real_backup.parents:
        raise SystemExit(
            f"refusing to --fix: --backup-dir {backup_dir} resolves to {real_backup}, which is the dataset "
            f"root {real_root} or inside it, so the backup would not be an independent original"
        )


@contextlib.contextmanager
def _exclusive(lock_path):
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with open(lock_path, "a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


class BackupConflict(RuntimeError):
    """The backup slot holds a different original than the file about to be replaced."""


def _require_matching_backup(path, backup):
    # A dangling symlink is not "absent": exists() is false for it, but the name is taken.
    if backup.is_symlink() or (backup.exists() and not backup.is_file()):
        raise BackupConflict(
            f"{backup} is occupied by something other than a regular file, so replacing the input would "
            "lose its original; the input is unchanged"
        )
    if backup.exists() and not filecmp.cmp(path, backup, shallow=False):
        raise BackupConflict(
            f"{backup} already holds different contents than {path}, so replacing the input would lose its "
            "original; the input is unchanged (was --backup-dir used for another dataset?)"
        )


def _backup_once(path, backup):
    """Copy ``path`` to ``backup`` unless a backup of these exact bytes is already there.

    An existing backup is accepted only when it matches the still-unmodified input; a
    different one means another dataset owns the slot, and the caller must not replace
    the input.
    """
    descriptor, temporary = tempfile.mkstemp(dir=backup.parent, prefix=f".{backup.name}.", suffix=".copy")
    os.close(descriptor)
    try:
        shutil.copy2(path, temporary)
        try:
            # A hard link fails when the backup exists, so it is never overwritten.
            os.link(temporary, backup)
        except FileExistsError:
            # The name is taken, so the slot is safe only if its occupant is an independent
            # regular file with the input's bytes; a dangling symlink must not pass here.
            if backup.is_symlink() or not backup.is_file():
                raise BackupConflict(
                    f"{backup} is occupied by something other than a regular file; the input is unchanged"
                )
            _require_matching_backup(path, backup)
    finally:
        Path(temporary).unlink(missing_ok=True)


def _reencode(path, root, backup_dir):
    from PIL import Image

    backup = _backup_path(path, root, backup_dir)
    backup.parent.mkdir(parents=True, exist_ok=True)
    if backup.resolve() == Path(path).resolve():
        raise RuntimeError(f"backup {backup} is the input itself; refusing to overwrite the only original")
    with _exclusive(backup.with_name(f".{backup.name}.lock")):
        if classify(path) is None:
            # Another run repaired it while this one waited for the lock.
            return
        # The preflight saw the slot empty or matching, but another repair may have
        # filled it since; decide again now that no one else can write it.
        _require_matching_backup(path, backup)
        # Encode from the input itself, never from a backup that may predate it.
        with Image.open(path) as image:
            image = image.convert("RGB")
        if max(image.size) > MAX_SIDE:
            image.thumbnail((MAX_SIDE, MAX_SIDE), Image.LANCZOS)
        _backup_once(path, backup)
        # An exclusively created sibling, replaced atomically, so an interrupted run
        # leaves either the old file or the new one.
        descriptor, temporary = tempfile.mkstemp(
            dir=Path(path).parent, prefix=f".{Path(path).name}.", suffix=".sanitizing"
        )
        os.close(descriptor)
        try:
            image.save(temporary, format="JPEG", quality=95)
            shutil.copymode(path, temporary)
            os.replace(temporary, path)
        finally:
            Path(temporary).unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root")
    parser.add_argument("--fix", action="store_true")
    parser.add_argument("--backup-dir")
    parser.add_argument("--workers", type=int, default=32)
    args = parser.parse_args()
    if args.fix and not args.backup_dir:
        parser.error("--fix requires --backup-dir")
    if args.fix:
        _reject_aliased_backup(args.root, args.backup_dir)

    flagged = []
    total = 0
    with Pool(args.workers) as pool:
        for path, problem in pool.imap_unordered(_check, _files(args.root), chunksize=256):
            total += 1
            if problem:
                flagged.append(path)
                print(f"{problem} {path}", flush=True)
    if args.fix:
        collisions = _backup_collisions(flagged, args.root, args.backup_dir)
        if collisions:
            print(
                "refusing to --fix: these backups already hold different contents, so --backup-dir "
                f"was used for another dataset or an earlier repair: {collisions}",
                file=sys.stderr,
            )
            sys.exit(1)
    for path in flagged if args.fix else []:
        try:
            _reencode(path, args.root, args.backup_dir)
        except BackupConflict as error:
            print(f"refusing to --fix {path}: {error}", file=sys.stderr)
            sys.exit(1)
        print(f"fixed {path}", flush=True)
    print(f"SCANNED {total} flagged={len(flagged)} fixed={len(flagged) if args.fix else 0}", flush=True)


if __name__ == "__main__":
    main()
