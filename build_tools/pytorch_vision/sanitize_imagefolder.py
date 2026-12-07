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
changing any image; use a backup directory per dataset root.

usage:
    python sanitize_imagefolder.py <dataset root> [--fix --backup-dir DIR] [--workers N]
"""

import argparse
import filecmp
import os
import shutil
import sys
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


def _reencode(path, root, backup_dir):
    from PIL import Image

    backup = _backup_path(path, root, backup_dir)
    backup.parent.mkdir(parents=True, exist_ok=True)
    # Encode from the input itself, never from a backup that may predate it.
    with Image.open(path) as image:
        image = image.convert("RGB")
    if max(image.size) > MAX_SIDE:
        image.thumbnail((MAX_SIDE, MAX_SIDE), Image.LANCZOS)
    if not backup.exists():
        shutil.copy2(path, backup)
    # Replace atomically so an interrupted run leaves either the old file or the new one.
    temporary = Path(path).with_name(f".{Path(path).name}.sanitizing")
    try:
        image.save(temporary, format="JPEG", quality=95)
        shutil.copymode(path, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root")
    parser.add_argument("--fix", action="store_true")
    parser.add_argument("--backup-dir")
    parser.add_argument("--workers", type=int, default=32)
    args = parser.parse_args()
    if args.fix and not args.backup_dir:
        parser.error("--fix requires --backup-dir")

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
        _reencode(path, args.root, args.backup_dir)
        print(f"fixed {path}", flush=True)
    print(f"SCANNED {total} flagged={len(flagged)} fixed={len(flagged) if args.fix else 0}", flush=True)


if __name__ == "__main__":
    main()
