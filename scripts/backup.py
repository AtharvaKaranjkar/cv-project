"""Copy checkpoints and gain tables off this PC (git ignores both).

    python scripts/backup.py E:/gainnet-backup

Only new or changed files are copied. Nothing is ever deleted at the destination.
"""
import argparse
import hashlib
import shutil
from pathlib import Path

from gainnet.utils import ROOT, atomic_write, log_line

FOLDERS = ["checkpoints", "gain_tables"]


def _hash(path: Path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def backup(root: Path, destination: Path, folders=FOLDERS):
    """Returns (copied, unchanged)."""
    root, destination = root.resolve(), destination.resolve()
    if destination == root or root in destination.parents:
        raise ValueError("the destination must be outside the project folder")
    copied = unchanged = 0
    for folder in folders:
        for source in sorted((root / folder).rglob("*")):
            if not source.is_file() or source.suffix == ".tmp":
                continue
            target = destination / source.relative_to(root)
            stat = source.stat()
            if (target.exists() and target.stat().st_size == stat.st_size
                    and abs(target.stat().st_mtime - stat.st_mtime) <= 2):  # FAT has 2 s steps
                unchanged += 1
                continue
            with atomic_write(target) as tmp:
                shutil.copyfile(source, tmp)
                if _hash(tmp) != _hash(source):
                    raise OSError(f"copy of {source} does not match; run the backup again")
            shutil.copystat(source, target)
            copied += 1
    return copied, unchanged


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path, help="USB drive or synced cloud folder")
    args = parser.parse_args()
    copied, unchanged = backup(ROOT, args.destination)
    log_line(f"backup to {args.destination}: {copied} copied, {unchanged} unchanged")


if __name__ == "__main__":
    main()
