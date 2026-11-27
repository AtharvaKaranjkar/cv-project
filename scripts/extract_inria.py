"""Unpack only the Inria training images and masks from the .7z parts.

    python scripts/extract_inria.py --sevenzip <7z.exe> --archive <...7z.001> --out data/inria

Peak disk use is the parts plus the training files: the inner zip is never saved.
Nothing is deleted. Remove the parts only after this reports 180 images and 180 masks.
"""
import argparse
import subprocess
from pathlib import Path

from gainnet.data.stream_zip import extract_stream, inria_train_target
from gainnet.utils import log_line


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sevenzip", required=True)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    target = inria_train_target(args.out)

    def logged(name):
        path = target(name)
        if path is not None:
            log_line(f"extracting {name}")
        return path

    job = subprocess.Popen([args.sevenzip, "x", str(args.archive), "-so"], stdout=subprocess.PIPE)
    try:
        written = extract_stream(job.stdout, logged)
        while job.stdout.read(1 << 20):     # drain the central directory
            pass
    except BaseException:
        job.kill()
        raise
    if job.wait() != 0:
        raise SystemExit(f"7-Zip failed with exit code {job.returncode}")
    images = sum(p.parent.name == "images" for p in written)
    masks = len(written) - images
    log_line(f"done: {images} images, {masks} masks")
    if (images, masks) != (180, 180):
        raise SystemExit("expected 180 images and 180 masks: keep the archive parts")


if __name__ == "__main__":
    main()
