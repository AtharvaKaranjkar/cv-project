"""Download the Inria parts (resumable), then unpack the training files.

    python scripts/launch.py inria_download scripts/download_inria.py --sevenzip <7za.exe>

Run the same command again after any interruption. Nothing is deleted.
"""
import argparse
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

from gainnet.utils import ROOT, load_config, log_line

GIB = 2 ** 30


def size_of(path) -> int:
    return path.stat().st_size if path.exists() else 0


def download(url: str, path, expected: int) -> None:
    if size_of(path) > expected:
        raise SystemExit(f"{path} is larger than expected; inspect it before continuing")
    while size_of(path) < expected:
        log_line(f"{path.name}: {size_of(path) / GIB:.2f} of {expected / GIB:.2f} GiB")
        # no curl --retry: this loop restarts curl, which re-reads the size on disk
        job = subprocess.Popen(["curl", "--silent", "--show-error", "--fail", "--location",
                                "--speed-limit", "1000", "--speed-time", "120",
                                "--continue-at", "-", "--output", str(path), url])
        last = time.time()
        while job.poll() is None:
            time.sleep(2)
            if time.time() - last >= 60:
                last = time.time()
                log_line(f"{path.name}: {size_of(path) / GIB:.2f} of {expected / GIB:.2f} GiB")
        if job.returncode != 0:
            log_line(f"curl exit {job.returncode}; retrying in 30 s")
            time.sleep(30)
    if size_of(path) != expected:
        raise SystemExit(f"{path.name}: wrong size {size_of(path)}")
    log_line(f"{path.name}: complete")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sevenzip", required=True)
    parser.add_argument("--config", default=ROOT / "configs" / "inria_download.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    archive = ROOT / cfg["archive_dir"]
    archive.mkdir(parents=True, exist_ok=True)

    missing = sum(max(n - size_of(archive / name), 0) for name, n in cfg["parts"].items())
    free = shutil.disk_usage(archive).free
    log_line(f"to download {missing / GIB:.2f} GiB, free {free / GIB:.2f} GiB")
    if missing > free - 2 * GIB:
        raise SystemExit("not enough free disk space for the download")
    with ThreadPoolExecutor(cfg.get("connections", 1)) as pool:
        jobs = [pool.submit(download, cfg["base_url"] + name, archive / name, expected)
                for name, expected in cfg["parts"].items()]
        for job in jobs:
            job.result()        # raise if any part failed

    free = shutil.disk_usage(archive).free / GIB
    out = ROOT / cfg["output_dir"]
    already = sum(p.stat().st_size for p in out.rglob("*.tif")) / GIB if out.exists() else 0
    if free + already < cfg["min_free_gib_to_extract"]:
        raise SystemExit(f"only {free:.2f} GiB free: not extracting")
    log_line(f"extracting, free {free:.2f} GiB")
    code = subprocess.call([sys.executable, str(ROOT / "scripts" / "extract_inria.py"),
                            "--sevenzip", args.sevenzip,
                            "--archive", str(archive / next(iter(cfg["parts"]))),
                            "--out", str(out)])
    log_line(f"extraction exit {code}, free {shutil.disk_usage(archive).free / GIB:.2f} GiB")
    raise SystemExit(code)


if __name__ == "__main__":
    main()
