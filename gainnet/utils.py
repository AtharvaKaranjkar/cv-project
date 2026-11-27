"""Seeds, configs and the run log (CLAUDE.md research rules 3-5)."""
import csv
import os
import random
import subprocess
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]

RUN_FIELDS = ["run_id", "date", "phase", "dataset", "config_path", "git_commit", "seed",
              "gpu", "start_time", "end_time", "status", "notes"]


@contextmanager
def atomic_write(path):
    """Yield a temporary path; replace `path` with it only after a complete write.

    A shutdown part-way leaves the old file untouched (plus a stray *.tmp file).
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    yield tmp
    with open(tmp, "rb+") as f:
        os.fsync(f.fileno())        # on disk before the rename
    os.replace(tmp, path)


def log_line(message: str, path=None) -> None:
    """Timestamped line, flushed to the console and optionally forced to disk."""
    line = f"{datetime.now().isoformat(timespec='seconds')} {message}"
    print(line, flush=True)
    if path is not None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(line + "\n")
            f.flush()
            os.fsync(f.fileno())


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_config(path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def git_commit(root: Path = ROOT) -> str:
    """Current commit hash; '-dirty' marks uncommitted changes, 'none' if no commit."""
    def run(*args):
        return subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True)

    head = run("rev-parse", "HEAD")
    if head.returncode != 0:
        return "none"
    # only code and configs: result files written by earlier runs do not count
    changed = run("status", "--porcelain", "--", "gainnet", "scripts", "configs", "pyproject.toml")
    dirty = "-dirty" if changed.stdout.strip() else ""
    return head.stdout.strip() + dirty


def log_run(path: Path = ROOT / "results" / "runs.csv", **fields) -> None:
    """Append one row to runs.csv; unknown keys are an error."""
    unknown = set(fields) - set(RUN_FIELDS)
    if unknown:
        raise KeyError(f"unknown run fields: {sorted(unknown)}")
    fields.setdefault("date", datetime.now().date().isoformat())
    fields.setdefault("git_commit", git_commit())
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=RUN_FIELDS)
        if new:
            writer.writeheader()
        writer.writerow(fields)
