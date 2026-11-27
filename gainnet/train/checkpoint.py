"""Atomic checkpoints and automatic resume (CLAUDE.md: all training is resumable)."""
import random
import re
import signal
from pathlib import Path

import numpy as np
import torch

from gainnet.utils import atomic_write, log_line

PATTERN = re.compile(r"ckpt_(\d{8})\.pt")


def rng_state() -> dict:
    name, keys, pos, has_gauss, cached = np.random.get_state()
    state = {"python": random.getstate(),
             "numpy": (name, keys.tolist(), pos, has_gauss, cached),
             "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def set_rng_state(state: dict) -> None:
    random.setstate(state["python"])
    name, keys, pos, has_gauss, cached = state["numpy"]
    np.random.set_state((name, np.array(keys, dtype=np.uint32), pos, has_gauss, cached))
    torch.set_rng_state(state["torch"].cpu())
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda"]])


def _save(state: dict, path: Path) -> None:
    with atomic_write(path) as tmp:
        torch.save(state, tmp)


def checkpoints(run_dir) -> list:
    """Periodic checkpoints, oldest first."""
    return sorted(p for p in Path(run_dir).glob("ckpt_*.pt") if PATTERN.fullmatch(p.name))


class Trainable:
    """Everything that has to survive a restart. scheduler and scaler may be None."""

    def __init__(self, model, optimiser, scheduler=None, scaler=None):
        self.parts = {k: v for k, v in dict(model=model, optimiser=optimiser,
                                            scheduler=scheduler, scaler=scaler).items()
                      if v is not None}

    def state(self, iteration: int, extra: dict) -> dict:
        return {"iteration": iteration, "extra": extra, "rng": rng_state(),
                **{k: v.state_dict() for k, v in self.parts.items()}}

    def save(self, run_dir, iteration: int, extra: dict, keep: int = 2) -> Path:
        """Write ckpt_<iteration>.pt, then drop periodic checkpoints beyond `keep`."""
        path = Path(run_dir) / f"ckpt_{iteration:08d}.pt"
        _save(self.state(iteration, extra), path)
        for old in checkpoints(run_dir)[:-keep]:
            if old != path:
                old.unlink()
        return path

    def save_best(self, run_dir, iteration: int, extra: dict) -> None:
        _save(self.state(iteration, extra), Path(run_dir) / "best.pt")

    def resume(self, run_dir, log=None, map_location="cpu"):
        """Load the newest readable checkpoint. Returns (iteration, extra)."""
        found = checkpoints(run_dir)
        for path in reversed(found):
            try:
                state = torch.load(path, map_location=map_location, weights_only=True)
            except Exception as exc:
                log_line(f"skipping unreadable checkpoint {path.name}: {type(exc).__name__}", log)
                continue
            for key, part in self.parts.items():
                part.load_state_dict(state[key])
            set_rng_state(state["rng"])
            log_line(f"resumed from {path.name}", log)
            return state["iteration"], state["extra"]
        if found:
            # never restart from zero silently over existing work
            raise RuntimeError(f"checkpoints exist in {run_dir} but none can be read")
        return 0, {}


class _StopRequest:
    """Turn Ctrl+C / Ctrl+Break into 'finish this iteration, save, exit'."""

    def __enter__(self):
        self.requested = False
        names = [n for n in ("SIGINT", "SIGTERM", "SIGBREAK") if hasattr(signal, n)]
        self.old = {getattr(signal, n): signal.signal(getattr(signal, n), self._handle)
                    for n in names}
        return self

    def _handle(self, *_):
        self.requested = True

    def __exit__(self, *_):
        for sig, handler in self.old.items():
            signal.signal(sig, handler)


def train_loop(run_dir, trainable: Trainable, step_fn, total: int, every: int = 1000,
               log=None, log_every: int = 50, validate_fn=None) -> int:
    """Run step_fn(iteration) -> loss until `total`, resuming automatically.

    The data order must depend only on (seed, iteration), because loader position
    is not part of the checkpoint. validate_fn() -> score (higher is better) runs
    at each checkpoint and keeps best.pt. Returns the last completed iteration.
    """
    iteration, extra = trainable.resume(run_dir, log)
    with _StopRequest() as stop:
        while iteration < total and not stop.requested:
            loss = step_fn(iteration)
            iteration += 1
            if iteration % log_every == 0:
                log_line(f"iter {iteration}/{total} loss {float(loss):.5f}", log)
            if iteration % every == 0 or iteration == total or stop.requested:
                periodic = iteration % every == 0 or iteration == total
                if validate_fn is not None and periodic:
                    score = float(validate_fn())
                    log_line(f"iter {iteration} validation {score:.5f}", log)
                    if score > extra.get("best_score", float("-inf")):
                        extra = {**extra, "best_score": score, "best_iteration": iteration}
                        trainable.save_best(run_dir, iteration, extra)
                trainable.save(run_dir, iteration, extra)
                log_line(f"checkpoint at iteration {iteration}", log)
    return iteration
