"""One segmenter run from a config: data, model, training, run log. Rerun to resume."""
from datetime import datetime
from pathlib import Path

import torch
import yaml

from gainnet.data.images import STORES, resolve_ids
from gainnet.models.segmenter import Segmenter
from gainnet.train.segmentation import CoarseData, RefinerData, train_segmenter
from gainnet.utils import ROOT, git_commit, load_config, log_line, log_run, set_seed


def device_name() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def gpu_name() -> str:
    return torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"


def dataset_config(cfg: dict) -> dict:
    """Geometry and classes for the run; a run config may override them (tests)."""
    base = load_config(ROOT / "configs" / "datasets.yaml")[cfg["dataset"]]
    return {**base, **cfg.get("geometry", {})}


def checkpoint_dir(run_id: str, root=ROOT) -> Path:
    return Path(root) / "checkpoints" / run_id


def load_segmenter(run_dir, geometry, use_context: bool, device, **model_args) -> Segmenter:
    """The best-validation weights of a finished run."""
    model = Segmenter(len(geometry["classes"]), use_context, **model_args)
    state = torch.load(Path(run_dir) / "best.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state["model"])
    return model.to(device).eval()


def run_segmenter(cfg: dict, root=ROOT, model_args=None) -> Path:
    """cfg keys: run_id, dataset, data_dir, kind (coarse | refiner), context,
    train, val, coarse_run (refiner with context), training {...}."""
    root, model_args = Path(root), model_args or {}
    run_id, training = cfg["run_id"], dict(cfg["training"])
    run_dir = checkpoint_dir(run_id, root)
    log = root / "results" / "logs" / f"{run_id}.train.log"
    snapshot = root / "results" / "run_configs" / f"{run_id}.yaml"
    snapshot.parent.mkdir(parents=True, exist_ok=True)
    text = yaml.safe_dump(cfg, sort_keys=False)
    if snapshot.exists() and snapshot.read_text(encoding="utf-8") != text:
        raise ValueError(f"{run_id} already has a different config; use a new run_id")
    snapshot.write_text(text, encoding="utf-8")
    if (run_dir / "DONE").exists():
        log_line(f"{run_id}: already complete", log)
        return run_dir

    set_seed(training["seed"])
    device = device_name()
    geometry = dataset_config(cfg)
    splits = root / "splits" / f"{cfg['dataset']}.json"
    train_ids, val_ids = resolve_ids(cfg["train"], splits), resolve_ids(cfg["val"], splits)
    if set(train_ids) & set(val_ids):
        raise ValueError("training and validation images overlap")
    store = STORES[cfg["dataset"]](root / cfg["data_dir"], dict.fromkeys(train_ids + val_ids))
    use_context = bool(cfg.get("context", False))
    model = Segmenter(len(geometry["classes"]), use_context, **model_args).to(device)
    coarse = None
    if cfg["kind"] == "coarse":
        data = CoarseData(store, train_ids, training["thumbnail_long_side"])
    else:
        if use_context:
            coarse = load_segmenter(checkpoint_dir(cfg["coarse_run"], root), geometry, False,
                                    device, **model_args)
        data = RefinerData(store, train_ids, geometry, coarse,
                           training.get("thumbnail_long_side"), device)

    row = {"run_id": run_id, "phase": cfg["phase"], "dataset": cfg["dataset"],
           "config_path": snapshot.relative_to(root).as_posix(), "git_commit": git_commit(),
           "seed": training["seed"], "gpu": gpu_name(),
           "start_time": datetime.now().isoformat(timespec="seconds")}
    runs = root / "results" / "runs.csv"
    status, notes = "failed", ""
    try:
        done = train_segmenter(model, data, training, geometry, store, val_ids, run_dir, device,
                               log, coarse)
        status = "complete" if done >= training["iterations"] else "stopped"
    except BaseException as exc:
        notes = f"{type(exc).__name__}: {exc}"[:200]
        raise
    finally:
        log_run(runs, **row, end_time=datetime.now().isoformat(timespec="seconds"),
                status=status, notes=notes)
    if status != "complete":
        raise KeyboardInterrupt(f"{run_id} stopped early; run again to resume")
    (run_dir / "DONE").write_text("complete\n", encoding="utf-8")
    return run_dir
