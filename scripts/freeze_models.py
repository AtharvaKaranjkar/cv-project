"""Retrain and save the best learned GainNet variant, (i) S1, for the test run.

    python scripts/freeze_models.py
The final round kept only its scores. Each seed is retrained with the same settings and
saved only after its val scores have been compared with the stored ones.
Test splits are never read.
"""
import json
from datetime import datetime

import numpy as np
import torch

from gainnet.evaluation.selection import Evaluator
from gainnet.selector.heads import utility
from gainnet.selector.train import SelectorData, load_splits, predict_heads, train_selector
from gainnet.train.runs import gpu_name
from gainnet.utils import ROOT, atomic_write, git_commit, load_config, log_run

SEEDS_DIR = ROOT / "results" / "selector" / "round2"
OUT = ROOT / "checkpoints" / "selector"


def params(cfg):
    return {**cfg["default"], "alpha_map": 0, "alpha_contrast": 0, "use_features": False}


def main():
    cfg = load_config(ROOT / "configs" / "selector.yaml")
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = "cuda" if torch.cuda.is_available() else "cpu"
    pool = load_splits(ROOT / cfg["table_dir"], cfg["dataset"], ["fold1", "fold2"])
    val = load_splits(ROOT / cfg["table_dir"], cfg["dataset"], ["val"])
    evaluator = Evaluator(*val)
    report = []
    for seed in cfg["seeds"]:
        started, commit = datetime.now().isoformat(timespec="seconds"), git_commit()
        data = SelectorData(pool, val, device)
        model, info, scores = train_selector(data, "semantic", params(cfg), cfg, seed)
        with np.load(SEEDS_DIR / "scores" / f"r2_d0_S1_s{seed}.npz") as saved:
            stored = saved["val"]
        # the same function the test run uses
        again = utility(predict_heads(model, data.tensors(*val)), info["risk"])
        again = again.cpu().numpy().astype(float)
        record = {
            "seed": seed, "risk": info["risk"], "epoch": info["epoch"],
            "max_abs_score_difference": float(np.abs(again - stored).max()),
            "val_capture_stored": evaluator.capture(stored, cfg["selection_budgets"], True),
            "val_capture_retrained": evaluator.capture(again, cfg["selection_budgets"], True)}
        print(record, flush=True)
        report.append(record)
        with atomic_write(OUT / f"final_S1_s{seed}.pt") as tmp:
            torch.save({"state": model.state_dict(), "stats": data.stats,
                        "params": params(cfg), "risk": info["risk"],
                        "n_classes": data.n_classes}, tmp)
        with atomic_write(OUT / f"final_S1_s{seed}_val.npz") as tmp, open(tmp, "wb") as f:
            np.savez_compressed(f, val=again)
        log_run(run_id=f"final_S1_s{seed}", phase="freeze", dataset=cfg["dataset"],
                git_commit=commit, seed=seed, gpu=gpu_name(), start_time=started,
                config_path="configs/selector.yaml",
                end_time=datetime.now().isoformat(timespec="seconds"), status="complete")
    with atomic_write(SEEDS_DIR / "frozen_S1.json") as tmp:
        tmp.write_text(json.dumps(report, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
