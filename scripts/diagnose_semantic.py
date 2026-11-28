"""Why does the semantic stream not beat the scalar network? Val only; diagnostics.

    python scripts/diagnose_semantic.py
Trains the semantic-stream selector (no map or contrastive loss) with and without the
256-channel coarse features, on each fold and on both. Fold 2 tables come from pair A,
the pair that also produces val; fold 1 tables come from pair B.
"""
from datetime import datetime

import numpy as np
import pandas as pd
import torch

from gainnet.evaluation.selection import Evaluator
from gainnet.selector.heads import utility
from gainnet.selector.train import SelectorData, load_splits, predict_heads, train_selector
from gainnet.utils import ROOT, atomic_write, git_commit, load_config, log_run


def main():
    started, commit = datetime.now().isoformat(timespec="seconds"), git_commit()
    cfg = load_config(ROOT / "configs" / "selector.yaml")
    torch.backends.cudnn.deterministic = True
    device = "cuda" if torch.cuda.is_available() else "cpu"
    directory = ROOT / cfg["table_dir"]
    val = load_splits(directory, cfg["dataset"], ["val"])
    params = {**cfg["default"], "alpha_map": 0, "alpha_contrast": 0}
    rows = []
    for folds in (["fold1", "fold2"], ["fold2"], ["fold1"]):
        train = load_splits(directory, cfg["dataset"], folds)
        for features in (True, False):
            data = SelectorData(train, val, device)
            if not features:
                data.train["features"] = torch.zeros_like(data.train["features"])
                data.val["features"] = torch.zeros_like(data.val["features"])
            on_train = Evaluator(*train)
            for seed in cfg["seeds"]:
                model, info, _ = train_selector(data, "semantic", params, cfg, seed)
                scores = utility(predict_heads(model, data.train), info["risk"])
                rows.append({
                    "train_folds": "+".join(folds), "coarse_features": features, "seed": seed,
                    "val_capture": info["capture"], "best_epoch": info["epoch"],
                    "train_capture": on_train.capture(scores.cpu().numpy().astype(float),
                                                      cfg["selection_budgets"], True)})
    frame = pd.DataFrame(rows)
    path = ROOT / "results" / "selector" / "diagnose_semantic_by_seed.csv"
    with atomic_write(path) as tmp:
        frame.to_csv(tmp, index=False)
    summary = frame.groupby(["train_folds", "coarse_features"], sort=False)[
        ["val_capture", "train_capture", "best_epoch"]].mean()
    print(summary.round(3).to_string())
    log_run(run_id="inria_diagnose_semantic", phase="diagnostic", dataset=cfg["dataset"],
            git_commit=commit, config_path="scripts/diagnose_semantic.py", seed="0,1,2",
            start_time=started, end_time=datetime.now().isoformat(timespec="seconds"),
            status="complete", notes="val only")
    assert np.isfinite(frame["val_capture"]).all()


if __name__ == "__main__":
    main()
