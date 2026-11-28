"""The final selector round and its pre-registered stop rule (docs/deviations.md).

    python scripts/final_round.py
Variants (i), (ii), R+ and R-, 3 seeds, cross-validation capture on fold-2 images.
Finished runs are skipped on a rerun. Test splits are never read.
"""
import json
from datetime import datetime

import numpy as np
import pandas as pd
import torch
import yaml

from gainnet.evaluation.selection import Evaluator
from gainnet.selector.heads import utility
from gainnet.selector.ranker import train_ranker
from gainnet.selector.train import (SelectorData, image_folds, load_splits, predict_heads,
                                    subset, train_selector)
from gainnet.train.runs import gpu_name
from gainnet.utils import ROOT, atomic_write, git_commit, load_config, log_line, log_run

OUT = ROOT / "results" / "selector" / "round2"
STEPS = [("S1", "semantic", {"alpha_map": 0, "alpha_contrast": 0}),
         ("S2", "full", {"alpha_map": 0, "alpha_contrast": 0}),
         ("S3", "full", {"alpha_contrast": 0}),
         ("S4", "full", {"gamma": 1.0}),
         ("S5", "full", {})]
DESIGNS = {"(i)": (["fold1", "fold2"], False), "(ii)": (["fold2"], True)}
RANKERS = {"R+ (with C1)": True, "R- (without C1)": False}
MARGIN = 0.02


def say(message):
    log_line(message, ROOT / "results" / "logs" / "final_round.log")


def write(frame, name):
    with atomic_write(OUT / name) as tmp:
        frame.to_csv(tmp, index=False)


def fit(kind, spec, train_table, val_table, seed, cfg, device):
    """Train one model. Returns (function scoring any table, info, val scores, is_utility)."""
    if kind == "ranker":
        ranker, info, scores = train_ranker(train_table, val_table, spec["residual"], cfg,
                                            seed, device, spec.get("learning_rate", 1e-3),
                                            spec.get("weight_decay", 1e-4))
        return ranker.score, info, scores, False
    data = SelectorData(train_table, val_table, device)
    model, info, scores = train_selector(data, spec["kind"], spec["params"], cfg, seed)

    def score(table):
        heads = predict_heads(model, data.tensors(*table))
        return utility(heads, info["risk"]).cpu().numpy().astype(float)

    return score, info, scores, True


def run_design(run_id, kind, spec, splits, cfg, device):
    """Val capture and CV capture of one design and each seed (reloaded if finished)."""
    out = []
    for seed in cfg["seeds"]:
        path = OUT / "runs" / f"{run_id}_s{seed}.json"
        scores_path = OUT / "scores" / f"{run_id}_s{seed}.npz"
        if path.exists() and scores_path.exists():
            out.append(json.loads(path.read_text(encoding="utf-8")))
            continue
        config = {"model": kind, **spec, "train_splits": splits, "seed": seed,
                  "cv_folds": cfg["cv_folds"]}
        config_path = ROOT / "results" / "run_configs" / "selector" / f"{run_id}_s{seed}.yaml"
        with atomic_write(config_path) as tmp:
            tmp.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        started, commit = datetime.now().isoformat(timespec="seconds"), git_commit()
        pool = load_splits(ROOT / cfg["table_dir"], cfg["dataset"], splits)
        val = load_splits(ROOT / cfg["table_dir"], cfg["dataset"], [cfg["val_split"]])
        _, info, val_scores, is_utility = fit(kind, spec, pool, val, seed, cfg, device)

        folds = image_folds(pool[0], cfg["cv_folds"])
        held, shares = np.zeros(len(folds)), []
        for k in range(cfg["cv_folds"]):
            mask = folds == k
            score, _, scores_val, _ = fit(kind, spec, subset(pool, ~mask), val, seed, cfg, device)
            held[mask] = score(subset(pool, mask))
            shares.append(float((scores_val > 0).mean()))
        fold2 = pool[0]["split"].to_numpy() == "fold2"
        on_fold2, on_val = Evaluator(*subset(pool, fold2)), Evaluator(*val)
        budgets = cfg["selection_budgets"]
        record = {
            "run_id": f"{run_id}_s{seed}", "seed": seed, "is_utility": is_utility,
            "cv_capture_fold2": on_fold2.capture(held[fold2], budgets, is_utility),
            "val_capture": on_val.capture(val_scores, budgets, is_utility),
            "epoch": info["epoch"], "risk": info.get("risk"),
            "min_share_positive": min(shares) if is_utility else None,
            "val_rows": on_val.rows(val_scores, cfg["budgets"], is_utility)}
        with atomic_write(scores_path) as tmp, open(tmp, "wb") as f:
            np.savez_compressed(f, fold2=held[fold2], val=val_scores)
        with atomic_write(path) as tmp:     # written last: marks the run finished
            tmp.write_text(json.dumps(record), encoding="utf-8")
        log_run(run_id=record["run_id"], phase="round2", dataset=cfg["dataset"],
                git_commit=commit, seed=seed, gpu=gpu_name(), start_time=started,
                config_path=config_path.relative_to(ROOT).as_posix(),
                end_time=datetime.now().isoformat(timespec="seconds"), status="complete")
        out.append(record)
    return out


def main():
    cfg = load_config(ROOT / "configs" / "selector.yaml")
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rows = []

    def add(variant, step, records):
        rows.extend({"variant": variant, "step": step, "seed": r["seed"],
                     "cv_capture_fold2": r["cv_capture_fold2"], "val_capture": r["val_capture"],
                     "min_share_positive": r["min_share_positive"]} for r in records)
        say(f"{variant} {step}: CV {np.mean([r['cv_capture_fold2'] for r in records]):.3f}, "
            f"val {np.mean([r['val_capture'] for r in records]):.3f}")
        write(pd.DataFrame(rows), "by_seed.csv")

    for number, (variant, (splits, features)) in enumerate(DESIGNS.items()):
        for step, kind, off in STEPS:
            params = {**cfg["default"], **off, "use_features": features}
            add(variant, step, run_design(f"r2_d{number}_{step}", "selector",
                                          {"kind": kind, "params": params}, splits, cfg, device))
    for number, (variant, residual) in enumerate(RANKERS.items()):
        add(variant, "-", run_design(f"r2_rank{number}", "ranker", {"residual": residual},
                                     ["fold1", "fold2"], cfg, device))

    pool = load_splits(ROOT / cfg["table_dir"], cfg["dataset"], ["fold2"])
    val = load_splits(ROOT / cfg["table_dir"], cfg["dataset"], [cfg["val_split"]])
    reference = {name: Evaluator(*t).capture(t[0]["entropy_mean"].to_numpy(float),
                                             cfg["selection_budgets"], False)
                 for name, t in (("cv_capture_fold2", pool), ("val_capture", val))}

    frame = pd.DataFrame(rows)
    # a variant is the mean over its steps, then mean and sd over seeds
    per_seed = frame.groupby(["variant", "seed"], sort=False)[
        ["cv_capture_fold2", "val_capture"]].mean()
    grouped = per_seed.groupby("variant", sort=False)
    table = grouped.mean()
    table["cv_sd"] = grouped.std()["cv_capture_fold2"]
    table["passes"] = table["cv_capture_fold2"] >= reference["cv_capture_fold2"] + MARGIN
    write(table.reset_index(), "variants.csv")
    write(frame.groupby(["variant", "step"], sort=False)[
        ["cv_capture_fold2", "val_capture"]].mean().reset_index(), "steps.csv")
    passing = table[table["passes"]]
    decision = {"reference_raw_entropy": reference, "margin": MARGIN,
                "passing": list(passing.index),
                "best_passing": passing["cv_capture_fold2"].idxmax() if len(passing) else None,
                "best_design": list(frame.groupby(["variant", "step"])[
                    "cv_capture_fold2"].mean().idxmax())}
    with atomic_write(OUT / "decision.json") as tmp:
        tmp.write_text(json.dumps(decision, indent=1), encoding="utf-8")
    say("\n" + table.round(3).to_string())
    say(f"decision: {decision}")


if __name__ == "__main__":
    main()
