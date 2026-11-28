"""Baselines, selector build-up and hyperparameter search on the val split.

    python scripts/train_selectors.py baselines buildup
    python scripts/train_selectors.py search
Finished runs are skipped on a rerun. Test splits are never read.
"""
import argparse
import itertools
import json
from datetime import datetime

import numpy as np
import pandas as pd
import torch
import yaml

from gainnet.selector.train import (Selector, SelectorData, load_splits, predict_heads,
                                    train_predictor, train_selector)
from gainnet.tables.gain import EPSILON
from gainnet.train.runs import device_name
from gainnet.utils import ROOT, atomic_write, git_commit, load_config, log_line, log_run

OUT = ROOT / "results" / "selector"
SIGNALS = {"entropy (raw)": "entropy_mean", "entropy (calibrated)": "entropy_mean_calibrated",
           "entropy q90": "entropy_q90", "margin": "margin_mean", "cross-scale": "cross_scale",
           "RUE-style": "rue_style", "residual energy": "residual_energy_mean"}
BUILDUP = [  # step name, selector kind, parameters switched off
    ("S0 scalar statistics", "scalar", {"alpha_map": 0, "alpha_contrast": 0}),
    ("S1 semantic stream", "semantic", {"alpha_map": 0, "alpha_contrast": 0}),
    ("S2 + detail stream", "full", {"alpha_map": 0, "alpha_contrast": 0}),
    ("S3 + gain-map head", "full", {"alpha_contrast": 0}),
    ("S4 + contrastive", "full", {"gamma": 1.0}),
    ("S5 + hard negatives", "full", {}),
]


def say(message):
    log_line(message, ROOT / "results" / "logs" / "selectors.log")


def write_csv(frame, path):
    with atomic_write(path) as tmp:
        frame.to_csv(tmp, index=False)


def run(run_id, phase, config, seed, train_fn, data, cfg, utility_scores, keep_model):
    """Train once (or reload a finished run) and return its record."""
    path = OUT / "runs" / f"{run_id}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    config_path = ROOT / "results" / "run_configs" / "selector" / f"{run_id}.yaml"
    with atomic_write(config_path) as tmp:
        tmp.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    started, commit = datetime.now().isoformat(timespec="seconds"), git_commit()
    model, info, scores = train_fn()
    record = {"run_id": run_id, "seed": seed, **info,
              "rows": data.evaluator.rows(scores, cfg["budgets"], utility_scores)}
    if keep_model:
        target = ROOT / "checkpoints" / "selector" / f"{run_id}.pt"
        with atomic_write(target) as tmp:
            torch.save(model.state_dict(), tmp)
        extra = {}
        if isinstance(model, Selector):      # head outputs, for calibration and damage plots
            extra = {k: v.cpu().numpy() for k, v in predict_heads(model, data.val).items()}
        with atomic_write(OUT / "scores" / f"{run_id}.npz") as tmp, open(tmp, "wb") as f:
            np.savez_compressed(f, val_utility=scores, **extra)
    with atomic_write(path) as tmp:         # written last: marks the run finished
        tmp.write_text(json.dumps(record), encoding="utf-8")
    log_run(run_id=run_id, phase=phase, dataset=cfg["dataset"], git_commit=commit, seed=seed,
            config_path=str(config_path.relative_to(ROOT).as_posix()), gpu=device_name(),
            start_time=started, end_time=datetime.now().isoformat(timespec="seconds"),
            status="complete")
    return record


def signal_rows(data, cfg) -> list:
    """Hand-crafted signals, random selection and the two oracles."""
    scalars, evaluator = data.val_table[0], data.evaluator
    rows = []
    for name, column in SIGNALS.items():
        for row in evaluator.rows(scalars[column].to_numpy(float), cfg["budgets"], False):
            rows.append({"method": name, "seed": 0, **row})
    rng = np.random.default_rng(0)
    draws = [pd.DataFrame(evaluator.rows(rng.random(len(scalars)), cfg["budgets"], False))
             for _ in range(cfg["random_draws"])]
    for row in pd.concat(draws).groupby("rho").mean().reset_index().to_dict("records"):
        rows.append({"method": f"random (mean of {cfg['random_draws']})", "seed": 0, **row})
    for name, column in [("error oracle", "coarse_error"), ("gain oracle", "gain")]:
        for row in evaluator.rows(scalars[column].to_numpy(float), cfg["budgets"],
                                  column == "gain"):
            rows.append({"method": name, "seed": 0, **row})
    return rows


def summarise(rows) -> pd.DataFrame:
    """Mean and sd over seeds."""
    frame = pd.DataFrame(rows)
    numbers = ["rho_realised", "building_iou", "gain_capture", "spearman", "damage_rate",
               "net_damaged_pct", "boundary_iou", "small_building_recall"]
    grouped = frame.groupby(["method", "rho"], sort=False)[numbers]
    out = grouped.mean()
    out["building_iou_sd"] = grouped.std()["building_iou"]
    return out.reset_index()


def baselines(data, cfg):
    rows = signal_rows(data, cfg)
    for target, name in [("coarse_error", "predicted error MLP"),
                         ("gain", "predicted gain MLP")]:
        for seed in cfg["seeds"]:
            trials = []
            for lr in cfg["search"]["learning_rate"]:
                config = {"model": "mlp", "target": target, "learning_rate": lr, "seed": seed}
                trials.append(run(
                    f"mlp_{target}_lr{lr}_s{seed}", "baselines", config, seed,
                    lambda: train_predictor(data, target, {"learning_rate": lr}, cfg, seed),
                    data, cfg, target == "gain", True))
            trials.sort(key=lambda r: -r["capture"])
            rows += [{"method": name, "seed": seed, **row} for row in trials[0]["rows"]]
            say(f"{name} seed {seed}: val capture {trials[0]['capture']:.3f}")
    write_csv(pd.DataFrame(rows), OUT / "baselines_val_by_seed.csv")
    table = summarise(rows)
    write_csv(table, OUT / "baselines_val.csv")
    say("\n" + table.pivot(index="method", columns="rho", values="building_iou")
        .round(2).to_string())


def buildup(data, cfg):
    rows = []
    for number, (name, kind, off) in enumerate(BUILDUP):
        params = {**cfg["default"], **off}
        for seed in cfg["seeds"]:
            config = {"model": "selector", "kind": kind, **params, "seed": seed}
            record = run(f"buildup_S{number}_s{seed}", "buildup", config, seed,
                         lambda: train_selector(data, kind, params, cfg, seed),
                         data, cfg, True, True)
            rows += [{"method": name, "seed": seed, **row} for row in record["rows"]]
            say(f"{name} seed {seed}: val capture {record['capture']:.3f} "
                f"(lambda {record['risk']}, epoch {record['epoch']})")
    calibration(data, cfg)
    write_csv(pd.DataFrame(rows), OUT / "buildup_val_by_seed.csv")
    table = summarise(rows)
    write_csv(table, OUT / "buildup_val.csv")
    say("\n" + table.pivot(index="method", columns="rho", values="building_iou")
        .round(2).to_string())


def calibration(data, cfg, run_prefix="buildup_S0", bins: int = 10):
    """Reliability of p_help and p_dmg on val (Section 11, step 1)."""
    gain = data.evaluator.gain
    rows = []
    for seed in cfg["seeds"]:
        with np.load(OUT / "scores" / f"{run_prefix}_s{seed}.npz") as heads:
            for head, truth in [("help", gain > EPSILON), ("damage", gain < -EPSILON)]:
                p = 1 / (1 + np.exp(-heads[f"{head}_logit"]))
                which = np.minimum((p * bins).astype(int), bins - 1)
                for b in np.unique(which):
                    m = which == b
                    rows.append({"head": head, "seed": seed, "bin": int(b), "tiles": int(m.sum()),
                                 "mean_predicted": float(p[m].mean()),
                                 "observed_rate": float(truth[m].mean())})
    write_csv(pd.DataFrame(rows), OUT / f"calibration_{run_prefix}.csv")


def search_points(grid) -> list:
    """Distinct settings: temperature and gamma do not matter without contrastive loss."""
    points = []
    for lr, am, ac in itertools.product(grid["learning_rate"], grid["alpha_map"],
                                        grid["alpha_contrast"]):
        pairs = (itertools.product(grid["temperature"], grid["gamma"]) if ac
                 else [(grid["temperature"][0], grid["gamma"][0])])
        points += [{"learning_rate": lr, "alpha_map": am, "alpha_contrast": ac,
                    "temperature": t, "gamma": g} for t, g in pairs]
    return points


def search(data, cfg):
    points = search_points(cfg["search"])
    results = []
    for number, params in enumerate(points):
        captures, risks = [], []
        for seed in cfg["seeds"]:
            config = {"model": "selector", "kind": "full", **params, "seed": seed}
            record = run(f"search_{number:03d}_s{seed}", "search", config, seed,
                         lambda: train_selector(data, "full", params, cfg, seed),
                         data, cfg, True, False)
            captures.append(record["capture"])
            risks.append(record["risk"])
        results.append({"point": number, **params, "capture_mean": np.mean(captures),
                        "capture_sd": np.std(captures), "risks": "/".join(map(str, risks))})
        say(f"search {number + 1}/{len(points)}: capture {np.mean(captures):.3f}")
        write_csv(pd.DataFrame(results), OUT / "search_val.csv")
    best = max(results, key=lambda r: r["capture_mean"])
    say(f"best setting: {best}")


def main():
    stages = {"baselines": baselines, "buildup": buildup, "search": search}
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stages", nargs="+", choices=stages)
    args = parser.parse_args()
    cfg = load_config(ROOT / "configs" / "selector.yaml")
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    directory = ROOT / cfg["table_dir"]
    data = SelectorData(load_splits(directory, cfg["dataset"], cfg["train_splits"]),
                        load_splits(directory, cfg["dataset"], [cfg["val_split"]]),
                        "cuda" if torch.cuda.is_available() else "cpu")
    say(f"gain bin edges {data.bin_edges.round(5).tolist()}, counts "
        f"{torch.bincount(data.bins.cpu()).tolist()}")
    for name in args.stages:
        say(f"=== stage {name}")
        stages[name](data, cfg)


if __name__ == "__main__":
    main()
