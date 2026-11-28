"""Baselines, selector build-up and hyperparameter search on the val split.

    python scripts/train_selectors.py baselines
    python scripts/train_selectors.py variants search chosen
"search" runs only if "variants" adopted the model-agnostic design. Finished runs are skipped on a rerun. Test splits are never read.
"""
import argparse
import itertools
import json
from datetime import datetime

import numpy as np
import pandas as pd
import torch
import yaml

from gainnet.evaluation.selection import Evaluator
from gainnet.selector.heads import utility
from gainnet.selector.train import (Selector, SelectorData, image_folds, load_splits,
                                    predict_heads, subset, train_predictor, train_selector)
from gainnet.tables.gain import EPSILON
from gainnet.train.runs import device_name
from gainnet.utils import ROOT, atomic_write, git_commit, load_config, log_line, log_run

OUT = ROOT / "results" / "selector"
SIGNALS = {"entropy (raw)": "entropy_mean", "entropy (calibrated)": "entropy_mean_calibrated",
           "entropy q90": "entropy_q90", "margin": "margin_mean", "cross-scale": "cross_scale",
           "RUE-style": "rue_style", "residual energy": "residual_energy_mean"}
BUILDUP = [  # step name, selector kind, parameters switched off
    ("S1 semantic stream", "semantic", {"alpha_map": 0, "alpha_contrast": 0}),
    ("S2 + detail stream (C1)", "full", {"alpha_map": 0, "alpha_contrast": 0}),
    ("S3 + gain-map head", "full", {"alpha_contrast": 0}),
    ("S4 + contrastive", "full", {"gamma": 1.0}),
    ("S5 + hard negatives", "full", {}),
]
VARIANTS = [  # key, label, training splits, raw decoder features
    ("agnostic", "(i) model-agnostic, folds 1+2", ["fold1", "fold2"], False),
    ("features_f2", "(ii) raw features, fold 2 only", ["fold2"], True),
    ("agnostic_f2", "control: model-agnostic, fold 2 only", ["fold2"], False),
]


def say(message):
    log_line(message, ROOT / "results" / "logs" / "selectors.log")


def write_csv(frame, path):
    with atomic_write(path) as tmp:
        frame.to_csv(tmp, index=False)


def run(run_id, phase, config, seed, train_fn, data, cfg, utility_scores, keep_model,
        extra_fn=None):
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
    if extra_fn is not None:
        record.update(extra_fn(model, info))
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


def tables(cfg, splits):
    return load_splits(ROOT / cfg["table_dir"], cfg["dataset"], splits)


def cross_validate(run_id, config, kind, params, seed, pool, val_table, cfg, device):
    """Held-out utility of every training tile, from k models that did not see its image.

    Val picks the epoch and lambda, so the held-out images play no part in either.
    """
    folds = image_folds(pool[0], cfg["cv_folds"])
    scores = np.zeros(len(folds))
    for k in range(cfg["cv_folds"]):
        held = folds == k
        data = SelectorData(subset(pool, ~held), val_table, device)
        part = subset(pool, held)

        def held_out(model, info, data=data, part=part):
            heads = predict_heads(model, data.tensors(*part))
            return {"held_out": utility(heads, info["risk"]).cpu().numpy().astype(float).tolist()}

        record = run(f"{run_id}_k{k}", "cv", {**config, "cv_fold": k}, seed,
                     lambda: train_selector(data, kind, params, cfg, seed), data, cfg, True,
                     False, held_out)
        scores[held] = record["held_out"]
    return scores


def evaluate_design(name, label, kind, params, splits, cfg, device, keep=True):
    """Val capture and CV capture of one design, per seed."""
    pool, val_table = tables(cfg, splits), tables(cfg, [cfg["val_split"]])
    data = SelectorData(pool, val_table, device)
    on_pool = Evaluator(*pool)
    fold2 = pool[0]["split"].to_numpy() == "fold2"
    on_fold2 = Evaluator(*subset(pool, fold2))
    out, rows = [], []
    for seed in cfg["seeds"]:
        config = {"model": "selector", "kind": kind, **params, "train_splits": splits,
                  "magnitude_loss": "huber terms / var(g_t)", "seed": seed}
        record = run(f"{name}_s{seed}", "buildup", config, seed,
                     lambda: train_selector(data, kind, params, cfg, seed), data, cfg, True, keep)
        held = cross_validate(f"{name}_cv_s{seed}", config, kind, params, seed, pool, val_table,
                              cfg, device)
        out.append({"design": label, "seed": seed, "val_capture": record["capture"],
                    "cv_capture_all": on_pool.capture(held, cfg["selection_budgets"], True),
                    "cv_capture_fold2": on_fold2.capture(held[fold2], cfg["selection_budgets"],
                                                         True),
                    "risk": record["risk"], "epoch": record["epoch"],
                    "share_positive": record["share_positive"]})
        rows += [{"method": label, "seed": seed, **row} for row in record["rows"]]
    return out, rows


def variants(data, cfg):
    """S0, then S1-S5 with model-agnostic inputs, and with raw features on fold 2 only."""
    results, rows = [], []

    def add(name, step, variant, kind, params, splits):
        label = f"{step} | {variant}"
        out, val_rows = evaluate_design(name, label, kind, params, splits, cfg, data.device)
        results.extend({**r, "step": step, "variant": variant} for r in out)
        rows.extend(val_rows)
        say(f"{label}: val {np.mean([r['val_capture'] for r in out]):.3f}, "
            f"CV fold2 {np.mean([r['cv_capture_fold2'] for r in out]):.3f}, "
            f"CV all {np.mean([r['cv_capture_all'] for r in out]):.3f}")
        write_csv(pd.DataFrame(results), OUT / "v2_variants_by_seed.csv")

    add("v2_S0", "S0 scalar statistics", "reference, folds 1+2", "scalar",
        {**cfg["default"], "alpha_map": 0, "alpha_contrast": 0}, ["fold1", "fold2"])
    calibration(data, cfg, "v2_S0")
    for key, label, splits, use_features in VARIANTS:
        for number, (step, kind, off) in enumerate(BUILDUP, start=1):
            params = {**cfg["default"], **off, "use_features": use_features}
            add(f"v2_{key}_S{number}", step, label, kind, params, splits)
    write_csv(summarise(rows), OUT / "v2_buildup_val.csv")

    frame = pd.DataFrame(results)
    measures = ["val_capture", "cv_capture_fold2", "cv_capture_all"]
    table = frame.groupby(["variant", "step"], sort=False)[measures].mean()
    # C1 contribution: S2 minus S1, same seeds
    c1 = {}
    for _, label, _, _ in VARIANTS:
        part = table.loc[label]
        c1[label] = part.loc["S2 + detail stream (C1)"] - part.loc["S1 semantic stream"]
        say(f"C1 detail stream (S2 - S1) | {label}: " + ", ".join(
            f"{m} {c1[label][m]:+.3f}" for m in measures))
    write_csv(table.reset_index(), OUT / "v2_variants.csv")
    write_csv(pd.DataFrame(c1).T.rename_axis("variant").reset_index(),
              OUT / "v2_c1_contribution.csv")

    # pre-stated rule (docs/deviations.md): mean over S1-S5 on both measures
    means = frame[frame["step"] != "S0 scalar statistics"].groupby("variant")[measures].mean()
    first, second = means.loc[VARIANTS[0][1]], means.loc[VARIANTS[1][1]]
    wins = [bool(first[m] >= second[m]) for m in ("val_capture", "cv_capture_fold2")]
    decision = {"agnostic": first.to_dict(), "features_fold2": second.to_dict(),
                "adopt_agnostic": all(wins), "measures_disagree": any(wins) and not all(wins)}
    with atomic_write(OUT / "v2_decision.json") as tmp:
        tmp.write_text(json.dumps(decision, indent=1), encoding="utf-8")
    say(f"decision: {decision}")


def calibration(data, cfg, run_prefix, bins: int = 10):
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


def adopted() -> bool:
    path = OUT / "v2_decision.json"
    return path.exists() and json.loads(path.read_text(encoding="utf-8"))["adopt_agnostic"]


def search(data, cfg):
    if not adopted():
        say("search not run: the model-agnostic design was not adopted; team decision needed")
        return
    points = search_points(cfg["search"])
    results = []
    for number, point in enumerate(points):
        params = {**point, "use_features": False}
        captures, risks, shares = [], [], []
        for seed in cfg["seeds"]:
            config = {"model": "selector", "kind": "full", **params,
                      "magnitude_loss": "huber terms / var(g_t)", "seed": seed}
            record = run(f"v2_search_{number:03d}_s{seed}", "search", config, seed,
                         lambda: train_selector(data, "full", params, cfg, seed),
                         data, cfg, True, False)
            captures.append(record["capture"])
            risks.append(record["risk"])
            shares.append(record["share_positive"])
        results.append({"point": number, **point, "capture_mean": np.mean(captures),
                        "capture_sd": np.std(captures), "min_share_positive": min(shares), "risks": "/".join(map(str, risks))})
        say(f"search {number + 1}/{len(points)}: capture {np.mean(captures):.3f}")
        write_csv(pd.DataFrame(results), OUT / "v2_search_val.csv")
    best = max(results, key=lambda r: r["capture_mean"])
    with atomic_write(OUT / "v2_best.json") as tmp:
        tmp.write_text(json.dumps({k: best[k] for k in points[0]}, indent=1), encoding="utf-8")
    say(f"best setting: {best}")


def chosen(data, cfg):
    """The searched setting with and without the C1 detail stream."""
    if not adopted() or not (OUT / "v2_best.json").exists():
        say("chosen not run: no searched setting")
        return
    best = json.loads((OUT / "v2_best.json").read_text(encoding="utf-8"))
    params = {**best, "use_features": False}
    results, rows = [], []
    for name, label, kind in [("v2_chosen", "GainNet (chosen setting)", "full"),
                              ("v2_chosen_noC1", "chosen setting without C1", "semantic")]:
        out, val_rows = evaluate_design(name, label, kind, params, ["fold1", "fold2"], cfg,
                                        data.device)
        results += out
        rows += val_rows
    frame = pd.DataFrame(results)
    write_csv(frame, OUT / "v2_chosen_by_seed.csv")
    write_csv(summarise(rows), OUT / "v2_chosen_val.csv")
    means = frame.groupby("design", sort=False)[
        ["val_capture", "cv_capture_fold2", "cv_capture_all"]].mean()
    difference = means.iloc[0] - means.iloc[1]
    say("\n" + means.round(3).to_string())
    say("C1 detail stream at the chosen setting: "
        + ", ".join(f"{k} {v:+.3f}" for k, v in difference.items()))


def main():
    stages = {"baselines": baselines, "variants": variants, "search": search, "chosen": chosen}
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
