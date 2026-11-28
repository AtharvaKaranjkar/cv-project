"""Everything on val / CV that comes before the configuration freeze.

    python scripts/prefreeze.py inria signal matched locobudget rule e6 target e12 loco
    python scripts/prefreeze.py deepglobe signal baselines matched e6 target e12
Test splits are never read. Definitions: docs/deviations.md.
"""
import argparse
import json
import math
from datetime import datetime

import numpy as np
import pandas as pd
import torch

from gainnet.budget import controller as c4
from gainnet.budget.image_head import Ridge, image_inputs
from gainnet.budget.matched import bootstrap_curves, interpolate
from gainnet.budget.signals import ScoreAdapter, image_estimates
from gainnet.evaluation.gates import append_gate
from gainnet.evaluation.selection import Evaluator
from gainnet.evaluation.statistics import holm, paired_bootstrap
from gainnet.selector.train import (SelectorData, image_folds, load_splits, subset,
                                    train_predictor)
from gainnet.sim.simulator import gain_capture, select_top_k
from gainnet.utils import ROOT, atomic_write, git_commit, load_config, log_run

# signal -> (table column, cost components in results/costs.csv)
SIGNALS = {
    "entropy (raw)": ("entropy_mean", []),
    "entropy (calibrated)": ("entropy_mean_calibrated", []),
    "entropy q90": ("entropy_q90", []),
    "margin": ("margin_mean", []),
    "cross-scale": ("cross_scale", ["second coarse pass at 2x (cross-scale)"]),
    "RUE-style": ("rue_style", ["RUE-style high-frequency term (analytic)"]),
    "residual energy": ("residual_energy_mean", ["residual cue (analytic)"]),
}
ORDERS = 5
FRACTIONS = (0.5, 0.75, 0.9)
GRID = np.round(np.arange(0.01, 1.0001, 0.01), 2)
MULTIPLIERS = (0.5, 1.0, 2.0)
OUT = ROOT / "results" / "tables"


class Context:
    def __init__(self, dataset):
        self.dataset = dataset
        self.cfg = {**load_config(ROOT / "configs" / "selector.yaml"), "dataset": dataset,
                    "table_dir": f"gain_tables/{dataset}"}
        self.budget = load_config(ROOT / "configs" / "budget.yaml")
        self.building = 1 if dataset == "inria" else None
        self.metric = "building_iou" if dataset == "inria" else "miou"
        self.directory = ROOT / self.cfg["table_dir"]
        self.val = self.table(["val"])
        self.fold2 = self.table(["fold2"])
        costs = pd.read_csv(ROOT / "results" / "costs.csv")
        self.costs = costs[costs.dataset == dataset].set_index("component")["gflops"]
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

    def table(self, splits):
        return load_splits(self.directory, self.dataset, splits)

    def evaluator(self, table):
        return Evaluator(*table, building_class=self.building)

    def pooled(self, split):
        ids = dict.fromkeys(self.table([split])[0]["image_id"])
        folder = self.directory / "shards" / f"{self.dataset}_{split}"
        return np.stack([np.load(folder / f"image_{i}.npy") for i in ids])

    def extra_cost(self, signal):
        return float(sum(self.costs[p] for p in SIGNALS[signal][1]))

    def chosen(self):
        path = ROOT / "results" / "chosen_signal" / f"{self.dataset}.json"
        return json.loads(path.read_text(encoding="utf-8"))

    def signal_sd(self):
        """sd of the chosen signal on the training pool."""
        return float(self.table(["fold1", "fold2"])[0][self.chosen()["column"]].std())

    def multiplier(self):
        path = ROOT / "results" / "chosen_signal" / f"{self.dataset}_a7.json"
        return json.loads(path.read_text(encoding="utf-8"))["multiplier"] if path.exists() else 1.0

    def save(self, frame, name):
        with atomic_write(OUT / f"{self.dataset}_{name}.csv") as tmp:
            frame.to_csv(tmp, index=False)


# ------------------------------------------------------------------ ranking signal

def signal(ctx):
    """Best simple signal by capture on fold-2 images at matched cost."""
    refine = ctx.costs["refiner, one tile"]
    rows = []
    for split, table in (("fold2", ctx.fold2), ("val", ctx.val)):
        ev = ctx.evaluator(table)
        for name, (column, _) in SIGNALS.items():
            extra = ctx.extra_cost(name)
            for rho in ctx.cfg["selection_budgets"]:
                k = max(math.floor(rho * ev.tiles - extra / refine + 1e-9), 0)
                chosen = select_top_k(ev.ids, ev.scalars[column].to_numpy(float), k)
                value = ev.score(chosen)["building_iou"]
                rows.append({"split": split, "signal": name, "rho": rho, "extra_gflops": extra,
                             "tiles_per_image": k, ctx.metric: value,
                             "gain_capture": gain_capture(value, ev.coarse, ev.oracle(rho))})
    frame = pd.DataFrame(rows)
    ctx.save(frame, "matched_cost_signals")
    mean = frame.groupby(["signal", "split"], sort=False)["gain_capture"].mean().unstack()
    best = mean["fold2"].idxmax()
    print(mean.round(3).to_string())
    print("chosen signal:", best)
    path = ROOT / "results" / "chosen_signal" / f"{ctx.dataset}.json"
    with atomic_write(path) as tmp:
        tmp.write_text(json.dumps({"signal": best, "column": SIGNALS[best][0]}), "utf-8")


# ------------------------------------------------------------------ baselines

def baselines(ctx):
    """Every Section 10 baseline on val at fixed budgets (A1)."""
    ev = ctx.evaluator(ctx.val)
    scalars = ctx.val[0]
    rows = []

    def add(name, seed, scores, utility=False):
        for row in ev.rows(scores, ctx.cfg["budgets"], utility):
            row[ctx.metric] = row.pop("building_iou")
            rows.append({"method": name, "seed": seed, **row})

    for name, (column, _) in SIGNALS.items():
        add(name, 0, scalars[column].to_numpy(float))
    rng = np.random.default_rng(0)
    draws = []
    for _ in range(ctx.cfg["random_draws"]):
        draws += ev.rows(rng.random(len(scalars)), ctx.cfg["budgets"], False)
    for row in pd.DataFrame(draws).groupby("rho").mean().reset_index().to_dict("records"):
        row[ctx.metric] = row.pop("building_iou")
        rows.append({"method": "random (mean of 100)", "seed": 0, **row})
    add("error oracle", 0, scalars["coarse_error"].to_numpy(float))
    add("gain oracle", 0, scalars["gain"].to_numpy(float), True)

    data = SelectorData(ctx.table(["fold1", "fold2"]), ctx.val, ctx.device, ctx.building)
    for target, name in [("coarse_error", "predicted error MLP"),
                         ("gain", "predicted gain MLP")]:
        for seed in ctx.cfg["seeds"]:
            trials = []
            for lr in ctx.cfg["search"]["learning_rate"]:
                model, info, scores = train_predictor(data, target, {"learning_rate": lr},
                                                      ctx.cfg, seed)
                trials.append((info["capture"], lr, model, scores))
            capture, lr, model, scores = max(trials, key=lambda t: t[0])
            path = ROOT / "checkpoints" / "selector" / f"{ctx.dataset}_mlp_{target}_s{seed}.pt"
            with atomic_write(path) as tmp:
                torch.save({"state": model.state_dict(), "stats": data.stats,
                            "learning_rate": lr}, tmp)
            add(name, seed, scores, target == "gain")
            print(f"{name} seed {seed}: val capture {capture:.3f} (lr {lr})")
    frame = pd.DataFrame(rows)
    ctx.save(frame, "baselines_val_by_seed")
    table = frame.groupby(["method", "rho"], sort=False)[
        [ctx.metric, "gain_capture", "spearman", "damage_rate"]].mean().reset_index()
    ctx.save(table, "baselines_val")
    print(table.pivot(index="method", columns="rho", values=ctx.metric).round(2).to_string())


# ------------------------------------------------------------------ allocation

class Allocator:
    """A1-A7 and A2-entropy on `score` tiles.

    The isotonic estimate and A4's head are fitted on `init`. Thresholds, tau0 and the
    running-mean start come from `calibration` = (table, pooled features), which is
    `init` unless given (the test run passes val).
    """

    def __init__(self, ctx, score, init, pooled_score, pooled_init, sd=None, multiplier=None,
                 calibration=None):
        column = ctx.chosen()["column"]
        self.cfg = ctx.budget["controller"]
        self.ids, self.gain = score[0]["image_id"].to_numpy(), score[0]["gain"].to_numpy()
        init_ids, init_gain = init[0]["image_id"].to_numpy(), init[0]["gain"].to_numpy()
        values = score[0][column].to_numpy(float)
        init_values = init[0][column].to_numpy(float)
        cal_table, cal_pooled = (init, pooled_init) if calibration is None else calibration
        cal_ids = cal_table[0]["image_id"].to_numpy()
        cal_values = cal_table[0][column].to_numpy(float)
        self.values, self.cal_values = values, cal_values
        sd = ctx.signal_sd() if sd is None else sd
        self.step = sd * (ctx.multiplier() if multiplier is None else multiplier)
        adapter = ScoreAdapter(init_values, init_gain, False)
        self.key, estimate = adapter(values)
        self.cal_key, cal_estimate = adapter(cal_values)
        self.estimates = image_estimates(self.ids, estimate)
        self.start = float(np.mean(list(image_estimates(cal_ids, cal_estimate).values())))
        self.entropy = score[0]["entropy_mean"].to_numpy(float)
        self.cal_entropy = cal_table[0]["entropy_mean"].to_numpy(float)
        # A4 image head
        edges = np.linspace(init_values.min(), init_values.max(), 11)
        x = image_inputs(pooled_init, init_ids, init_values, edges)
        target = np.array([np.maximum(init_gain[init_ids == i], 0).mean()
                           for i in dict.fromkeys(init_ids.tolist())])
        head = Ridge(x, target)
        predicted = np.maximum(head(image_inputs(pooled_score, self.ids, values, edges)), 0)
        self.head_estimates = dict(zip(dict.fromkeys(self.ids.tolist()), predicted.tolist()))
        # on the fitting images themselves the start uses leave-one-out predictions
        start = (head.leave_one_out if calibration is None
                 else head(image_inputs(cal_pooled, cal_ids, cal_values, edges)))
        self.head_start = float(np.maximum(start, 0).mean())

    def _orders(self):
        """Tile indices with the images in a random order, one per order seed."""
        for order_seed in range(ORDERS):
            images = list(dict.fromkeys(self.ids.tolist()))
            np.random.default_rng(order_seed).shuffle(images)
            yield np.concatenate([np.flatnonzero(self.ids == i) for i in images])

    def _stream(self, rho, estimates, start):
        out = []
        for order in self._orders():
            controller = c4.BudgetController(rho, start, self.cfg["eta"],
                                             self.cfg["k_max_fraction"])
            selected = np.zeros(len(self.ids), dtype=bool)
            selected[order] = c4.stream(self.ids[order], self.key[order], controller, estimates)
            out.append(selected)
        return out

    def _adaptive(self, rho):
        tau0 = c4.threshold_from_validation(self.cal_values, rho)
        out = []
        for order in self._orders():
            selected = np.zeros(len(self.ids), dtype=bool)
            selected[order] = c4.adaptive_threshold(self.ids[order], self.values[order], tau0,
                                                    self.step, rho, self.cfg["k_max_fraction"])
            out.append(selected)
        return out

    def __call__(self, method, rho) -> list:
        if method == "A1 fixed":
            return [c4.fixed(self.ids, self.key, rho)]
        if method == "A2 threshold":
            return [c4.threshold(self.key, c4.threshold_from_validation(self.cal_key, rho))]
        if method == "A2 threshold on raw entropy":
            tau = c4.threshold_from_validation(self.cal_entropy, rho)
            return [c4.threshold(self.entropy, tau)]
        if method == "A3 controller":
            return self._stream(rho, self.estimates, self.start)
        if method == "A4 controller, image head":
            return self._stream(rho, self.head_estimates, self.head_start)
        if method == "A5 global top-K":
            return [c4.global_top_k(self.key, rho)]
        if method == "A7 self-adjusting threshold":
            return self._adaptive(rho)
        if method == "A6 oracle allocation":
            return [c4.oracle_allocation(self.ids, self.key, self.gain, rho)]
        raise KeyError(method)


METHODS = ["A1 fixed", "A2 threshold", "A2 threshold on raw entropy", "A3 controller",
           "A4 controller, image head", "A5 global top-K", "A6 oracle allocation",
           "A7 self-adjusting threshold"]


def _val_allocator(ctx):
    return Allocator(ctx, ctx.val, ctx.fold2, ctx.pooled("val"), ctx.pooled("fold2"))


def _row(ctx, ev, selected, rho):
    out = ev.score(selected)
    return {ctx.metric: out["building_iou"], "rho_realised": out["rho_realised"],
            "abs_budget_error": abs(out["rho_realised"] - rho),
            "p95_tiles": out["tiles_per_image_p95"], "damage_rate": out["damage_rate"]}


def _per_image(table, selected):
    scalars, arrays = table
    ids = scalars["image_id"].to_numpy()
    mixed = np.where(selected[:, None, None], arrays["confusion_refined"],
                     arrays["confusion_coarse"])
    return np.stack([mixed[ids == i].sum(0) for i in dict.fromkeys(ids.tolist())])


def e6(ctx):
    pooled = ctx.pooled("fold2")
    folds = image_folds(ctx.fold2[0], ctx.cfg["cv_folds"])
    image_fold = ctx.fold2[0].assign(f=folds).groupby("image_id", sort=False)["f"].first()
    settings = [("val", ctx.val, _val_allocator(ctx))]
    for k in range(ctx.cfg["cv_folds"]):
        held = folds == k
        held_images = image_fold.to_numpy() == k
        part = subset(ctx.fold2, held)
        settings.append(("cv", part, Allocator(ctx, part, subset(ctx.fold2, ~held),
                                               pooled[held_images], pooled[~held_images])))
    rows, cv_choices, bootstrap = [], {}, []
    for where, table, allocator in settings:
        ev = ctx.evaluator(table)
        for rho in ctx.budget["targets"]:
            for method in METHODS:
                selections = allocator(method, rho)
                if where == "cv":       # put the folds back together before scoring
                    cv_choices.setdefault((rho, method), []).append(selections)
                    continue
                for order, selected in enumerate(selections):
                    rows.append({"data": where, "rho": rho, "method": method, "order": order,
                                 **_row(ctx, ev, selected, rho)})
            if where == "val":
                base = _per_image(table, allocator("A1 fixed", rho)[0])
                for method in METHODS[1:]:
                    result = paired_bootstrap(_per_image(table, allocator(method, rho)[0]),
                                              base, ctx.building)
                    bootstrap.append({"rho": rho, "method": method, **result})
    ev = ctx.evaluator(ctx.fold2)
    for (rho, method), parts in cv_choices.items():
        for order in range(len(parts[0])):
            selected = np.zeros(len(folds), dtype=bool)
            for k, selections in enumerate(parts):
                selected[folds == k] = selections[order]
            rows.append({"data": "cv", "rho": rho, "method": method, "order": order,
                         **_row(ctx, ev, selected, rho)})
    frame = pd.DataFrame(rows)
    table = frame.groupby(["data", "rho", "method"], sort=False).mean(numeric_only=True)
    table = table.drop(columns="order").reset_index()
    ctx.save(table, "e6")
    boot = pd.DataFrame(bootstrap)
    boot["p_holm"] = holm(boot["p_value"])
    ctx.save(boot, "e6_bootstrap_vs_a1_val")
    print(table.pivot_table(index=["data", "method"], columns="rho", values=ctx.metric,
                            sort=False).round(2).to_string())
    print(table.pivot_table(index=["data", "method"], columns="rho", values="rho_realised",
                            sort=False).round(3).to_string())


def target(ctx):
    """Smallest budget at which each method recovers a share of the refine-all gain."""
    frame, low, high = budget_to_target(ctx, ctx.val, _val_allocator(ctx))
    ctx.save(frame, "budget_to_target_val")
    print(f"coarse {low:.2f}, refine-all {high:.2f}")
    print(frame.pivot(index="method", columns="fraction_of_refine_all_gain",
                      values="rho_needed").round(3).to_string())


def budget_to_target(ctx, table, allocator):
    ev = ctx.evaluator(table)
    n = len(ev.ids)
    low = ev.coarse
    high = ev.score(np.ones(n, dtype=bool))["building_iou"]
    column = ctx.chosen()["column"]
    methods = {m: (lambda rho, m=m: allocator(m, rho), 0.0) for m in METHODS}
    for name, (signal_column, _) in SIGNALS.items():
        if signal_column == column:
            continue
        scores = table[0][signal_column].to_numpy(float)
        methods[f"A1 on {name}"] = (lambda rho, s=scores: [ev.select(s, rho, False)],
                                    ctx.extra_cost(name))
    grid = np.round(np.arange(0.01, 1.0001, 0.01), 2)
    rows = []
    for name, (select, extra) in methods.items():
        values, realised = [], []
        for rho in grid:
            selections = select(rho)
            values.append(np.mean([ev.score(s)["building_iou"] for s in selections]))
            realised.append(np.mean([s.mean() for s in selections]))
        for fraction in FRACTIONS:
            goal = low + fraction * (high - low)
            hits = np.flatnonzero(np.array(values) >= goal)
            used = float(realised[hits[0]]) if len(hits) else np.nan
            rows.append({"method": name, "fraction_of_refine_all_gain": fraction,
                         "target": goal, "rho_needed": used,
                         "gflops_per_image": ctx.costs["coarse pass"] + extra
                         + used * ev.tiles * ctx.costs["refiner, one tile"]})
    return pd.DataFrame(rows), low, high


# ------------------------------------------------------------------ matched budget

def _allocators(ctx, multiplier=None):
    """{"val": [(tile mask, allocator)], "cv": [...]} and the scored tables."""
    sd, pooled = ctx.signal_sd(), ctx.pooled("fold2")
    folds = image_folds(ctx.fold2[0], ctx.cfg["cv_folds"])
    image_fold = ctx.fold2[0].assign(f=folds).groupby("image_id", sort=False)["f"].first()
    image_fold = image_fold.to_numpy()
    val = Allocator(ctx, ctx.val, ctx.fold2, ctx.pooled("val"), pooled, sd, multiplier)
    parts = {"val": [(np.ones(len(ctx.val[0]), dtype=bool), val)], "cv": []}
    for k in range(ctx.cfg["cv_folds"]):
        held = folds == k
        parts["cv"].append((held, Allocator(
            ctx, subset(ctx.fold2, held), subset(ctx.fold2, ~held), pooled[image_fold == k],
            pooled[image_fold != k], sd, multiplier)))
    return parts, {"val": ctx.val, "cv": ctx.fold2}


def _sweep(table, parts, method):
    """Selections of one method over the whole target grid: [target][order] -> flags."""
    out = []
    for rho in GRID:
        per_part = [(mask, allocator(method, float(rho))) for mask, allocator in parts]
        orders = []
        for order in range(len(per_part[0][1])):
            selected = np.zeros(len(table[0]), dtype=bool)
            for mask, selections in per_part:
                selected[np.flatnonzero(mask)] = selections[order]
            orders.append(selected)
        out.append(orders)
    return out


def _curves(ev, sweep, at):
    """IoU at matched budgets, one row per image order."""
    rows = []
    for order in range(len(sweep[0])):
        selections = [target[order] for target in sweep]
        values = [ev.score(s)["building_iou"] for s in selections]
        rows.append(interpolate([s.mean() for s in selections], values, at))
    return np.array(rows)


def _resampled(table, ev, sweep, at, building):
    """Bootstrap IoU at matched budgets, averaged over image orders."""
    out = 0
    for order in range(len(sweep[0])):
        selections = [target[order] for target in sweep]
        matrices = np.stack([_per_image(table, s) for s in selections])
        ids = ev.ids
        spent = np.array([[s[ids == i].sum() for i in dict.fromkeys(ids.tolist())]
                          for s in selections])
        out = out + bootstrap_curves(matrices, spent, ev.tiles, at, building)
    return out / len(sweep[0])


def matched(ctx):
    """Every allocation method at realised rho exactly 0.1, 0.2, 0.3; chooses A7's K."""
    at = ctx.budget["targets"]
    a7 = "A7 self-adjusting threshold"
    trials = {}
    for multiplier in MULTIPLIERS:
        parts, tables = _allocators(ctx, multiplier)
        sweep = _sweep(tables["cv"], parts["cv"], a7)
        trials[multiplier] = float(np.nanmean(
            _curves(ctx.evaluator(tables["cv"]), sweep, at)))
    best = max(trials, key=trials.get)
    print("A7: mean CV IoU by K multiplier", {k: round(v, 3) for k, v in trials.items()},
          "-> chosen", best)
    path = ROOT / "results" / "chosen_signal" / f"{ctx.dataset}_a7.json"
    with atomic_write(path) as tmp:
        tmp.write_text(json.dumps({"multiplier": best, "signal_sd": ctx.signal_sd(),
                                   "K": best * ctx.signal_sd(),
                                   "cv_iou_by_multiplier": trials}), "utf-8")

    parts, tables = _allocators(ctx, best)
    rows, boot = [], []
    compared = ["A3 controller", "A4 controller, image head", a7]
    for data in ("val", "cv"):
        ev = ctx.evaluator(tables[data])
        resampled = {}
        for method in METHODS:
            sweep = _sweep(tables[data], parts[data], method)
            values = _curves(ev, sweep, at)
            for j, rho in enumerate(at):
                rows.append({"data": data, "method": method, "rho": rho,
                             ctx.metric: float(values[:, j].mean()),
                             "sd_over_orders": float(values[:, j].std())})
            if method in compared + ["A2 threshold"]:
                resampled[method] = _resampled(tables[data], ev, sweep, at, ctx.building)
        point = pd.DataFrame(rows)
        point = point[point.data == data].set_index(["method", "rho"])[ctx.metric]
        for method in compared:
            difference = resampled[method] - resampled["A2 threshold"]
            for j, rho in enumerate(at):
                d = difference[:, j]
                d = d[~np.isnan(d)]
                p = 2 * min((d <= 0).sum() + 1, (d >= 0).sum() + 1) / (len(d) + 1)
                boot.append({"data": data, "method": method, "rho": rho,
                             "minus_A2": point[(method, rho)] - point[("A2 threshold", rho)],
                             "ci_low": float(np.quantile(d, 0.025)),
                             "ci_high": float(np.quantile(d, 0.975)),
                             "p_value": float(min(p, 1.0)), "resamples": len(d)})
    frame, boot = pd.DataFrame(rows), pd.DataFrame(boot)
    boot["p_holm"] = holm(boot["p_value"])
    ctx.save(frame, "matched_allocation")
    ctx.save(boot, "matched_vs_a2")
    print(frame.pivot_table(index=["data", "method"], columns="rho", values=ctx.metric,
                            sort=False).round(2).to_string())
    print(boot.round(3).to_string(index=False))


def locobudget(ctx):
    """Budget adherence when thresholds and controllers come from two other cities."""
    if ctx.dataset != "inria":
        raise SystemExit("leave-one-city-out is defined for Inria only")
    table = ctx.table(["fold2", "val"])
    pooled = np.concatenate([ctx.pooled("fold2"), ctx.pooled("val")])
    image_city = table[0].groupby("image_id", sort=False)["city"].first().to_numpy()
    column = ctx.chosen()["column"]
    methods = ["A2 threshold", "A3 controller", "A4 controller, image head",
               "A7 self-adjusting threshold"]
    rows = []
    for held in sorted(set(image_city)):
        run = table[0]["city"].to_numpy() == held
        calibration = subset(table, ~run)
        allocator = Allocator(ctx, subset(table, run), calibration, pooled[image_city == held],
                              pooled[image_city != held], float(calibration[0][column].std()))
        for rho in ctx.budget["targets"]:
            for method in methods:
                for order, selected in enumerate(allocator(method, rho)):
                    rows.append({"held_out_city": held, "method": method, "rho": rho,
                                 "order": order, "rho_realised": float(selected.mean()),
                                 "abs_deviation": abs(float(selected.mean()) - rho)})
    frame = pd.DataFrame(rows)
    ctx.save(frame, "loco_budget_runs")
    summary = frame.groupby(["method", "rho"], sort=False)[
        ["rho_realised", "abs_deviation"]].mean().reset_index()
    ctx.save(summary, "loco_budget")
    by_city = frame[frame.rho == 0.2].groupby(["method", "held_out_city"], sort=False)[
        "rho_realised"].mean().unstack()
    print(summary.round(4).to_string(index=False))
    print("realised rho by held-out city at target 0.2")
    print(by_city.round(3).to_string())


def rule(ctx):
    """Apply the pre-registered rule for the proposed allocation method (docs/gates.md)."""
    adherence = pd.read_csv(OUT / "inria_loco_budget.csv")
    adherence = adherence[np.isclose(adherence.rho, 0.2)].set_index("method")["abs_deviation"]
    values = pd.read_csv(OUT / "inria_matched_allocation.csv")
    values = values[(values.data == "cv") & np.isclose(values.rho, 0.2)]
    values = values.set_index("method")[ctx.metric]
    candidates = ["A3 controller", "A4 controller, image head", "A7 self-adjusting threshold"]
    passing = [m for m in candidates if adherence[m] <= 0.02]
    proposed = (max(passing, key=lambda m: values[m]) if passing
                else min(candidates, key=lambda m: adherence[m]))
    path = ROOT / "results" / "chosen_signal" / "proposed.json"
    with atomic_write(path) as tmp:
        tmp.write_text(json.dumps({"method": proposed, "qualifying": passing}), "utf-8")
    lines = ["| method | LOCO mean abs deviation at 0.2 | qualifies (<= 0.02) | "
             "CV IoU at matched 0.2 |", "|---|---|---|---|"]
    lines += [f"| {m} | {adherence[m]:.4f} | {'yes' if m in passing else 'no'} | "
              f"{values[m]:.2f} |" for m in candidates]
    lines += [f"| A2 threshold (baseline) | {adherence['A2 threshold']:.4f} | - | "
              f"{values['A2 threshold']:.2f} |", "",
              f"**Proposed method by the rule: {proposed}.**"
              + ("" if passing else " None qualified: smallest deviation.")]
    append_gate(ROOT / "docs" / "gates.md", "Proposed allocation method", lines)
    print("\n".join(lines))


# ------------------------------------------------------------------ E12

def learned_scores(ctx, split):
    """Utility of the best learned variant, (i) S1, per seed (Inria val / fold2)."""
    out = []
    for seed in ctx.cfg["seeds"]:
        path = ROOT / "results/selector/round2/scores" / f"r2_d0_S1_s{seed}.npz"
        with np.load(path) as data:
            out.append(data[split])
    return out


def e12(ctx):
    splits = [(split, table, learned_scores(ctx, split) if ctx.dataset == "inria" else None)
              for split, table in (("val", ctx.val), ("fold2", ctx.fold2))]
    rows, regions = e12_tables(ctx, splits)
    ctx.save(rows, "e12")
    ctx.save(regions, "e12_boundary_regions")
    print(regions.round(2).to_string(index=False))


def e12_tables(ctx, splits):
    """splits: [(name, table, learned utilities per seed or None)]."""
    areas = ["<100 px", "100-400 px", "400-1600 px", ">1600 px"]
    column, name = ctx.chosen()["column"], ctx.chosen()["signal"]
    rows, regions = [], []
    for split, table, learned in splits:
        scalars, arrays = table
        ev = ctx.evaluator(table)
        gain = scalars["gain"].to_numpy()
        pick = lambda c, u=False: [ev.select(scalars[c].to_numpy(float), 0.2, u)]
        selectors = {"gain oracle": pick("gain", True), "raw entropy": pick("entropy_mean"),
                     f"chosen: {name}": pick(column),
                     "cross-scale (extra pass)": pick("cross_scale"),
                     "residual energy": pick("residual_energy_mean")}
        if learned is not None:
            selectors["best learned: (i) S1"] = [ev.select(s, 0.2, True) for s in learned]
        oracle = selectors["gain oracle"][0]
        factors = {
            "residual energy decile": arrays["residual_energy"].reshape(len(gain), -1).mean(1),
            "coherence decile": arrays["residual_coherence"].reshape(len(gain), -1).mean(1),
            "boundary pixel share decile": arrays["confusion_coarse_boundary"].sum((1, 2))
            / scalars["valid_pixels"].to_numpy()}
        groups = []
        for factor, values in factors.items():
            d = np.argsort(np.argsort(values, kind="stable"), kind="stable") * 10 // len(gain) + 1
            groups += [(factor, str(k), d == k) for k in range(1, 11)]
        if ctx.dataset == "inria":
            groups += [("has a building of size", a, arrays["buildings_total"][:, k] > 0)
                       for k, a in enumerate(areas)]
            groups += [("city", c, scalars["city"].to_numpy() == c)
                       for c in sorted(scalars["city"].unique())]
        for factor, level, mask in groups:
            available = float(gain[oracle & mask].sum())
            for selector, selections in selectors.items():
                captured = np.mean([gain[s & mask].sum() for s in selections])
                rows.append({"split": split, "factor": factor, "level": level,
                             "selector": selector, "tiles": int(mask.sum()),
                             "mean_gain": float(gain[mask].mean()),
                             "capture": captured / available if available > 0 else np.nan})
        near_c, near_r = (arrays[f"confusion_{k}_boundary"].sum(0) for k in ("coarse", "refined"))
        all_c, all_r = (arrays[f"confusion_{k}"].sum(0) for k in ("coarse", "refined"))
        total_fixed = (all_c.sum() - np.trace(all_c)) - (all_r.sum() - np.trace(all_r))
        for region, coarse, refined in [("within 3 px", near_c, near_r),
                                        ("farther", all_c - near_c, all_r - near_r)]:
            pixels = coarse.sum()
            wrong_c, wrong_r = pixels - np.trace(coarse), pixels - np.trace(refined)
            regions.append({"split": split, "region": region,
                            "pixels_pct": 100 * pixels / all_c.sum(),
                            "coarse_error_pct": 100 * wrong_c / pixels,
                            "refined_error_pct": 100 * wrong_r / pixels,
                            "share_of_fixed_errors_pct": 100 * (wrong_c - wrong_r) / total_fixed})
    return pd.DataFrame(rows), pd.DataFrame(regions)


# ------------------------------------------------------------------ leave one city out

def loco(ctx):
    """Diagnostic only: does a ranking transfer to a city it was not fitted on?"""
    if ctx.dataset != "inria":
        raise SystemExit("leave-one-city-out is defined for Inria only")
    pool = ctx.table(["fold1", "fold2"])
    cities = sorted(pool[0]["city"].unique())
    column, name = ctx.chosen()["column"], ctx.chosen()["signal"]

    def capture(table, scores, utility=False):
        ev = ctx.evaluator(table)
        return ev.capture(scores, [0.2], utility)

    rows = []
    for held in cities:
        seen_mask = pool[0]["city"].to_numpy() != held
        seen, unseen = subset(pool, seen_mask), subset(pool, ~seen_mask)
        for label, c in (("raw entropy", "entropy_mean"), (name, column)):
            rows.append({"held_out_city": held, "method": label, "seed": 0,
                         "capture_seen": capture(seen, seen[0][c].to_numpy(float)),
                         "capture_unseen": capture(unseen, unseen[0][c].to_numpy(float))})
        val_seen = subset(ctx.val, ctx.val[0]["city"].to_numpy() != held)
        folds = image_folds(seen[0], ctx.cfg["cv_folds"])
        for seed in ctx.cfg["seeds"]:
            held_scores, unseen_captures = np.zeros(len(folds)), []
            for k in range(ctx.cfg["cv_folds"]):
                data = SelectorData(subset(seen, folds != k), val_seen, ctx.device, ctx.building)
                trials = [train_predictor(data, "gain", {"learning_rate": lr}, ctx.cfg, seed)
                          for lr in ctx.cfg["search"]["learning_rate"]]
                model, _, _ = max(trials, key=lambda t: t[1]["capture"])

                def predict(table):
                    model.eval()
                    with torch.no_grad():
                        return model(data.tensors(*table)["scalars"]).cpu().numpy().astype(float)

                held_scores[folds == k] = predict(subset(seen, folds == k))
                unseen_captures.append(capture(unseen, predict(unseen), True))
            rows.append({"held_out_city": held, "method": "predicted gain MLP", "seed": seed,
                         "capture_seen": capture(seen, held_scores, True),
                         "capture_unseen": float(np.mean(unseen_captures))})
    frame = pd.DataFrame(rows)
    table = frame.groupby(["method", "held_out_city"], sort=False)[
        ["capture_seen", "capture_unseen"]].mean().reset_index()
    table["relative_drop_pct"] = 100 * (1 - table.capture_unseen / table.capture_seen)
    ctx.save(table, "loco_diagnostic")
    print(table.round(3).to_string(index=False))


STAGES = {"signal": signal, "baselines": baselines, "matched": matched, "e6": e6,
          "target": target, "e12": e12, "loco": loco, "locobudget": locobudget, "rule": rule}


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", choices=["inria", "deepglobe"])
    parser.add_argument("stages", nargs="+", choices=STAGES)
    args = parser.parse_args()
    torch.backends.cudnn.deterministic = True
    ctx = Context(args.dataset)
    for name in args.stages:
        started, commit = datetime.now().isoformat(timespec="seconds"), git_commit()
        print(f"=== {args.dataset} {name}", flush=True)
        STAGES[name](ctx)
        log_run(run_id=f"{args.dataset}_prefreeze_{name}", phase="prefreeze",
                dataset=args.dataset, git_commit=commit, config_path="configs/selector.yaml",
                seed="0,1,2", start_time=started,
                end_time=datetime.now().isoformat(timespec="seconds"), status="complete",
                notes="val / CV only")


if __name__ == "__main__":
    main()
