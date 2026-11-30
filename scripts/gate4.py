"""Gate 4: RnP (docs/gates.md). Second freeze, designed after the first test run.

    python scripts/gate4.py grid               # val only
    python scripts/gate4.py freeze             # pick the config from the val grid
    python scripts/gate4.py run --split cv     # fold-2 with all controls
    python scripts/gate4.py decide             # Gate 4 on fold-2 CV
Test splits are accepted by `run` only after a second freeze of RnP exists
(results/final_configs/inria_rnp.yaml).
"""
import argparse
import itertools
import json
import time
from datetime import datetime

import numpy as np
import pandas as pd
import sbcf_alloc as sb
import torch
import yaml

import rnp_session as rs
from gainnet.budget.matched import bootstrap_curves
from gainnet.evaluation.gates import append_gate
from gainnet.evaluation.statistics import iou_metric
from gainnet.utils import ROOT, git_commit, log_run, set_seed

import rnp

GRID = {"S": [5, 10, 20], "lr": [1e-4, 3e-4, 1e-3], "tau": [0.0, 0.9], "beta": [0.0, 0.1],
        "params": ["classifier", "decoder"]}
RHOS = [0.1, 0.2, 0.3]
METHODS = ["rnp", "random", "tent"]
MARGIN = 0.3
FINAL = ROOT / "results" / "final_configs" / "inria_rnp.yaml"
CELLS = ["c00", "c01", "c10", "c11"]


def chosen_sbcf():
    d = json.loads((sb.OUT / "gate3_decision.json").read_text(encoding="utf-8"))
    return (d["score"], d["allocation"]) if d["passed"] else ("a", "A2 threshold")


def chosen_rnp():
    return json.loads((sb.OUT / "rnp_chosen.json").read_text(encoding="utf-8"))


def scored(matrix, extra=None):
    row = dict(zip(CELLS, (int(v) for v in matrix.reshape(-1))))
    return {**row, **(extra or {})}


def iou_of(frame):
    return float(iou_metric(frame[CELLS].sum().to_numpy().reshape(2, 2), 1))


# ------------------------------------------------------------------ val grid

def grid():
    score, allocation = chosen_sbcf()
    splits = sb.Splits()
    session = rs.Session()
    ids = list(dict.fromkeys(splits.val[0].image_id))
    selected = sb.select(splits.parts("val", score), allocation, 0.2)[0]      # order 0
    records = []
    for number, image_id in enumerate(ids):
        item = session.load(image_id)
        mask = selected[number * sb.TILES:(number + 1) * sb.TILES]
        chosen = np.flatnonzero(mask).tolist()
        session.verify_refiner(item, splits.val, number)
        base = session.score(item, rnp.compose(item.base_pred, item.refined, chosen), chosen)
        for lr, tau, beta, params in itertools.product(GRID["lr"], GRID["tau"], GRID["beta"],
                                                       GRID["params"]):
            started = time.perf_counter()
            if chosen:
                target, coverage = rnp.grid_target(item.refined, chosen, session.boxes,
                                                   session.geometry["image_size"],
                                                   item.logits.shape[-2:])
                out = rnp.adapt(session.base, item.hidden,
                                rnp.Supervised(item.logits, target, coverage, tau, beta),
                                params, lr, GRID["S"], seed=number)
            seconds = time.perf_counter() - started
            for steps in GRID["S"]:
                final = (rnp.compose(rnp.tile_predictions(out[steps], session.boxes,
                                                          session.geometry), item.refined, chosen)
                         if chosen else rnp.compose(item.base_pred, item.refined, chosen))
                result = session.score(item, final, chosen)
                records.append({"image_id": image_id, "S": steps, "lr": lr, "tau": tau,
                                "beta": beta, "params": params, "tiles": len(chosen),
                                "seconds_to_20": seconds, **result,
                                **{f"base_{k}": base[k] for k in CELLS}})
        print(f"{datetime.now():%H:%M:%S} val {number + 1}/{len(ids)} {image_id}: "
              f"{len(chosen)} tiles", flush=True)
    frame = pd.DataFrame(records)
    frame.to_csv(sb.OUT / "rnp_val_grid_per_image.csv", index=False)
    rows = []
    cost = float(sb.cost_of(selected.mean(), score))
    adapted = float((selected.reshape(-1, sb.TILES).sum(1) > 0).mean())
    for key, g in frame.groupby(["S", "lr", "tau", "beta", "params"], sort=False):
        steps = key[0]
        extra = rnp.adaptation_gflops(session.decoder_gflops, steps)
        base = g[[f"base_{k}" for k in CELLS]].sum().to_numpy().reshape(2, 2)
        sbcf = float(iou_metric(base, 1))
        rows.append({"S": steps, "lr": key[1], "tau": key[2], "beta": key[3], "params": key[4],
                     "val_iou": iou_of(g), "sbcf_same_tiles_iou": sbcf,
                     "minus_sbcf_same_tiles": iou_of(g) - sbcf,
                     "damage_rate_pct": 100 * g.damaged.sum() / g.unrefined_valid.sum(),
                     "fixed_rate_pct": 100 * g.fixed.sum() / g.unrefined_valid.sum(),
                     "rho_realised": float(selected.mean()),
                     "adaptation_gflops": extra * adapted, "total_gflops": cost + extra * adapted,
                     "decoder_gflops": session.decoder_gflops})
    table = pd.DataFrame(rows)
    table.to_csv(ROOT / "results" / "rnp_val_grid.csv", index=False)
    print(table.sort_values("val_iou", ascending=False).head(12).round(3).to_string(index=False))
    print("decoder GFLOPs:", round(session.decoder_gflops, 2))


def freeze():
    table = pd.read_csv(ROOT / "results" / "rnp_val_grid.csv")
    table["key_iou"] = table.val_iou.round(2)
    table["key_params"] = (table.params != "classifier").astype(int)
    best = table.sort_values(["key_iou", "S", "key_params", "lr", "tau", "beta"],
                             ascending=[False, True, True, True, True, True]).iloc[0]
    config = {"S": int(best.S), "lr": float(best.lr), "tau": float(best.tau),
              "beta": float(best.beta), "params": str(best.params),
              "decoder_gflops": float(best.decoder_gflops)}
    score, allocation = chosen_sbcf()
    (sb.OUT / "rnp_chosen.json").write_text(json.dumps(config), encoding="utf-8")
    top = table.sort_values("val_iou", ascending=False).head(8)
    lines = [f"Second freeze, designed after the first test run. SB-CF base: score ({score}), "
             f"{allocation}. All {len(table)} configs ran (no grid cut); every row is in "
             "results/rnp_val_grid.csv. Val, rho = 0.2, image order 0.", "",
             f"Decoder forward: {config['decoder_gflops']:.2f} GFLOPs (fvcore).", "", "```",
             top[["S", "lr", "tau", "beta", "params", "val_iou", "sbcf_same_tiles_iou",
                  "damage_rate_pct", "total_gflops"]].round(3).astype({"lr": object}).assign(lr=top.lr.map("{:g}".format)).to_string(index=False), "```", "",
             f"SB-CF with the same tiles: {best.sbcf_same_tiles_iou:.2f}. Range of val IoU over "
             f"the grid: {table.val_iou.min():.2f} to {table.val_iou.max():.2f}.", "",
             f"**Frozen RnP config: S = {config['S']}, L = {config['lr']:g}, tau = "
             f"{config['tau']:g}, beta = {config['beta']:g}, params = {config['params']}.**"]
    append_gate(ROOT / "docs" / "gates.md", "Gate 4 config, chosen on val (second freeze)", lines)
    print("\n".join(lines))


# ------------------------------------------------------------------ chosen config + controls

def random_tiles(count, image_number, order, rho):
    rng = np.random.default_rng([1234, image_number, order, int(round(rho * 100))])
    return sorted(rng.choice(sb.TILES, size=count, replace=False).tolist())


def run(split, rhos=RHOS, methods=METHODS):
    if split.startswith("test") and not FINAL.exists():
        raise PermissionError("RnP is not frozen: no test run")
    score, allocation = chosen_sbcf()
    config = chosen_rnp()
    splits = sb.Splits(allow_test=split.startswith("test"))
    table = splits.table(split)
    parts = splits.parts(split, score)
    selections = {rho: sb.select(parts, allocation, rho) for rho in rhos}
    session = rs.Session()
    ids = list(dict.fromkeys(table[0].image_id))
    records = []
    for number, image_id in enumerate(ids):
        item = session.load(image_id)
        session.verify_refiner(item, table, number)
        cache = {}

        def result(mode, tiles):
            key = (mode, tuple(tiles))
            if key not in cache:
                if mode == "sbcf":
                    final = rnp.compose(item.base_pred, item.refined, tiles)
                else:
                    final = rnp.propagate(session.base, item.hidden, item.logits, item.base_pred,
                                          item.refined, tiles, session.boxes, session.geometry,
                                          config, seed=number,
                                          mode="tent" if mode == "tent" else "rnp")
                cache[key] = session.score(item, final, tiles)
            return cache[key]

        for rho in rhos:
            for order, selected in enumerate(selections[rho]):
                chosen = np.flatnonzero(
                    selected[number * sb.TILES:(number + 1) * sb.TILES]).tolist()
                for mode in ["sbcf", *methods]:
                    tiles = (random_tiles(len(chosen), number, order, rho) if mode == "random"
                             else chosen)
                    records.append({"image_id": image_id, "image": number, "rho": rho,
                                    "order": order, "method": mode, "tiles": len(chosen),
                                    **result(mode, tiles)})
        print(f"{datetime.now():%H:%M:%S} {split} {number + 1}/{len(ids)} {image_id}", flush=True)
    pd.DataFrame(records).to_csv(sb.OUT / f"rnp_{split}_records.csv", index=False)


# ------------------------------------------------------------------ evaluation

def sbcf_curve_matrices(split, splits, score, allocation):
    """Per image order: (targets + 1, images, 2, 2) and (targets + 1, images) tiles; the
    last point is every tile refined (the extension fixed in docs/gates.md)."""
    table = splits.table(split)
    swept = sb.sweep(splits.parts(split, score), allocation)
    everything = np.ones(len(table[0]), dtype=bool)
    out = []
    for order in range(len(swept[0])):
        made = [sb.per_image(table, target[order]) for target in swept]
        made.append(sb.per_image(table, everything))
        out.append((np.stack([m for m, _ in made]), np.stack([n for _, n in made])))
    return out


def cost_curve(costs, values, at):
    """IoU at cost `at` on one curve; flat beyond its ends."""
    x, inverse = np.unique(np.round(costs, 9), return_inverse=True)
    y = np.bincount(inverse, weights=values) / np.bincount(inverse)
    return np.interp(at, x, y)


def evaluate(split, records, n_resamples=10_000, seed=0):
    """Rows per rho: IoU, cost and paired intervals of RnP and its controls."""
    score, allocation = chosen_sbcf()
    config = chosen_rnp()
    splits = sb.Splits(allow_test=split.startswith("test"))
    curves = sbcf_curve_matrices(split, splits, score, allocation)
    images = records.image.nunique()
    counts = np.random.default_rng(seed).multinomial(images, np.full(images, 1 / images),
                                                     size=n_resamples)
    extra = rnp.adaptation_gflops(config["decoder_gflops"], config["S"])
    fixed_cost = sb.BASE + sb.EXTRA[score]
    # resampled SB-CF curves, once
    resampled = []
    for matrices, spent in curves:
        values = iou_metric(np.einsum("ri,tic->rtc", counts,
                                      matrices.reshape(len(matrices), images, 4),
                                      optimize=True).reshape(n_resamples, len(matrices), 2, 2), 1)
        costs = fixed_cost + sb.TILE * (counts @ spent.T) / images
        resampled.append((costs, values))
    rows = []
    for rho, group in records.groupby("rho", sort=True):
        point, boot, cost, cost_boot, damage = {}, {}, {}, {}, {}
        for method, g in group.groupby("method", sort=False):
            values, boots, costs, cost_boots = [], [], [], []
            for order, o in g.groupby("order", sort=True):
                o = o.sort_values("image")
                m = o[CELLS].to_numpy()
                k = o.tiles.to_numpy()
                c = fixed_cost + sb.TILE * k + (extra if method != "sbcf" else 0) * (k > 0)
                values.append(float(iou_metric(m.sum(0).reshape(2, 2), 1)))
                boots.append(iou_metric((counts @ m).reshape(-1, 2, 2), 1))
                costs.append(c.mean())
                cost_boots.append(counts @ c / images)
            point[method], boot[method] = values, boots
            cost[method], cost_boot[method] = costs, cost_boots
            if method != "sbcf":
                damage[method] = (100 * g.damaged.sum() / g.unrefined_valid.sum(),
                                  100 * g.fixed.sum() / g.unrefined_valid.sum())
        for method in point:
            orders = len(point[method])
            matched, matched_boot = [], []
            for order in range(orders):
                matrices, spent = curves[order]
                x = fixed_cost + sb.TILE * spent.mean(1)
                y = iou_metric(matrices.sum(1), 1)
                matched.append(cost_curve(x, y, cost[method][order]))
                rc, rv = resampled[order]
                at = cost_boot[method][order]
                matched_boot.append(np.array([cost_curve(rc[r], rv[r], at[r])
                                              for r in range(n_resamples)]))
            iou = float(np.mean(point[method]))
            row = {"split": split, "rho": rho, "method": method, "building_iou": iou,
                   "gflops": float(np.mean(cost[method])),
                   "tiles_per_image": float(group[group.method == method].tiles.mean()),
                   "sbcf_at_same_cost": float(np.mean(matched)),
                   "minus_sbcf": iou - float(np.mean(matched))}
            d = np.mean(boot[method], axis=0) - np.mean(matched_boot, axis=0)
            row["minus_sbcf_low"], row["minus_sbcf_high"] = np.nanquantile(d, [0.025, 0.975])
            if method == "rnp":
                for other in ("tent", "random"):
                    if other not in point:
                        continue
                    d = np.mean(boot["rnp"], axis=0) - np.mean(boot[other], axis=0)
                    row[f"minus_{other}"] = iou - float(np.mean(point[other]))
                    row[f"minus_{other}_low"], row[f"minus_{other}_high"] = np.quantile(
                        d, [0.025, 0.975])
            if method in damage:
                row["damage_rate_pct"], row["fixed_rate_pct"] = damage[method]
            rows.append(row)
    return pd.DataFrame(rows)


def decide():
    records = pd.read_csv(sb.OUT / "rnp_cv_records.csv")
    out = evaluate("cv", records)
    out.to_csv(sb.OUT / "rnp_cv_summary.csv", index=False)
    r = out[out.method == "rnp"].set_index("rho")
    passes = (r.minus_sbcf >= MARGIN) & (r.minus_tent >= MARGIN)
    interval = bool(r.loc[0.2, "minus_sbcf_low"] > 0 and r.loc[0.2, "minus_tent_low"] > 0)
    passed = bool(passes.sum() >= 2 and interval)
    config = chosen_rnp()
    columns = ["rho", "method", "building_iou", "gflops", "sbcf_at_same_cost", "minus_sbcf",
               "minus_sbcf_low", "minus_sbcf_high", "damage_rate_pct", "fixed_rate_pct"]
    lines = ["Second freeze, designed after the first test run. Fold-2 CV, 39 images, 5 image "
             f"orders. Config: {json.dumps({k: v for k, v in config.items()})}.", "", "```",
             out[columns].round(3).to_string(index=False), "```", "", "RnP against the controls:",
             "", "```",
             r[["minus_sbcf", "minus_sbcf_low", "minus_sbcf_high", "minus_tent",
                "minus_tent_low", "minus_tent_high", "minus_random", "minus_random_low",
                "minus_random_high"]].round(3).to_string(), "```", "",
             f"Budgets with both margins >= {MARGIN}: {int(passes.sum())} of 3 (need 2). Both "
             f"intervals above zero at rho 0.2: {'yes' if interval else 'no'}.", "",
             f"## Gate 4 decision: **{'PASSED' if passed else 'FAILED'}**"]
    append_gate(ROOT / "docs" / "gates.md", "Gate 4 result (second freeze)", lines)
    (sb.OUT / "gate4_decision.json").write_text(json.dumps({"passed": passed}), encoding="utf-8")
    print("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["grid", "freeze", "run", "decide"])
    parser.add_argument("--split", default="cv")
    args = parser.parse_args()
    set_seed(0)
    started, commit = datetime.now().isoformat(timespec="seconds"), git_commit()
    if args.step == "run":
        run(args.split)
    else:
        {"grid": grid, "freeze": freeze, "decide": decide}[args.step]()
    log_run(run_id=f"gate4_{args.step}" + (f"_{args.split}" if args.step == "run" else ""),
            phase="second_freeze", dataset="inria", git_commit=commit, seed=0,
            config_path="scripts/gate4.py", start_time=started,
            end_time=datetime.now().isoformat(timespec="seconds"), status="complete")


if __name__ == "__main__":
    main()
