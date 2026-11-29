"""Strong-base study (pre-registered in docs/gates.md).

    python scripts/strong_base.py tables     # gain tables: val, fold-2, test (not scored)
    python scripts/strong_base.py dense      # dense reference points on val and fold-2
    python scripts/strong_base.py evaluate   # allocation curves and the success rule
Nothing here scores a test image: the table builder only writes per-tile records.
"""
import argparse
from datetime import datetime

import numpy as np
import pandas as pd

import prefreeze as pf
from gainnet.budget.matched import interpolate
from gainnet.data.images import resolve_ids
from gainnet.evaluation.segment import validate_coarse, validate_refiner
from gainnet.evaluation.statistics import iou_metric
from gainnet.pipeline import Pipeline, _LazyStore
from gainnet.selector.train import image_folds, subset
from gainnet.utils import ROOT, atomic_write, git_commit, load_config, log_run

OUT = ROOT / "results" / "strong_base"
STAGE1, REFINER, LONG_SIDE = "inria_dense2x_coarse", "inria_refiner_A", 2048
BUDGETS = [0.1, 0.2, 0.3, 0.5]
METHODS = ["A1 fixed", "A2 threshold", "A4 controller, image head",
           "A7 self-adjusting threshold"]
MULTIPLIER = 0.5
MARGIN = 0.5
# GFLOPs per image: fvcore, B0 whole-image pass = a x P + b x P^2 with P in units of
# 1024^2 (exact at 512, 1024, 1536, 2048); full resolution = 100 refiner tiles
TILE = 13.2171776
STAGE1_COST = 375.624
DENSE = {"thumbnail coarse (1024)": 43.977, "dense 2x (2048)": STAGE1_COST,
         "dense 3x (3072)": 1594.1, "full resolution, context-free": 100 * TILE}
RUNS = {"thumbnail coarse (1024)": ("inria_coarse_A", 1024),
        "dense 2x (2048)": (STAGE1, 2048), "dense 3x (3072)": ("inria_dense3x_coarse", 3072),
        "full resolution, context-free": ("inria_gate0_refiner_nocontext", None)}
SLUG = {"thumbnail coarse (1024)": "coarse1024", "dense 2x (2048)": "dense2x",
        "dense 3x (3072)": "dense3x", "full resolution, context-free": "full"}


def save(frame, name):
    OUT.mkdir(parents=True, exist_ok=True)
    with atomic_write(OUT / f"{name}.csv") as tmp:
        frame.to_csv(tmp, index=False)


def pipeline():
    return Pipeline(load_config(ROOT / "configs" / "pipeline_inria.yaml"))


# ------------------------------------------------------------------ gain tables

def tables():
    p = pipeline()
    segmenters = pf.json.loads((ROOT / "results" / "tables" / "inria_segmenters.json")
                               .read_text(encoding="utf-8"))
    val = resolve_ids("val", p.splits)
    stage1 = p.segmenter(STAGE1, False)
    temperature = p.temperature(stage1, val, LONG_SIDE)
    del stage1
    save(pd.DataFrame([{"stage1": STAGE1, "temperature": temperature}]), "temperature")
    for split, fold in (("val", 0), ("fold2", 2), ("test-seen", 0), ("test-unseen", 0)):
        # test tables are built, not scored (team instruction, pre-registration)
        ids = resolve_ids(split, p.splits, allow_test=split.startswith("test"))
        p.table("strong", split, fold, ids, STAGE1, REFINER, LONG_SIDE, temperature,
                segmenters["class_weights"])


# ------------------------------------------------------------------ dense points

def dense():
    p = pipeline()
    for split in ("val", "fold2"):
        ids = resolve_ids(split, p.splits)
        store = _LazyStore(p.data_dir, p.store_class)
        for name, (run_id, long_side) in RUNS.items():
            path = OUT / f"dense_{SLUG[name]}_{split}_confusion.csv"
            if path.exists() or not (ROOT / "checkpoints" / run_id / "DONE").exists():
                continue
            model = p.segmenter(run_id, False)
            rows = []
            for image_id in ids:
                if long_side:
                    m = validate_coarse(model, store, [image_id], p.geometry, long_side,
                                        p.device)
                else:
                    m = validate_refiner(model, store, [image_id], p.geometry, p.device)
                rows.append({"image_id": image_id,
                             **{f"c{i}{j}": m[i, j] for i in range(2) for j in range(2)}})
            save(pd.DataFrame(rows), path.stem)
            print(split, name, round(float(iou_metric(confusions(split, name).sum(0), 1)), 2),
                  flush=True)


def confusions(split, name):
    frame = pd.read_csv(OUT / f"dense_{SLUG[name]}_{split}_confusion.csv")
    return frame[["c00", "c01", "c10", "c11"]].to_numpy().reshape(-1, 2, 2)


# ------------------------------------------------------------------ evaluation

def context():
    ctx = pf.Context("inria")
    ctx.directory = ROOT / "gain_tables" / "strong"
    ctx.val, ctx.fold2 = ctx.table(["val"]), ctx.table(["fold2"])
    return ctx


def allocators(ctx):
    """val: fitted and calibrated on fold-2. fold-2: 3-fold CV over whole images."""
    sd = float(ctx.fold2[0]["entropy_q90"].std())
    pooled = ctx.pooled("fold2")
    folds = image_folds(ctx.fold2[0], ctx.cfg["cv_folds"])
    image_fold = ctx.fold2[0].assign(f=folds).groupby("image_id", sort=False)["f"].first()
    image_fold = image_fold.to_numpy()
    val = pf.Allocator(ctx, ctx.val, ctx.fold2, ctx.pooled("val"), pooled, sd, MULTIPLIER)
    parts = {"val": [(np.ones(len(ctx.val[0]), dtype=bool), val)], "fold2": []}
    for k in range(ctx.cfg["cv_folds"]):
        held = folds == k
        parts["fold2"].append((held, pf.Allocator(
            ctx, subset(ctx.fold2, held), subset(ctx.fold2, ~held), pooled[image_fold == k],
            pooled[image_fold != k], sd, MULTIPLIER)))
    return parts, {"val": ctx.val, "fold2": ctx.fold2}


def dense_points(split):
    rows = []
    for name, cost in DENSE.items():
        if (OUT / f"dense_{SLUG[name]}_{split}_confusion.csv").exists():
            rows.append({"split": split, "model": name, "gflops": cost,
                         "building_iou": float(iou_metric(confusions(split, name).sum(0), 1))})
    return pd.DataFrame(rows).sort_values("gflops").reset_index(drop=True)


def evaluate():
    ctx = context()
    parts, scored = allocators(ctx)
    points = pd.concat([dense_points(s) for s in ("val", "fold2")], ignore_index=True)
    needed = {"thumbnail coarse (1024)", "dense 2x (2048)", "full resolution, context-free"}
    if not needed <= set(points.model):
        raise SystemExit("run the dense step first")
    save(points, "dense_points")
    curves, rows = [], []
    for split in ("val", "fold2"):
        table, ev = scored[split], ctx.evaluator(scored[split])
        line = points[points.split == split]
        costs = STAGE1_COST + np.array(BUDGETS) * ev.tiles * TILE
        reference = np.interp(costs, line.gflops, line.building_iou)
        # paired bootstrap of the dense line (same resamples as the pipeline curves)
        n = len(confusions(split, "dense 2x (2048)"))
        counts = np.random.default_rng(0).multinomial(n, np.full(n, 1 / n), size=10_000)
        resampled_dense = np.stack([iou_metric(
            (counts @ confusions(split, m).reshape(n, -1)).reshape(-1, 2, 2), 1)
            for m in line.model])
        resampled_line = np.stack([np.array([np.interp(costs[j], line.gflops,
                                                       resampled_dense[:, r])
                                             for j in range(len(BUDGETS))])
                                   for r in range(resampled_dense.shape[1])])
        for method in METHODS:
            sweep = pf._sweep(table, parts[split], method)
            values = pf._curves(ev, sweep, BUDGETS)
            boot = pf._resampled(table, ev, sweep, BUDGETS, 1) - resampled_line
            for j, rho in enumerate(BUDGETS):
                iou = float(values[:, j].mean())
                d = boot[:, j]
                d = d[~np.isnan(d)]
                rows.append({"split": split, "method": method, "rho": rho,
                             "gflops": float(costs[j]), "building_iou": iou,
                             "sd_over_orders": float(values[:, j].std()),
                             "dense_line": float(reference[j]),
                             "minus_line": iou - float(reference[j]),
                             "ci_low": float(np.quantile(d, 0.025)),
                             "ci_high": float(np.quantile(d, 0.975))})
            for order in range(len(sweep[0])):
                for g, target in zip(pf.GRID, sweep):
                    s = target[order]
                    curves.append({"split": split, "method": method, "order": order,
                                   "target": float(g), "rho_realised": float(s.mean()),
                                   "building_iou": ev.score(s)["building_iou"]})
        low, high = ev.coarse, ev.score(np.ones(len(table[0]), dtype=bool))["building_iou"]
        print(f"{split}: stage 1 alone {low:.2f}, refine all {high:.2f}")
    frame = pd.DataFrame(rows)
    save(frame, "allocation_vs_dense_line")
    curve = pd.DataFrame(curves).groupby(["split", "method", "target"], sort=False)[
        ["rho_realised", "building_iou"]].mean().reset_index()
    curve["gflops"] = STAGE1_COST + curve.rho_realised * 100 * TILE
    save(curve, "curves")
    a4 = frame[frame.method == "A4 controller, image head"].set_index(["split", "rho"])
    passing = [r for r in BUDGETS if a4.loc[("val", r), "minus_line"] >= MARGIN
               and a4.loc[("fold2", r), "minus_line"] > 0]
    print(points.round(2).to_string(index=False))
    print(frame.round(2).to_string(index=False))
    print("SUCCESS RULE:", "met at rho " + ", ".join(map(str, passing)) if passing
          else "not met")
    save(pd.DataFrame([{"passes": bool(passing), "budgets": " ".join(map(str, passing)),
                        "margin": MARGIN, "time": datetime.now().isoformat(timespec="minutes"),
                        "points": " ".join(sorted(set(points.model)))}]), "rule")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["tables", "dense", "evaluate"])
    step = parser.parse_args().step
    started, commit = datetime.now().isoformat(timespec="seconds"), git_commit()
    {"tables": tables, "dense": dense, "evaluate": evaluate}[step]()
    log_run(run_id=f"strong_base_{step}", phase="strong_base", dataset="inria",
            git_commit=commit, seed=0, config_path="configs/pipeline_inria.yaml",
            start_time=started, end_time=datetime.now().isoformat(timespec="seconds"),
            status="complete")


if __name__ == "__main__":
    main()
