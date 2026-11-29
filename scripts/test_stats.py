"""Statistics on the saved test outputs: pipeline against the dense points at equal cost.

    python scripts/test_stats.py
Paired bootstrap over images (10,000), Holm within each table. Chooses nothing.
"""
from datetime import datetime

import numpy as np
import pandas as pd

import prefreeze as pf
import test_run
from gainnet.evaluation.statistics import holm, iou_metric
from gainnet.tables.schema import load_table
from gainnet.utils import ROOT, atomic_write, git_commit, log_run

TEST = ROOT / "results" / "test"
TILE, COARSE, DENSE2X = 13.2171776, 43.977, 375.624
METHODS = ["A1 fixed", "A2 threshold", "A4 controller, image head",
           "A7 self-adjusting threshold", "A6 oracle allocation"]


def confusions(path):
    frame = pd.read_csv(path)
    return frame[["c00", "c01", "c10", "c11"]].to_numpy().reshape(-1, 2, 2), frame["image_id"]


def interval(d):
    d = d[~np.isnan(d)]
    p = 2 * min((d <= 0).sum() + 1, (d >= 0).sum() + 1) / (len(d) + 1)
    return {"ci_low": float(np.quantile(d, 0.025)), "ci_high": float(np.quantile(d, 0.975)),
            "p_value": float(min(p, 1.0))}


def main():
    started, commit = datetime.now().isoformat(timespec="seconds"), git_commit()
    rows = []
    for split in ("test-unseen", "test-seen"):
        run = test_run.Run("inria", False)
        ctx = run.ctx
        table = load_table(ctx.directory, "inria", split)
        allocator = run.allocator(table, test_run.pooled_features(ctx, split, table[0]))
        ev = ctx.evaluator(table)
        parts = [(np.ones(len(table[0]), dtype=bool), allocator)]
        ids = list(dict.fromkeys(table[0]["image_id"]))
        n = len(ids)
        counts = np.random.default_rng(0).multinomial(n, np.full(n, 1 / n), size=10_000)
        for name, file, cost in (("dense 2x", "dense2x", DENSE2X),
                                 ("full resolution, context-free", "densefull", 100 * TILE)):
            matrices, order = confusions(TEST / f"inria_{split}_{file}_confusion.csv")
            if list(order) != ids:
                raise AssertionError("image order differs")
            value = float(iou_metric(matrices.sum(0), 1))
            resampled = iou_metric((counts @ matrices.reshape(n, -1)).reshape(-1, 2, 2), 1)
            rho = (cost - COARSE) / (100 * TILE)
            methods = METHODS if rho < 0.55 else []
            for method in methods:
                sweep = pf._sweep(table, parts, method)
                iou = float(pf._curves(ev, sweep, [rho])[:, 0].mean())
                d = pf._resampled(table, ev, sweep, [rho], 1)[:, 0] - resampled
                rows.append({"split": split, "dense": name, "gflops": cost, "rho": rho,
                             "method": method, "pipeline_iou": iou, "dense_iou": value,
                             "pipeline_minus_dense": iou - value, **interval(d)})
            if not methods:         # above any controller budget: compare refine-all
                every = np.ones(len(table[0]), dtype=bool)
                matrices_p = pf._per_image(table, every)
                iou = float(iou_metric(matrices_p.sum(0), 1))
                d = iou_metric((counts @ matrices_p.reshape(n, -1)).reshape(-1, 2, 2), 1) \
                    - resampled
                rows.append({"split": split, "dense": name, "gflops": cost, "rho": 1.0,
                             "method": "refine all (1366 GFLOPs)", "pipeline_iou": iou,
                             "dense_iou": value, "pipeline_minus_dense": iou - value,
                             **interval(d)})
    frame = pd.DataFrame(rows)
    frame["p_holm"] = holm(frame["p_value"])
    with atomic_write(TEST / "inria_pipeline_vs_dense.csv") as tmp:
        frame.to_csv(tmp, index=False)
    print(frame.round(3).to_string(index=False))
    log_run(run_id="test_stats", phase="test", dataset="inria", git_commit=commit, seed=0,
            config_path="results/final_configs/inria.yaml", start_time=started,
            end_time=datetime.now().isoformat(timespec="seconds"), status="complete")


if __name__ == "__main__":
    main()
