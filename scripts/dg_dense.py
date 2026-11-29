"""DeepGlobe 2x dense model (optional): B0 on 612 crops of 1224 thumbnails, fold 1.

    python scripts/dg_dense.py train score compare
Scored on val and test after the first test run; the checkpoint is picked on val.
"""
import argparse
from datetime import datetime

import numpy as np
import pandas as pd
import yaml

import prefreeze as pf
import test_run
from gainnet.data.images import resolve_ids
from gainnet.evaluation.segment import validate_coarse
from gainnet.evaluation.statistics import holm, iou_metric
from gainnet.pipeline import Pipeline, _LazyStore
from gainnet.tables.schema import load_table
from gainnet.utils import ROOT, atomic_write, git_commit, load_config, log_run

RUN, LONG_SIDE, CROP = "deepglobe_dense2x_coarse", 1224, 612
OUT = ROOT / "results" / "dg_dense"
METHODS = ["A1 fixed", "A2 threshold", "A4 controller, image head", "A6 oracle allocation"]


def save(frame, name):
    OUT.mkdir(parents=True, exist_ok=True)
    with atomic_write(OUT / f"{name}.csv") as tmp:
        frame.to_csv(tmp, index=False)


def pipeline(crop=None):
    cfg = load_config(ROOT / "configs" / "pipeline_deepglobe.yaml")
    if crop:
        cfg["training"] = {**cfg["training"], "crop": crop}
    return Pipeline(cfg), cfg


def train():
    p, cfg = pipeline(CROP)
    resolve_ids("fold1", p.splits)                  # refuses test ids
    p.train(RUN, "optional", "coarse", "fold1", "val", cfg["iterations"]["coarse"], LONG_SIDE)


def score():
    p, _ = pipeline()
    model = p.segmenter(RUN, False)
    store = _LazyStore(p.data_dir, p.store_class)
    n_classes = len(p.geometry["classes"])
    for split in ("val", "test"):
        ids = resolve_ids(split, p.splits, allow_test=split == "test")
        m = np.stack([validate_coarse(model, store, [i], p.geometry, LONG_SIDE, p.device)
                      for i in ids])
        columns = [f"c{i}_{j}" for i in range(n_classes) for j in range(n_classes)]
        save(pd.DataFrame(m.reshape(len(ids), -1), columns=columns).assign(image_id=ids),
             f"{split}_confusion")
        print(f"{split}: DeepGlobe dense 2x mIoU {float(iou_metric(m.sum(0))):.2f}", flush=True)


def compare():
    """Pipeline against the dense model at equal cost."""
    costs = pd.read_csv(ROOT / "results" / "costs.csv")
    costs = costs[costs.dataset == "deepglobe"].set_index("component")["gflops"]
    coarse, dense = costs["coarse pass"], costs["second coarse pass at 2x (cross-scale)"]
    final = yaml.safe_load((ROOT / "results" / "final_configs" / "deepglobe.yaml")
                           .read_text(encoding="utf-8"))
    ctx = pf.Context("deepglobe")
    pooled_val, pooled_fold2 = ctx.pooled("val"), ctx.pooled("fold2")
    rows = []
    for split in ("val", "test"):
        if split == "val":
            table, pooled, calibration = ctx.val, pooled_val, None
        else:
            table = load_table(ctx.directory, "deepglobe", split)
            pooled = test_run.pooled_features(ctx, split, table[0])
            calibration = (ctx.val, pooled_val)
        allocator = pf.Allocator(ctx, table, ctx.fold2, pooled, pooled_fold2,
                                 final["a7"]["signal_sd"], final["a7"]["multiplier"],
                                 calibration)
        ev = ctx.evaluator(table)
        rho = float((dense - coarse) / (ev.tiles * costs["refiner, one tile"]))
        frame = pd.read_csv(OUT / f"{split}_confusion.csv")
        ids = list(dict.fromkeys(table[0]["image_id"]))
        if [str(i) for i in frame["image_id"]] != [str(i) for i in ids]:
            raise AssertionError("image order differs")
        k = int(round(np.sqrt(frame.shape[1] - 1)))
        n = len(ids)
        matrices = frame.drop(columns="image_id").to_numpy().reshape(n, k, k)
        counts = np.random.default_rng(0).multinomial(n, np.full(n, 1 / n), size=10_000)
        resampled = iou_metric((counts @ matrices.reshape(n, -1)).reshape(-1, k, k))
        value = float(iou_metric(matrices.sum(0)))
        parts = [(np.ones(len(table[0]), dtype=bool), allocator)]
        for method in METHODS:
            sweep = pf._sweep(table, parts, method)
            iou = float(pf._curves(ev, sweep, [rho])[:, 0].mean())
            d = pf._resampled(table, ev, sweep, [rho], None)[:, 0] - resampled
            d = d[~np.isnan(d)]
            p = 2 * min((d <= 0).sum() + 1, (d >= 0).sum() + 1) / (len(d) + 1)
            rows.append({"split": split, "method": method, "gflops": float(dense), "rho": rho,
                         "pipeline_miou": iou, "dense2x_miou": value,
                         "difference": iou - value, "ci_low": float(np.quantile(d, 0.025)),
                         "ci_high": float(np.quantile(d, 0.975)), "p_value": float(min(p, 1.0))})
    out = pd.DataFrame(rows)
    out["p_holm"] = out.groupby("split")["p_value"].transform(lambda p: holm(p))
    save(out, "vs_pipeline")
    print(out.round(3).to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("steps", nargs="+", choices=["train", "score", "compare"])
    for step in parser.parse_args().steps:
        started, commit = datetime.now().isoformat(timespec="seconds"), git_commit()
        {"train": train, "score": score, "compare": compare}[step]()
        log_run(run_id=f"dg_dense_{step}", phase="optional", dataset="deepglobe",
                git_commit=commit, seed=0, config_path="configs/pipeline_deepglobe.yaml",
                start_time=started, end_time=datetime.now().isoformat(timespec="seconds"),
                status="complete")


if __name__ == "__main__":
    main()
