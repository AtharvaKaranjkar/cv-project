"""E9: the pipeline with the context-free refiner (definitions: docs/deviations.md).

    python scripts/e9.py tables dense3x analyse diagnose figures
Run after the first test run; nothing here tunes a setting.
"""
import argparse
from datetime import datetime

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml
from PIL import Image

import prefreeze as pf
import strong_base as sb
import test_run
from gainnet.data.images import resolve_ids
from gainnet.data.tiling import tile_boxes
from gainnet.evaluation.segment import (coarse_forward, evaluating, label_core, refine_tiles,
                                        tile_logits, validate_coarse)
from gainnet.evaluation.statistics import holm, iou_metric
from gainnet.pipeline import Pipeline, _LazyStore
from gainnet.selector.train import image_folds, subset
from gainnet.tables.gain import confusion
from gainnet.tables.schema import load_table
from gainnet.utils import ROOT, atomic_write, git_commit, load_config, log_run

OUT = ROOT / "results" / "e9"
TEST = ROOT / "results" / "test"
FIG = ROOT / "results" / "figures"
NOCONTEXT = "inria_gate0_refiner_nocontext"
METHODS = ["A1 fixed", "A2 threshold", "A4 controller, image head", "A5 global top-K",
           "A6 oracle allocation"]
BUDGETS = [0.1, 0.2, 0.3, 0.5]
TILE, COARSE, DENSE2X, DENSE3X = 13.2171776, 43.977, 375.624, 1594.1
EQUAL = (DENSE2X - COARSE) / (100 * TILE)       # rho at the cost of the 2x dense model
SPLITS = ["val", "fold2", "test-unseen", "test-seen"]
ANALYSE = ["val", "cv", "test-unseen", "test-seen"]
TEST_SPLITS = ["test-unseen", "test-seen"]
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"

plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": GRID,
                     "axes.grid": True, "grid.color": GRID, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False,
                     "savefig.dpi": 180, "savefig.bbox": "tight"})


def save(frame, name, folder=None):
    folder = folder or OUT
    folder.mkdir(parents=True, exist_ok=True)
    with atomic_write(folder / f"{name}.csv") as tmp:
        frame.to_csv(tmp, index=False)


def pipeline():
    return Pipeline(load_config(ROOT / "configs" / "pipeline_inria.yaml"))


def ids_of(p, split):
    return resolve_ids(split, p.splits, allow_test=split.startswith("test"))


# ------------------------------------------------------------------ tables

def tables():
    p = pipeline()
    seg = pf.json.loads((ROOT / "results" / "tables" / "inria_segmenters.json")
                        .read_text(encoding="utf-8"))
    for split, fold in (("val", 0), ("fold2", 2), ("test-seen", 0), ("test-unseen", 0)):
        p.table("nocontext", split, fold, ids_of(p, split), "inria_coarse_A", NOCONTEXT,
                seg["thumbnail_long_side"], seg["temperatures"]["A"], seg["class_weights"],
                use_context=False)


def dense3x():
    """The 3x dense model on the test splits (for the figures)."""
    p = pipeline()
    model = p.segmenter("inria_dense3x_coarse", False)
    store = _LazyStore(p.data_dir, p.store_class)
    for split in TEST_SPLITS:
        ids = ids_of(p, split)
        m = np.stack([validate_coarse(model, store, [i], p.geometry, 3072, p.device)
                      for i in ids])
        save(pd.DataFrame(m.reshape(len(ids), 4), columns=["c00", "c01", "c10", "c11"]
                          ).assign(image_id=ids), f"inria_{split}_dense3x_confusion", TEST)
        value = float(iou_metric(m.sum(0), 1))
        save(pd.DataFrame([{"model": "inria_dense3x_coarse", "building_iou": value}]),
             f"inria_{split}_dense3x", TEST)
        print(f"{split}: dense 3x {value:.2f}", flush=True)


# ------------------------------------------------------------------ allocation

class Data:
    """Tables, pooled features and context of one pipeline."""

    def __init__(self, name):
        self.ctx = pf.Context("inria")
        self.ctx.directory = ROOT / "gain_tables" / name
        self.tables, self.pooled = {}, {}
        for split in SPLITS:
            self.tables[split] = load_table(self.ctx.directory, "inria", split)
            self.pooled[split] = test_run.pooled_features(self.ctx, split,
                                                          self.tables[split][0])
        self.ctx.val, self.ctx.fold2 = self.tables["val"], self.tables["fold2"]

    def parts(self, split, a7):
        """[(tile mask, allocator)] and the scored table; split "cv" = CV on fold-2."""
        ctx, sd, k = self.ctx, a7["signal_sd"], a7["multiplier"]
        fold2, pooled2 = self.tables["fold2"], self.pooled["fold2"]
        if split == "cv":
            folds = image_folds(fold2[0], ctx.cfg["cv_folds"])
            per_image = fold2[0].assign(f=folds).groupby("image_id", sort=False)["f"].first()
            per_image = per_image.to_numpy()
            parts = []
            for f in range(ctx.cfg["cv_folds"]):
                held = folds == f
                parts.append((held, pf.Allocator(
                    ctx, subset(fold2, held), subset(fold2, ~held), pooled2[per_image == f],
                    pooled2[per_image != f], sd, k)))
            return parts, fold2
        table = self.tables[split]
        calibration = None if split == "val" else (self.tables["val"], self.pooled["val"])
        allocator = pf.Allocator(ctx, table, fold2, self.pooled[split], pooled2, sd, k,
                                 calibration)
        return [(np.ones(len(table[0]), dtype=bool), allocator)], table


def interval(d):
    d = d[~np.isnan(d)]
    p = 2 * min((d <= 0).sum() + 1, (d >= 0).sum() + 1) / (len(d) + 1)
    return {"ci_low": float(np.quantile(d, 0.025)), "ci_high": float(np.quantile(d, 0.975)),
            "p_value": float(min(p, 1.0))}


def dense2x_matrices(split):
    if split in TEST_SPLITS:
        frame = pd.read_csv(TEST / f"inria_{split}_dense2x_confusion.csv")
    else:
        frame = pd.read_csv(sb.OUT / f"dense_dense2x_{'val' if split == 'val' else 'fold2'}"
                            "_confusion.csv")
    return frame[["c00", "c01", "c10", "c11"]].to_numpy().reshape(-1, 2, 2), list(
        frame["image_id"])


def analyse():
    final = yaml.safe_load((ROOT / "results" / "final_configs" / "inria.yaml")
                           .read_text(encoding="utf-8"))
    free, with_context = Data("nocontext"), Data("inria")
    at = sorted(BUDGETS + [EQUAL])
    rows, versus, dense, nominal, curves, basics = [], [], [], [], [], []
    for split in ANALYSE:
        results = {}
        for name, data in (("context-free", free), ("context", with_context)):
            parts, table = data.parts(split, final["a7"])
            ev = data.ctx.evaluator(table)
            for method in METHODS:
                sweep = pf._sweep(table, parts, method)
                values = pf._curves(ev, sweep, at)
                results[name, method] = (values.mean(0), pf._resampled(table, ev, sweep, at, 1))
                for j, rho in enumerate(at):
                    rows.append({"split": split, "refiner": name, "method": method,
                                 "rho": round(rho, 3), "gflops": COARSE + rho * 100 * TILE,
                                 "building_iou": float(values[:, j].mean()),
                                 "sd_over_orders": float(values[:, j].std())})
                for g, target in zip(pf.GRID, sweep):
                    curves.append({"split": split, "refiner": name, "method": method,
                                   "target": float(g),
                                   "rho_realised": float(np.mean([s.mean() for s in target])),
                                   "building_iou": float(np.mean(
                                       [ev.score(s)["building_iou"] for s in target]))})
                for rho in BUDGETS:
                    made = []
                    for mask, allocator in parts:
                        made.append((mask, allocator(method, rho)))
                    made_rows = []
                    for order in range(len(made[0][1])):
                        selected = np.zeros(len(table[0]), dtype=bool)
                        for mask, selections in made:
                            selected[np.flatnonzero(mask)] = selections[order]
                        made_rows.append(pf._row(data.ctx, ev, selected, rho))
                    nominal.append({"split": split, "refiner": name, "method": method,
                                    "rho": rho, **pd.DataFrame(made_rows).mean().to_dict()})
            every = ev.score(np.ones(len(table[0]), dtype=bool))
            q90 = table[0]["entropy_q90"].to_numpy(float)
            row = ev.rows(q90, [0.2], False)[0]
            basics.append({"split": split, "refiner": name, "coarse_only": ev.coarse,
                           "refine_all": every["building_iou"],
                           "damage_rate_all_tiles": every["damage_rate"],
                           "capture_q90_at_0.2": row["gain_capture"],
                           "damage_rate_q90_at_0.2": row["damage_rate"],
                           "small_recall_refine_all": every["small_building_recall"]})
        table = with_context.parts(split, final["a7"])[1]
        for method in METHODS:
            (free_iou, free_boot), (ctx_iou, ctx_boot) = (results["context-free", method],
                                                          results["context", method])
            for j, rho in enumerate(at):
                versus.append({"split": split, "method": method, "rho": round(rho, 3),
                               "context_free": float(free_iou[j]), "context": float(ctx_iou[j]),
                               "difference": float(free_iou[j] - ctx_iou[j]),
                               **interval(free_boot[:, j] - ctx_boot[:, j])})
        matrices, order = dense2x_matrices(split)
        ids = list(dict.fromkeys(table[0]["image_id"]))
        if order != ids:
            raise AssertionError(f"{split}: image order differs from the dense run")
        n = len(ids)
        counts = np.random.default_rng(0).multinomial(n, np.full(n, 1 / n), size=10_000)
        resampled = iou_metric((counts @ matrices.reshape(n, -1)).reshape(-1, 2, 2), 1)
        value = float(iou_metric(matrices.sum(0), 1))
        j = at.index(EQUAL)
        for (refiner, method), (iou, boot) in results.items():
            dense.append({"split": split, "refiner": refiner, "method": method,
                          "gflops": DENSE2X, "pipeline_iou": float(iou[j]), "dense2x_iou": value,
                          "difference": float(iou[j] - value), **interval(boot[:, j] - resampled)})
        print("analysed", split, flush=True)
    for frame, name in ((pd.DataFrame(versus), "free_vs_context"),
                        (pd.DataFrame(dense), "vs_dense2x")):
        frame["p_holm"] = frame.groupby("split")["p_value"].transform(lambda p: holm(p))
        save(frame, name)
    save(pd.DataFrame(rows), "allocation_matched")
    save(pd.DataFrame(nominal), "allocation_nominal")
    save(pd.DataFrame(curves), "curves")
    save(pd.DataFrame(basics), "summary")
    print(pd.DataFrame(basics).round(3).to_string(index=False))


# ------------------------------------------------------------------ context diagnosis

def tile_iou(matrices):
    tp = matrices[:, 1, 1].astype(float)
    union = tp + matrices[:, 0, 1] + matrices[:, 1, 0]
    return np.where(union > 0, 100 * tp / np.maximum(union, 1), np.nan)


@torch.no_grad()
def uniform_context(p, split):
    """Per-tile confusion of refiner A when its context is uniform."""
    coarse = p.segmenter("inria_coarse_A", False)
    refiner = p.segmenter("inria_refiner_A", True)
    store = _LazyStore(p.data_dir, p.store_class)
    boxes = tile_boxes(p.geometry["image_size"], p.geometry["tile_core"])
    out = []
    with evaluating(coarse, refiner):
        for image_id in ids_of(p, split):
            label = store.labels[image_id]
            logits, _ = coarse_forward(coarse, store.thumbnail(image_id, 1024, p.device))
            probs = torch.full_like(logits, 1 / len(logits))
            for box, refined in refine_tiles(refiner, store.images[image_id], boxes, probs,
                                             p.geometry, p.device, 8):
                out.append(confusion(label_core(label, box),
                                     refined.argmax(0).cpu().numpy(), 2))
    return np.stack(out)


def diagnose():
    p = pipeline()
    bins, overall, scatter = [], [], []
    for split in ("val", "test-unseen"):
        scalars, arrays = load_table(ROOT / "gain_tables" / "inria", "inria", split)
        free_s, free = load_table(ROOT / "gain_tables" / "nocontext", "inria", split)
        if not np.array_equal(arrays["confusion_coarse"], free["confusion_coarse"]):
            raise AssertionError("the two tables disagree on the coarse prediction")
        kinds = {"coarse": arrays["confusion_coarse"], "context": arrays["confusion_refined"],
                 "uniform context": uniform_context(p, split),
                 "context-free": free["confusion_refined"]}
        coarse_iou = tile_iou(kinds["coarse"])
        groups = [("no building (truth or coarse)", np.isnan(coarse_iou))]
        edges = [0, 20, 40, 60, 80, 100.001]
        groups += [(f"{lo:.0f}-{min(hi, 100):.0f}", (coarse_iou >= lo) & (coarse_iou < hi))
                   for lo, hi in zip(edges[:-1], edges[1:])]
        for name, mask in groups + [("all tiles", np.ones(len(coarse_iou), bool))]:
            row = {"split": split, "coarse_tile_iou_bin": name, "tiles": int(mask.sum())}
            for kind, m in kinds.items():
                total = m[mask].sum(0)
                row[f"iou {kind}"] = float(tile_iou(total[None])[0])
                row[f"wrong pixels {kind}"] = int(total[0, 1] + total[1, 0])
            row["context minus context-free"] = row["iou context"] - row["iou context-free"]
            bins.append(row)
        for kind, m in kinds.items():
            overall.append({"split": split, "prediction": kind,
                            "building_iou": float(iou_metric(m.sum(0), 1))})
        frame = pd.DataFrame({"split": split, "image_id": scalars["image_id"],
                              "row": scalars["row"], "col": scalars["col"]})
        for kind, m in kinds.items():
            frame[f"iou {kind}"] = tile_iou(m)
        scatter.append(frame)
        print("diagnosed", split, flush=True)
    save(pd.DataFrame(bins), "context_by_coarse_iou")
    save(pd.DataFrame(overall), "refine_all_by_context")
    save(pd.concat(scatter, ignore_index=True), "context_tiles")
    print(pd.DataFrame(overall).round(2).to_string(index=False))
    print(pd.DataFrame(bins)[["split", "coarse_tile_iou_bin", "tiles", "iou coarse",
                              "iou context", "iou uniform context", "iou context-free"]]
          .round(2).to_string(index=False))


# ------------------------------------------------------------------ figures

def dense_values(split):
    points = [("coarse 1024", COARSE, float(pd.read_csv(
        TEST / f"inria_{split}_ranking.csv").set_index("method").loc["coarse only",
                                                                     "building_iou"]))]
    for name, file, cost in (("dense 2x", "dense2x", DENSE2X),
                             ("full resolution", "densefull", 100 * TILE),
                             ("dense 3x", "dense3x", DENSE3X)):
        points.append((name, cost, float(pd.read_csv(
            TEST / f"inria_{split}_{file}.csv")["building_iou"].iloc[0])))
    return sorted(points, key=lambda x: x[1])


def figure_cost():
    curves = pd.read_csv(OUT / "curves.csv")
    rows = []
    figure, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    for axis, split in zip(axes, TEST_SPLITS):
        for method, colour, short in (("A4 controller, image head", BLUE, "A4"),
                                      ("A2 threshold", ORANGE, "A2")):
            for refiner, style in (("context", "-"), ("context-free", "--")):
                part = curves[(curves.split == split) & (curves.method == method)
                              & (curves.refiner == refiner)].sort_values("rho_realised")
                cost = COARSE + part.rho_realised * 100 * TILE
                label = f"{short}, {refiner}"
                axis.plot(cost, part.building_iou, style, color=colour, lw=2, label=label)
                rows += [{"split": split, "series": label, "gflops": c, "building_iou": v}
                         for c, v in zip(cost, part.building_iou)]
        points = dense_values(split)
        axis.plot([c for _, c, _ in points], [v for _, _, v in points], ls="none",
                  marker="D", ms=7, mfc=INK, mec="white", label="dense models")
        for name, cost, value in points:
            axis.annotate(name, (cost, value), textcoords="offset points",
                          xytext=(-4, 8) if cost > 1000 else (7, -4), fontsize=8,
                          ha="right" if cost > 1400 else "left")
            rows.append({"split": split, "series": name, "gflops": cost, "building_iou": value})
        axis.set_title(split)
        axis.set_xlabel("GFLOPs per image")
        axis.margins(x=0.06, y=0.1)
    axes[0].set_ylabel("building IoU (%)")
    axes[1].legend(loc="lower right", fontsize=8)
    FIG.mkdir(parents=True, exist_ok=True)
    figure.savefig(FIG / "e9_iou_vs_gflops.png")
    plt.close(figure)
    save(pd.DataFrame(rows), "e9_iou_vs_gflops", FIG)


def figure_scatter():
    from matplotlib.colors import ListedColormap
    data = pd.read_csv(OUT / "context_tiles.csv")
    data = data.dropna(subset=["iou context", "iou context-free", "iou coarse"])
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    for axis, split in zip(axes, ("val", "test-unseen")):
        part = data[data.split == split]
        points = axis.scatter(part["iou context-free"], part["iou context"],
                              c=part["iou coarse"], vmin=0, vmax=100, s=8, lw=0, alpha=0.7,
                              cmap=ListedColormap(plt.get_cmap("Blues")(np.linspace(0.25, 1, 256))))
        axis.plot([0, 100], [0, 100], color=MUTED, lw=1, ls="--")
        below = float((part["iou context"] < part["iou context-free"]).mean())
        axis.set_title(f"{split}: context below context-free on {100 * below:.0f}% of tiles",
                       fontsize=10)
        axis.set_xlabel("context-free refiner, tile building IoU")
        axis.set_aspect("equal")
    axes[0].set_ylabel("context refiner, tile building IoU")
    bar = figure.colorbar(points, ax=axes, shrink=0.8)
    bar.set_label("coarse model, tile building IoU")
    figure.savefig(FIG / "e9_context_scatter.png")
    plt.close(figure)
    save(data, "e9_context_scatter", FIG)


@torch.no_grad()
def figure_example():
    p = pipeline()
    split = "test-unseen"
    _, arrays = load_table(ROOT / "gain_tables" / "inria", "inria", split)
    scalars, free = load_table(ROOT / "gain_tables" / "nocontext", "inria", split)
    ids = scalars["image_id"].to_numpy()
    per_image = []
    for image_id in dict.fromkeys(ids.tolist()):
        m = ids == image_id
        per_image.append((float(iou_metric(free["confusion_refined"][m].sum(0), 1)
                                - iou_metric(arrays["confusion_refined"][m].sum(0), 1)),
                          image_id))
    per_image = sorted(x for x in per_image if not np.isnan(x[0]))
    difference, image_id = per_image[(len(per_image) - 1) // 2]

    store = _LazyStore(p.data_dir, p.store_class)
    image, label = store.images[image_id], store.labels[image_id]
    boxes = tile_boxes(5000, 500)
    coarse = p.segmenter("inria_coarse_A", False)
    refiner = p.segmenter("inria_refiner_A", True)
    context_free = p.segmenter(NOCONTEXT, False)
    predictions = {k: np.zeros_like(label) for k in ("coarse", "context", "context-free")}
    with evaluating(coarse, refiner, context_free):
        logits, _ = coarse_forward(coarse, store.thumbnail(image_id, 1024, p.device))
        for box in boxes:
            predictions["coarse"][box[2]:box[4], box[3]:box[5]] = tile_logits(
                logits, box, p.geometry).argmax(0).cpu().numpy()
        for name, model, probs in (("context", refiner, logits.softmax(0)),
                                   ("context-free", context_free, None)):
            for box, out in refine_tiles(model, image, boxes, probs, p.geometry, p.device, 8):
                predictions[name][box[2]:box[4], box[3]:box[5]] = out.argmax(0).cpu().numpy()
    differs = (predictions["context"] != predictions["context-free"])
    blocks = differs.reshape(10, 500, 10, 500).sum((1, 3))
    sums = blocks[:-1, :-1] + blocks[1:, :-1] + blocks[:-1, 1:] + blocks[1:, 1:]
    r, c = np.unravel_index(int(sums.argmax()), sums.shape)
    window = (slice(r * 500, (r + 2) * 500), slice(c * 500, (c + 2) * 500))

    panels = [("image", None), ("coarse", predictions["coarse"]),
              ("context refiner", predictions["context"]),
              ("context-free refiner", predictions["context-free"]), ("ground truth", label)]
    figure, axes = plt.subplots(2, 5, figsize=(19, 8))
    rows = []
    valid = label != 255
    for row, region in enumerate(((slice(None), slice(None)), window)):
        base = image[region]
        step = max(base.shape[0] // 1000, 1)
        base = base[::step, ::step]
        for column, (name, mask) in enumerate(panels):
            view = base.copy()
            if mask is not None:
                flags = mask[region][::step, ::step] == 1
                view[flags] = (0.45 * view[flags] + 0.55 * np.array((244, 114, 48))).astype(
                    np.uint8)
            axis = axes[row, column]
            axis.imshow(view)
            axis.set_xticks([])
            axis.set_yticks([])
            axis.grid(False)
            if row == 0:
                axis.set_title(name)
            if mask is not None and name != "ground truth":
                truth, pred = label[region], mask[region]
                m = confusion(truth, pred, 2)
                value = float(iou_metric(m, 1))
                axis.set_xlabel(f"building IoU {value:.1f}")
                rows.append({"image_id": image_id, "region": "whole" if row == 0 else
                             f"tiles r{r}-{r + 1} c{c}-{c + 1}", "prediction": name,
                             "building_iou": value})
        if row == 0:
            axes[0, 0].add_patch(plt.Rectangle((c * 500 / step, r * 500 / step), 1000 / step,
                                               1000 / step, fill=False, ec="#6a4ce2", lw=2))
    axes[0, 0].set_ylabel(image_id)
    axes[1, 0].set_ylabel("zoom (box above)")
    figure.savefig(FIG / "e9_example_unseen.png")
    plt.close(figure)
    save(pd.DataFrame(rows), "e9_example_unseen", FIG)
    print("example:", image_id, "difference", round(difference, 2))


def figures():
    figure_cost()
    figure_scatter()
    figure_example()
    print("figures written")


STEPS = {"tables": tables, "dense3x": dense3x, "analyse": analyse, "diagnose": diagnose,
         "figures": figures}


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("steps", nargs="+", choices=list(STEPS))
    chosen = parser.parse_args().steps
    for step in chosen:
        started, commit = datetime.now().isoformat(timespec="seconds"), git_commit()
        print("=== e9", step, flush=True)
        STEPS[step]()
        log_run(run_id=f"e9_{step}", phase="E9", dataset="inria", git_commit=commit, seed=0,
                config_path="results/final_configs/inria.yaml", start_time=started,
                end_time=datetime.now().isoformat(timespec="seconds"), status="complete")


if __name__ == "__main__":
    main()
