"""Inria figures (definitions: docs/deviations.md), each PNG with the CSV of its data.

    python scripts/figures.py a b c d e
Run only after the test run. Nothing here chooses a setting.
"""
import argparse
from datetime import datetime

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

import prefreeze as pf
import test_run
from gainnet.data.images import resolve_ids
from gainnet.data.tiling import tile_boxes
from gainnet.evaluation.segment import coarse_forward, evaluating, refine_tiles, tile_logits
from gainnet.evaluation.statistics import iou_metric
from gainnet.pipeline import _LazyStore
from gainnet.tables.builder import building_counts
from gainnet.tables.schema import load_table
from gainnet.utils import ROOT, atomic_write, git_commit, log_run

OUT = ROOT / "results" / "figures"
TEST = ROOT / "results" / "test"
STRONG = ROOT / "results" / "strong_base"
A2, A4 = "A2 threshold", "A4 controller, image head"
CURVES = {A4: ("#257de0", "A4 (proposed)"), A2: ("#f47230", "A2 threshold"),
          "A1 fixed": ("#00b894", "A1 fixed"),
          "A6 oracle allocation": ("#6a4ce2", "A6 oracle allocation")}
SIZES = ["< 100 px", "100-399 px", "400-1599 px", ">= 1600 px"]
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
TILE = 13.2171776
SPLITS = ["val", "test-unseen"]

plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": GRID,
                     "axes.grid": True, "grid.color": GRID, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False,
                     "savefig.dpi": 180, "savefig.bbox": "tight"})


def save(figure, frame, name):
    OUT.mkdir(parents=True, exist_ok=True)
    figure.savefig(OUT / f"{name}.png")
    plt.close(figure)
    with atomic_write(OUT / f"{name}.csv") as tmp:
        frame.to_csv(tmp, index=False)
    print("wrote", name, flush=True)


class Split:
    """Table, allocator and evaluator of one split, set up exactly as it was scored."""

    def __init__(self, name):
        self.name = name
        self.run = test_run.Run("inria", name == "val")
        ctx = self.run.ctx
        if name == "val":
            self.table, pooled = ctx.val, ctx.pooled("val")
        else:
            self.table = load_table(ctx.directory, "inria", name)
            pooled = test_run.pooled_features(ctx, name, self.table[0])
        self.allocator = self.run.allocator(self.table, pooled)
        self.ev = ctx.evaluator(self.table)


def dense_points(split):
    rows = [("coarse 1024", 43.977, None)]
    if split == "val":
        points = pd.read_csv(STRONG / "dense_points.csv")
        points = points[points.split == "val"]
        names = {"dense 2x (2048)": "dense 2x", "dense 3x (3072)": "dense 3x",
                 "full resolution, context-free": "full resolution"}
        for r in points.itertuples():
            if r.model in names:
                rows.append((names[r.model], r.gflops, r.building_iou))
    else:
        for name, file, cost in (("dense 2x", "dense2x", 375.624),
                                 ("full resolution", "densefull", 100 * TILE)):
            rows.append((name, cost, float(pd.read_csv(
                TEST / f"inria_{split}_{file}.csv")["building_iou"].iloc[0])))
        extra = STRONG / f"test_{split}_dense3x.csv"
        if extra.exists():
            rows.append(("dense 3x", 1594.1,
                         float(pd.read_csv(extra)["building_iou"].iloc[0])))
    return rows


def figure_a(splits):
    rows = []
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=False)
    for axis, name in zip(axes, SPLITS):
        s = splits[name]
        parts = [(np.ones(len(s.table[0]), dtype=bool), s.allocator)]
        coarse = s.ev.coarse
        for method, (colour, label) in CURVES.items():
            sweep = pf._sweep(s.table, parts, method)
            rho = np.array([[t[o].mean() for t in sweep] for o in range(len(sweep[0]))]).mean(0)
            iou = np.array([[s.ev.score(t[o])["building_iou"] for t in sweep]
                            for o in range(len(sweep[0]))]).mean(0)
            cost = 43.977 + rho * 100 * TILE
            order = np.argsort(cost)
            axis.plot(cost[order], iou[order], color=colour, lw=2, label=label)
            rows += [{"split": name, "series": label, "rho": r, "gflops": c, "building_iou": v}
                     for r, c, v in zip(rho, cost, iou)]
        curves = STRONG / ("curves.csv" if name == "val" else "test_curves.csv")
        if curves.exists():
            frame = pd.read_csv(curves)
            frame = frame[(frame.split == name) & (frame.method == A4)].sort_values("gflops")
            axis.plot(frame.gflops, frame.building_iou, color="#ec4647", lw=2,
                      label="strong base (A4)")
            rows += [{"split": name, "series": "strong base (A4)", "rho": r.rho_realised,
                      "gflops": r.gflops, "building_iou": r.building_iou}
                     for r in frame.itertuples()]
        points = [(n, c, coarse if v is None else v) for n, c, v in dense_points(name)]
        line = sorted(points, key=lambda p: p[1])
        axis.plot([p[1] for p in line], [p[2] for p in line], color=MUTED, lw=1, ls="--",
                  marker="D", ms=7, mfc=INK, mec="white", label="dense models")
        for label, cost, value in points:
            axis.annotate(label, (cost, value), textcoords="offset points", xytext=(6, -11),
                          fontsize=8, color=INK)
            rows.append({"split": name, "series": label, "rho": np.nan, "gflops": cost,
                         "building_iou": value})
        axis.set_title(name)
        axis.set_xlabel("GFLOPs per image")
    axes[0].set_ylabel("building IoU (%)")
    axes[1].legend(loc="lower right", fontsize=8)
    axes[0].legend(loc="lower right", fontsize=8)    # val also has strong base
    save(figure, pd.DataFrame(rows), "a_iou_vs_gflops")


def examples(s):
    """Per unseen city: the lower-median image by refine-all minus coarse IoU."""
    scalars, arrays = s.table
    ids = scalars["image_id"].to_numpy()
    rows = []
    for image_id in dict.fromkeys(ids.tolist()):
        m = ids == image_id
        coarse = iou_metric(arrays["confusion_coarse"][m].sum(0), 1)
        refined = iou_metric(arrays["confusion_refined"][m].sum(0), 1)
        rows.append({"image_id": image_id, "city": scalars["city"][m].iloc[0],
                     "gain": float(refined - coarse)})
    frame = pd.DataFrame(rows).dropna()
    chosen = []
    for _, group in frame.groupby("city", sort=True):
        ordered = group.sort_values(["gain", "image_id"], kind="stable")
        chosen.append(ordered.iloc[(len(ordered) - 1) // 2]["image_id"])
    return chosen


def figure_b(splits):
    s = splits["test-unseen"]
    p = s.run.pipeline
    chosen = examples(s)
    picks = {m: s.allocator(m, 0.2)[0] for m in (A2, A4)}
    ids = s.table[0]["image_id"].to_numpy()
    store = _LazyStore(p.data_dir, p.store_class)
    coarse = p.segmenter("inria_coarse_A", False)
    refiner = p.segmenter("inria_refiner_A", True)
    geometry, boxes = p.geometry, tile_boxes(5000, 500)
    titles = ["image", "lost detail (darker = more)", "A2 tiles", "A4 tiles",
              "coarse errors", "pipeline (A4) errors", "refine-all errors"]
    figure, axes = plt.subplots(len(chosen), 7, figsize=(21, 3.4 * len(chosen)))
    rows = []
    for line, image_id in enumerate(chosen):
        image = store.images[image_id]
        label = store.labels[image_id]
        small = np.asarray(Image.fromarray(image).resize((1000, 1000), Image.BILINEAR))
        m = ids == image_id
        energy = s.table[1]["residual_energy"][m].reshape(10, 10, 16, 16)
        energy = energy.transpose(0, 2, 1, 3).reshape(160, 160)
        with evaluating(coarse, refiner):
            logits, _ = coarse_forward(coarse, store.thumbnail(image_id, 1024, p.device))
            before = np.zeros_like(label)
            after = np.zeros_like(label)
            for box in boxes:
                before[box[2]:box[4], box[3]:box[5]] = tile_logits(
                    logits, box, geometry).argmax(0).cpu().numpy()
            for box, out in refine_tiles(refiner, image, boxes, logits.softmax(0), geometry,
                                         p.device, 8):
                after[box[2]:box[4], box[3]:box[5]] = out.argmax(0).cpu().numpy()
        selected = {k: v[m].reshape(10, 10) for k, v in picks.items()}
        mixed = np.where(np.kron(selected[A4], np.ones((500, 500), bool)), after, before)
        for column, axis in enumerate(axes[line]):
            axis.set_xticks([])
            axis.set_yticks([])
            axis.grid(False)
            if line == 0:
                axis.set_title(titles[column], fontsize=11)
        axes[line, 0].imshow(small)
        axes[line, 0].set_ylabel(image_id)
        axes[line, 1].imshow(np.log10(energy + 1e-7), cmap="Blues")
        for column, method in ((2, A2), (3, A4)):
            axes[line, column].imshow(small)
            for r, c in zip(*np.nonzero(selected[method])):
                axes[line, column].add_patch(plt.Rectangle(
                    (c * 100, r * 100), 100, 100, fill=True, fc="#f2a60040", ec="#f2a600",
                    lw=1.2))
            axes[line, column].set_xlabel(f"{int(selected[method].sum())} of 100 tiles")
        grey = np.repeat((small.mean(2, keepdims=True) * 0.55 + 90).astype(np.uint8), 3, 2)
        for column, (name, pred) in enumerate(
                (("coarse", before), ("pipeline A4", mixed), ("refine all", after)), start=4):
            valid = label != 255
            missed = (label == 1) & (pred == 0) & valid
            false = (label == 0) & (pred == 1) & valid
            view = grey.copy()
            for flags, colour in ((missed, (244, 114, 48)), (false, (37, 125, 224))):
                pooled = flags.reshape(1000, 5, 1000, 5).mean((1, 3)) > 0.3
                view[pooled] = colour
            axes[line, column].imshow(view)
            iou = ((label == 1) & (pred == 1) & valid).sum() / max(
                (((label == 1) | (pred == 1)) & valid).sum(), 1)
            axes[line, column].set_xlabel(f"building IoU {100 * iou:.1f}")
            rows.append({"image_id": image_id, "prediction": name, "building_iou": 100 * iou,
                         "missed_pixels": int(missed.sum()), "false_pixels": int(false.sum()),
                         "tiles_A2": int(selected[A2].sum()),
                         "tiles_A4": int(selected[A4].sum()),
                         "A2_tiles": " ".join(map(str, np.flatnonzero(selected[A2].ravel()))),
                         "A4_tiles": " ".join(map(str, np.flatnonzero(selected[A4].ravel())))})
    figure.text(0.5, 0.005, "error maps: orange = missed building, blue = false building",
                ha="center", color=INK)
    save(figure, pd.DataFrame(rows), "b_examples_unseen")


def figure_c(splits):
    s = splits["test-unseen"]
    p = s.run.pipeline
    arrays = s.table[1]
    total = arrays["buildings_total"]
    dense = p.segmenter("inria_dense2x_coarse", False)
    store = _LazyStore(p.data_dir, p.store_class)
    boxes = tile_boxes(5000, 500)
    found_dense = np.zeros(4)
    total_dense = np.zeros(4)
    with evaluating(dense):
        for image_id in resolve_ids("test-unseen", p.splits, allow_test=True):
            logits, _ = coarse_forward(dense, store.thumbnail(image_id, 2048, p.device))
            preds = [tile_logits(logits, b, p.geometry).argmax(0).cpu().numpy().astype(np.uint8)
                     for b in boxes]
            t, found = building_counts(store.labels[image_id], boxes, {"dense": preds})
            total_dense += t.sum(0)
            found_dense += found["dense"].sum(0)
    if not np.array_equal(total_dense, total.sum(0)):
        raise AssertionError("building counts differ from the table")
    chosen = s.allocator(A4, 0.2)
    pipeline_found = np.mean([np.where(sel[:, None], arrays["buildings_refined"],
                                       arrays["buildings_coarse"]).sum(0) for sel in chosen], 0)
    series = [("coarse 1024", arrays["buildings_coarse"].sum(0), "#00b894"),
              ("dense 2x", found_dense, "#6a4ce2"),
              ("pipeline A4, rho 0.2", pipeline_found, "#257de0"),
              ("refine all", arrays["buildings_refined"].sum(0), "#f47230")]
    figure, axis = plt.subplots(figsize=(8.5, 4.2))
    x = np.arange(4)
    rows = []
    for k, (name, found, colour) in enumerate(series):
        recall = 100 * found / np.maximum(total.sum(0), 1)
        axis.bar(x + (k - 1.5) * 0.2, recall, 0.18, color=colour, label=name)
        for xi, value in zip(x + (k - 1.5) * 0.2, recall):
            axis.annotate(f"{value:.0f}", (xi, value), ha="center", va="bottom", fontsize=7)
        rows += [{"size": SIZES[i], "method": name, "recall_pct": float(recall[i]),
                  "buildings": int(total.sum(0)[i])} for i in range(4)]
    axis.set_xticks(x, [f"{n}\n(n={int(c)})" for n, c in zip(SIZES, total.sum(0))])
    axis.set_ylabel("buildings detected (%)")
    axis.set_title("test-unseen: recall by building size")
    axis.grid(axis="x", visible=False)
    axis.legend(ncol=2, fontsize=8, loc="upper left")
    axis.set_ylim(0, 100)
    save(figure, pd.DataFrame(rows), "c_recall_by_size")


def figure_d(splits):
    s = splits["test-unseen"]
    city = s.table[0]["city"].to_numpy()
    targets = np.round(np.arange(0.05, 0.501, 0.05), 2)
    rows = []
    for method in (A2, A4):
        for rho in targets:
            selections = s.allocator(method, float(rho))
            for name in [*sorted(set(city)), "both"]:
                m = np.ones(len(city), bool) if name == "both" else city == name
                values = [sel[m].mean() for sel in selections]
                rows.append({"method": method, "city": name, "target": rho,
                             "rho_realised": float(np.mean(values)),
                             "sd_over_orders": float(np.std(values))})
    frame = pd.DataFrame(rows)
    names = [*sorted(set(city)), "both"]
    figure, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
    for axis, name in zip(axes, names):
        axis.plot([0, 0.5], [0, 0.5], color=MUTED, lw=1, ls="--", label="on target")
        for method in (A4, A2):
            part = frame[(frame.method == method) & (frame.city == name)]
            colour, label = CURVES[method]
            axis.plot(part.target, part.rho_realised, color=colour, lw=2, marker="o", ms=5,
                      label=label)
        axis.set_title(name)
        axis.set_xlabel("target share of tiles")
    axes[0].set_ylabel("realised share of tiles")
    axes[0].legend(fontsize=8)
    save(figure, frame, "d_budget_adherence_unseen")


def figure_e(splits):
    figure, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    rows = []
    for axis, name in zip(axes, SPLITS):
        scalars = splits[name].table[0]
        x, y = scalars["entropy_q90"].to_numpy(), scalars["gain"].to_numpy()
        axis.scatter(x, y, s=6, color="#257de0", alpha=0.35, lw=0)
        axis.axhline(0, color=MUTED, lw=1)
        r = pd.Series(x).corr(pd.Series(y))
        axis.set_title(f"{name}: r = {r:.2f}")
        axis.set_xlabel("entropy q90 of the tile")
        rows += [{"split": name, "image_id": i, "entropy_q90": a, "gain": b}
                 for i, a, b in zip(scalars["image_id"], x, y)]
    axes[0].set_ylabel("gain from refining the tile")
    save(figure, pd.DataFrame(rows), "e_entropy_vs_gain")

    frames = [pd.read_csv(ROOT / "results" / "tables" / "inria_e12.csv", dtype={"level": str}),
              pd.read_csv(TEST / "inria_test-unseen_e12.csv", dtype={"level": str})]
    data = pd.concat([f[f.split == n] for f, n in zip(frames, SPLITS)], ignore_index=True)
    factors = list(dict.fromkeys(data.factor))
    selectors = list(dict.fromkeys(data.selector))[:4]
    colours = ["#257de0", "#f47230", "#00b894", "#6a4ce2"]
    figure, axes = plt.subplots(2, len(factors), figsize=(4 * len(factors), 6.4), sharey=True,
                                squeeze=False)
    for row, name in enumerate(SPLITS):
        for column, factor in enumerate(factors):
            axis = axes[row, column]
            part = data[(data.split == name) & (data.factor == factor)]
            levels = list(dict.fromkeys(part.level))
            for colour, selector in zip(colours, selectors):
                line = part[part.selector == selector].set_index("level").reindex(levels)
                axis.plot(range(len(levels)), line.capture, color=colour, lw=2, marker="o",
                          ms=4, label=selector)
            axis.set_xticks(range(len(levels)), levels, fontsize=7, rotation=45)
            axis.set_title(f"{name}: {factor}", fontsize=9)
        axes[row, 0].set_ylabel("oracle-gain capture")
    axes[0, 0].legend(fontsize=7)
    figure.tight_layout()
    save(figure, data, "e_e12_curves")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("figures", nargs="+", choices=list("abcde"))
    chosen = parser.parse_args().figures
    started, commit = datetime.now().isoformat(timespec="seconds"), git_commit()
    splits = {name: Split(name) for name in SPLITS}
    for letter in chosen:
        {"a": figure_a, "b": figure_b, "c": figure_c, "d": figure_d, "e": figure_e}[letter](splits)
    log_run(run_id="figures_" + "".join(chosen), phase="figures", dataset="inria",
            git_commit=commit, seed=0, config_path="results/final_configs/inria.yaml",
            start_time=started, end_time=datetime.now().isoformat(timespec="seconds"),
            status="complete")


if __name__ == "__main__":
    main()
