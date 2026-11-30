"""Second freeze, designed after the first test run: the single SB-CF test run.

    python scripts/sbcf_test.py --dry-run     # val stands in for test; no test image read
    python scripts/sbcf_test.py --run         # once, after results/final_configs/inria_sbcf.yaml
    python scripts/sbcf_test.py --figures     # curves figure from the saved CSVs
Settings come from results/final_configs/inria_sbcf.yaml.
"""
import argparse
import subprocess
from datetime import datetime

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

import e9
import prefreeze as pf
import sbcf_alloc as sb
from gainnet.budget.matched import bootstrap_curves
from gainnet.evaluation.statistics import holm, iou_metric
from gainnet.sim.simulator import select_top_k
from gainnet.tables.builder import file_hash
from gainnet.tables.schema import load_table
from gainnet.utils import ROOT, atomic_write, git_commit, log_run, set_seed

FINAL = ROOT / "results" / "final_configs" / "inria_sbcf.yaml"
TEST_SPLITS = ["test-unseen", "test-seen"]
SECONDARY = [551.8, 684.0, 816.1]
RED, GREEN, BLUE, GREY = "#B3261E", "#5DAA3A", "#1E5AA8", "#7A7A7A"
FIG = ROOT / "results" / "figures"


def final():
    cfg = yaml.safe_load(FINAL.read_text(encoding="utf-8"))
    for run_id, expected in cfg["checkpoints"].items():
        if file_hash(ROOT / "checkpoints" / run_id / "best.pt") != expected:
            raise SystemExit(f"{run_id} differs from the frozen configuration")
    return cfg


def interval(point, boot):
    if np.isnan(point):         # a curve ends before this cost: nothing is compared
        return {"difference": np.nan, "ci_low": np.nan, "ci_high": np.nan, "p_value": np.nan,
                "resamples_used": 0}
    boot = boot[~np.isnan(boot)]
    p = 2 * min((boot <= 0).sum() + 1, (boot >= 0).sum() + 1) / (len(boot) + 1)
    return {"difference": float(point), "ci_low": float(np.quantile(boot, 0.025)),
            "ci_high": float(np.quantile(boot, 0.975)), "p_value": float(min(p, 1.0)),
            "resamples_used": len(boot)}


def pipeline_curve(table, swept, costs, first_stage, extra, tile):
    """(point IoU at costs, resampled (R, costs)) of one allocation sweep."""
    ev = sb.evaluator(table)
    points = [(first_stage + extra + tile * sb.TILES * np.array([s.mean() for s in
               [target[o] for target in swept]]),
               np.array([ev.score(target[o])["building_iou"] for target in swept]))
              for o in range(len(swept[0]))]
    rho_at = (np.asarray(costs) - first_stage - extra) / (sb.TILES * tile)
    boot = 0
    for order in range(len(swept[0])):
        made = [sb.per_image(table, target[order]) for target in swept]
        boot = boot + bootstrap_curves(np.stack([m for m, _ in made]),
                                       np.stack([n for _, n in made]), sb.TILES, rho_at, 1)
    return sb.at_costs(points, np.asarray(costs)), boot / len(swept[0]), points


def dense_resampled(matrices, n_resamples=10_000):
    n = len(matrices)
    counts = np.random.default_rng(0).multinomial(n, np.full(n, 1 / n), size=n_resamples)
    return iou_metric((counts @ matrices.reshape(n, -1)).reshape(-1, 2, 2), 1)


def random_curve(table, draws=20):
    """Random tiles, fixed number per image: curve over k and the per-image matrices."""
    rng = np.random.default_rng(0)
    ids = table[0]["image_id"].to_numpy()
    ks = np.arange(0, 101, 2)
    values, per_draw = np.zeros(len(ks)), []
    ev = sb.evaluator(table)
    for _ in range(draws):
        scores = rng.random(len(ids))
        selections = [select_top_k(ids, scores, int(k)) for k in ks]
        values += [ev.score(s)["building_iou"] for s in selections]
        per_draw.append(selections)
    return sb.BASE + sb.TILE * ks, values / draws, per_draw


def score_split(split, cfg, splits, out):
    score, method = cfg["score"], cfg["allocation"]
    report = cfg["reported_gflops"]
    costs = sorted([report, *SECONDARY])
    table = splits.table(split)
    ids = list(dict.fromkeys(table[0]["image_id"]))
    frontier = sb.Frontier(split, table)
    curves = []

    swept = sb.sweep(splits.parts(split, score), method)
    sbcf, sbcf_boot, points = pipeline_curve(table, swept, costs, sb.BASE, sb.EXTRA[score],
                                             sb.TILE)
    grid = sb.COST_GRID
    curves.append(pd.DataFrame({"series": "SB-CF", "gflops": grid,
                                "building_iou": sb.at_costs(points, grid)}))

    rivals = {}     # name -> (IoU at costs, resampled (R, costs), gflops at costs)
    rivals["dense frontier (matched cost)"] = (frontier(costs), frontier.resampled(costs),
                                               costs)
    for name, key in (("dense 2x", "dense2x"), ("full resolution, context-free", "full"),
                      ("dense 3x", "dense3x"), ("coarse 1024", "coarse1024")):
        boot = dense_resampled(frontier.matrices[key])
        rivals[name] = (np.full(len(costs), frontier.iou[key]),
                        np.repeat(boot[:, None], len(costs), 1),
                        np.full(len(costs), sb.DENSE[key]))
        curves.append(pd.DataFrame({"series": name, "gflops": [sb.DENSE[key]],
                                    "building_iou": [frontier.iou[key]]}))

    first = yaml.safe_load((ROOT / "results" / "final_configs" / "inria.yaml")
                           .read_text(encoding="utf-8"))
    for label, folder in (("first-freeze pipeline (context)", "inria"),
                          ("context-free pipeline (E9)", "nocontext")):
        data = e9.Data.__new__(e9.Data)
        data.ctx = pf.Context("inria")
        data.ctx.directory = ROOT / "gain_tables" / folder
        data.tables, data.pooled = {}, {}
        for name in {"val", "fold2", split}:
            data.tables[name] = load_table(data.ctx.directory, "inria", name)
            data.pooled[name] = e9.test_run.pooled_features(data.ctx, name,
                                                            data.tables[name][0])
        data.ctx.val, data.ctx.fold2 = data.tables["val"], data.tables["fold2"]
        parts, other = data.parts(split, first["a7"])
        if list(dict.fromkeys(other[0]["image_id"])) != ids:
            raise AssertionError(f"{split}: image order differs in {folder}")
        for short, allocation in (("A4", "A4 controller, image head"), ("A2", "A2 threshold")):
            values, boot, pts = pipeline_curve(other, pf._sweep(other, parts, allocation), costs,
                                               sb.THUMB, 0.0, sb.TILE)
            rivals[f"{label}, {short}"] = (values, boot, costs)
            top = min(c[-1] for c, _ in pts)
            xs = grid[grid <= top]
            curves.append(pd.DataFrame({"series": f"{label}, {short}", "gflops": xs,
                                        "building_iou": sb.at_costs(pts, xs)}))

    xs, ys, draws = random_curve(table)
    n = len(ids)
    boot = 0
    for selections in draws:
        made = [sb.per_image(table, s) for s in selections]
        boot = boot + bootstrap_curves(np.stack([m for m, _ in made]),
                                       np.stack([k for _, k in made]), sb.TILES,
                                       (np.asarray(costs) - sb.BASE) / (sb.TILES * sb.TILE), 1)
    rivals["random tiles (reference)"] = (np.interp(costs, xs, ys), boot / len(draws), costs)
    curves.append(pd.DataFrame({"series": "random tiles (reference)", "gflops": xs,
                                "building_iou": ys}))

    rows = []
    for j, cost in enumerate(costs):
        for name, (values, resampled, rival_cost) in rivals.items():
            rows.append({"split": split, "gflops": cost, "reported_point": cost == report,
                         "images": n, "sbcf_iou": float(sbcf[j]), "other": name,
                         "other_gflops": float(rival_cost[j]), "other_iou": float(values[j]),
                         **interval(sbcf[j] - values[j], sbcf_boot[:, j] - resampled[:, j])})
    frame = pd.DataFrame(rows)
    frame["p_holm"] = np.nan
    for _, index in frame[frame.p_value.notna()].groupby("gflops").groups.items():
        frame.loc[index, "p_holm"] = holm(frame.loc[index, "p_value"])
    frame.to_csv(out / f"inria_{split}_sbcf_vs.csv", index=False)
    pd.concat(curves).to_csv(out / f"inria_{split}_sbcf_curves.csv", index=False)

    # operating point of the figure and timing: target nearest the reported cost
    rho = cfg["operating_target"]
    parts = splits.parts(split, score)
    selections = sb.select(parts, method, rho)
    ev = sb.evaluator(table)
    scores = [ev.score(s) for s in selections]
    operating = {"split": split, "target": rho,
                 "rho_realised": float(np.mean([s.mean() for s in selections])),
                 "building_iou": float(np.mean([s["building_iou"] for s in scores])),
                 "tile_damage_rate": float(np.mean([s["damage_rate"] for s in scores])),
                 "small_building_recall": float(np.mean([s["small_building_recall"]
                                                         for s in scores]))}
    operating["gflops"] = float(sb.cost_of(operating["rho_realised"], score))
    pd.DataFrame([operating]).to_csv(out / f"inria_{split}_sbcf_operating.csv", index=False)
    city = table[0]["city"].to_numpy()
    rows = []
    for name in sorted(set(city)):
        mask = city == name
        part = (table[0][mask].reset_index(drop=True), {k: v[mask] for k, v in table[1].items()})
        e = sb.evaluator(part)
        rows.append({"split": split, "city": name,
                     "dense2x_iou": e.score(np.zeros(mask.sum(), bool))["building_iou"],
                     "sbcf_iou": float(np.mean([e.score(s[mask])["building_iou"]
                                                for s in selections])),
                     "every_tile_iou": e.score(np.ones(mask.sum(), bool))["building_iou"],
                     "share_refined": float(np.mean([s[mask].mean() for s in selections]))})
    pd.DataFrame(rows).to_csv(out / f"inria_{split}_sbcf_by_city.csv", index=False)
    print(frame[frame.reported_point].drop(columns=["split", "reported_point"])
          .round(3).to_string(index=False))
    print(pd.DataFrame([operating]).round(3).to_string(index=False))
    print(pd.DataFrame(rows).round(2).to_string(index=False))


def figures(out, splits_list):
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "savefig.dpi": 180})
    cfg = yaml.safe_load(FINAL.read_text(encoding="utf-8"))
    for split in splits_list:
        curves = pd.read_csv(out / f"inria_{split}_sbcf_curves.csv")
        curves.to_csv(FIG / f"second_freeze_{split}.csv", index=False)
        fig, ax = plt.subplots(figsize=(8.5, 5.2))
        dense = curves[curves.series.isin(["coarse 1024", "dense 2x",
                                           "full resolution, context-free", "dense 3x"])]
        dense = dense.sort_values("gflops")
        hull = sb.hull([(r.gflops, r.building_iou, r.series) for r in dense.itertuples()])
        ax.plot([h[0] for h in hull], [h[1] for h in hull], color=BLUE, lw=1.4)
        ax.plot(dense.gflops, dense.building_iou, "o", color=BLUE, ms=5)
        offsets = {"dense 2x": (6, -11, "left"), "full resolution, context-free": (-4, 7, "right"),
                   "dense 3x": (0, -14, "center")}
        for r in dense.itertuples():
            if r.series in offsets:
                dx, dy, ha = offsets[r.series]
                ax.annotate(r.series.replace("resolution", "res"), (r.gflops, r.building_iou),
                            textcoords="offset points", xytext=(dx, dy), ha=ha, color=BLUE)
        styles = [("SB-CF", RED, "-", 2.2, "SB-CF (second freeze)", (4, 2)),
                  ("context-free pipeline (E9), A2", GREEN, "-", 1.8,
                   "coarse 1024 + context-free refiner, A2", (-165, -9)),
                  ("context-free pipeline (E9), A4", GREEN, "-.", 1.3,
                   "coarse 1024 + context-free refiner, A4", (4, -4)),
                  ("first-freeze pipeline (context), A4", GREY, "-", 1.2,
                   "first-freeze pipeline (context), A4", (4, -4)),
                  ("random tiles (reference)", GREY, "--", 1.0, "SB-CF, random tiles", (4, -6))]
        shown = curves[(curves.gflops >= 370) & (curves.gflops <= 1350)]
        for series, colour, line, width, label, offset in styles:
            c = shown[shown.series == series].dropna()
            if c.empty:
                continue
            ax.plot(c.gflops, c.building_iou, color=colour, ls=line, lw=width)
            ax.annotate(label, (c.gflops.iloc[-1], c.building_iou.iloc[-1]),
                        textcoords="offset points", xytext=offset, color=colour, va="center")
        ax.axvline(cfg["reported_gflops"], color=GREY, lw=0.6, ls=":")
        values = pd.concat([shown.building_iou, dense[dense.gflops > 300].building_iou])
        ax.set_ylim(values.min() - 1, values.max() + 1)
        ax.set_xlim(300, 1750)
        ax.set_xlabel("GFLOPs per Inria image (dotted line: reported cost point)")
        ax.set_ylabel("building IoU (%)")
        ax.set_title(f"{split}: second freeze, designed after the first test run", fontsize=9)
        fig.tight_layout()
        fig.savefig(FIG / f"second_freeze_{split}.png")
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--figures", action="store_true")
    args = parser.parse_args()
    set_seed(0)
    cfg = final()
    started, commit = datetime.now().isoformat(timespec="seconds"), git_commit()
    out = ROOT / "results" / ("tmp/sbcf_dryrun" if args.dry_run else "test_second_freeze")
    out.mkdir(parents=True, exist_ok=True)
    if args.figures:
        figures(out, ["val"] if args.dry_run else TEST_SPLITS)
        return
    if args.dry_run == args.run:
        raise SystemExit("give exactly one of --dry-run or --run")
    if args.run:
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "gainnet", "scripts", "src",
                                "configs", "splits", "results/final_configs"], cwd=ROOT,
                               capture_output=True, text=True, check=True).stdout.strip()
        if dirty:
            raise SystemExit(f"commit the frozen files first:\n{dirty}")
        if list(out.glob("*.csv")):
            raise SystemExit("second-freeze test results exist: the test run happens once")
        splits, names = sb.Splits(allow_test=True), TEST_SPLITS
    else:
        splits, names = sb.Splits(), ["val"]
    for split in names:
        print("=====", split, flush=True)
        score_split(split, cfg, splits, out)
    if args.run:
        log_run(run_id="sbcf_test", phase="second_freeze_test", dataset="inria",
                git_commit=commit, seed=0, config_path="results/final_configs/inria_sbcf.yaml",
                start_time=started, end_time=datetime.now().isoformat(timespec="seconds"),
                status="complete")


if __name__ == "__main__":
    main()
