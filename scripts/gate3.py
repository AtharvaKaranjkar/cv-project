"""Gate 3 decision on val and fold-2 CV (docs/gates.md). No test table is read.

    python scripts/gate3.py
"""
from datetime import datetime

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import sbcf_alloc as sb
from gainnet.budget.matched import bootstrap_curves
from gainnet.evaluation.gates import append_gate
from gainnet.selector.train import subset
from gainnet.sim.simulator import select_top_k
from gainnet.utils import ROOT, git_commit, log_run, set_seed

RED, GREEN, BLUE = "#B3261E", "#5DAA3A", "#1E5AA8"
SPLITS = ["val", "cv"]


def loco(splits):
    """Mean |realised - 0.2| when everything is calibrated on two of the three cities."""
    table = (pd.concat([splits.fold2[0], splits.val[0]], ignore_index=True),
             {k: np.concatenate([splits.fold2[1][k], splits.val[1][k]])
              for k in splits.fold2[1]})
    pooled = np.concatenate([splits.fold2_pooled, splits.val_pooled])
    image_city = table[0].groupby("image_id", sort=False)["city"].first().to_numpy()
    rows = []
    for score in sb.SCORES:
        for held in sorted(set(image_city)):
            run = table[0]["city"].to_numpy() == held
            a = sb.allocator(score, subset(table, run), pooled[image_city == held],
                             subset(table, ~run), pooled[image_city != held])
            for method in sb.ALLOCATIONS:
                for order, selected in enumerate(a(method, 0.2)):
                    rows.append({"score": score, "allocation": method, "held_out_city": held,
                                 "order": order, "rho_realised": float(selected.mean()),
                                 "abs_deviation": abs(float(selected.mean()) - 0.2)})
    return pd.DataFrame(rows)


def random_reference(table, draws=20):
    ev = sb.evaluator(table)
    rng = np.random.default_rng(0)
    ks = np.arange(0, 101, 2)
    values = np.zeros(len(ks))
    for _ in range(draws):
        scores = rng.random(len(table[0]))
        values += [ev.score(select_top_k(ev.ids, scores, int(k)))["building_iou"] for k in ks]
    return sb.cost_of(ks / 100, "b"), values / draws


def figure(frontiers, curves, chosen, reference, path):
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "savefig.dpi": 180})
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for ax, split in zip(axes, SPLITS):
        front = frontiers[split]
        xs = np.linspace(44, 1594, 600)
        ax.plot(xs, front(xs), color=BLUE, lw=1.4)
        names = {"coarse1024": "coarse 1024", "dense2x": "dense 2x", "full": "full res, ctx-free",
                 "dense3x": "dense 3x"}
        for name, cost in sb.DENSE.items():
            ax.plot(cost, front.iou[name], "o", color=BLUE, ms=5)
            ax.annotate(names[name], (cost, front.iou[name]), textcoords="offset points",
                        xytext=(-4, -12) if name != "dense2x" else (6, -10), color=BLUE,
                        ha="right" if name in ("full", "dense3x") else "left")
        points = curves[split, chosen]
        grid = np.linspace(max(c[0] for c, _ in points), min(c[-1] for c, _ in points), 400)
        values = sb.at_costs(points, grid)
        ax.plot(grid, values, color=RED, lw=2)
        i = len(grid) // 3
        ax.annotate(f"SB-CF ({chosen[0]}, {chosen[1].split()[0]})", (grid[i], values[i]),
                    textcoords="offset points", xytext=(-70, 10), color=RED)
        x, y = reference[split]
        ax.plot(x, y, color=GREEN, lw=1.2, ls="--")
        ax.annotate("random tiles", (x[25], y[25]), textcoords="offset points", xytext=(4, -12),
                    color=GREEN)
        ax.set_xlim(300, 1750)
        low = front.iou["dense2x"] - 2
        ax.set_ylim(low, max(np.nanmax(values), front.iou["full"]) + 1)
        ax.set_title(f"{'val' if split == 'val' else 'fold-2 CV'} (second freeze)")
        ax.set_xlabel("GFLOPs per Inria image")
        ax.set_ylabel("building IoU (%)")
    fig.suptitle("Second freeze, designed after the first test run: SB-CF against the dense "
                 "frontier (coarse 1024 at 44 GFLOPs lies left of the axis)", fontsize=9)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def main():
    set_seed(0)
    started, commit = datetime.now().isoformat(timespec="seconds"), git_commit()
    sb.OUT.mkdir(parents=True, exist_ok=True)
    splits = sb.Splits()
    tables = {s: splits.table(s) for s in SPLITS}
    frontiers = {s: sb.Frontier(s, tables[s]) for s in SPLITS}
    swept, curves, rows = {}, {}, []
    for split in SPLITS:
        ev = sb.evaluator(tables[split])
        for score in sb.SCORES:
            parts = splits.parts(split, score)
            for method in sb.ALLOCATIONS:
                key = (score, method)
                swept[split, key] = sb.sweep(parts, method)
                curves[split, key] = sb.curve_points(ev, swept[split, key], score)
                values = sb.at_costs(curves[split, key], sb.COST_GRID)
                for cost, v, f in zip(sb.COST_GRID, values, frontiers[split](sb.COST_GRID)):
                    rows.append({"split": split, "score": score, "allocation": method,
                                 "gflops": cost, "building_iou": v, "frontier": f,
                                 "margin": v - f})
            print(split, score, "done", flush=True)
    grid = pd.DataFrame(rows)
    grid.to_csv(sb.OUT / "gate3_curves.csv", index=False)

    runs = loco(splits)
    runs.to_csv(sb.OUT / "gate3_loco_runs.csv", index=False)
    error = runs.groupby(["score", "allocation"])["abs_deviation"].mean()
    candidates = []
    for score in sb.SCORES:
        for method in sb.ALLOCATIONS:
            key = (score, method)
            cv = sb.at_costs(curves["cv", key], sb.CHOICE_COSTS)
            mine = grid[(grid.score == score) & (grid.allocation == method)]
            candidates.append({
                "score": score, "allocation": method, "loco_error": float(error[key]),
                "qualifies": bool(error[key] <= 0.02),
                "cv_iou_552": cv[0], "cv_iou_684": cv[1], "cv_iou_816": cv[2],
                "cv_iou_mean": float(cv.mean()),
                "cv_max_margin": float(mine[mine.split == "cv"].margin.max()),
                "val_max_margin": float(mine[mine.split == "val"].margin.max())})
    candidates = pd.DataFrame(candidates)
    candidates.to_csv(sb.OUT / "gate3_candidates.csv", index=False)
    qualified = candidates[candidates.qualifies]
    best = (qualified.loc[qualified.cv_iou_mean.idxmax()] if len(qualified)
            else candidates.loc[candidates.loco_error.idxmin()])
    chosen = (best["score"], best["allocation"])

    # interval on fold-2 at every grid cost, for the chosen candidate
    score, method = chosen
    table, ev = tables["cv"], sb.evaluator(tables["cv"])
    rho_at = (sb.COST_GRID - sb.BASE - sb.EXTRA[score]) / (sb.TILES * sb.TILE)
    boot = 0
    orders = len(swept["cv", chosen][0])
    for order in range(orders):
        made = [sb.per_image(table, target[order]) for target in swept["cv", chosen]]
        boot = boot + bootstrap_curves(np.stack([m for m, _ in made]),
                                       np.stack([n for _, n in made]), sb.TILES, rho_at, 1)
    boot = boot / orders - frontiers["cv"].resampled(sb.COST_GRID)
    low, high = np.nanquantile(boot, [0.025, 0.975], axis=0)

    mine = grid[(grid.score == score) & (grid.allocation == method)]
    cv, val = mine[mine.split == "cv"].reset_index(drop=True), mine[
        mine.split == "val"].reset_index(drop=True)
    margins = pd.DataFrame({"gflops": sb.COST_GRID, "val_iou": val.building_iou,
                            "val_frontier": val.frontier, "val_margin": val.margin,
                            "cv_iou": cv.building_iou, "cv_frontier": cv.frontier,
                            "cv_margin": cv.margin, "cv_ci_low": low, "cv_ci_high": high})
    margins["passes"] = ((margins.val_margin >= 0.5) & (margins.cv_margin >= 0.5)
                         & (margins.cv_ci_low > 0))
    margins.to_csv(sb.OUT / "gate3_margins.csv", index=False)
    passed = bool(margins.passes.any())
    report = margins.loc[margins.cv_margin.idxmax()]

    reference = {s: random_reference(tables[s]) for s in SPLITS}
    pd.concat([pd.DataFrame({"split": s, "gflops": x, "building_iou": y})
               for s, (x, y) in reference.items()]).to_csv(
        sb.OUT / "gate3_random.csv", index=False)
    random_at = {s: float(np.interp(report.gflops, *reference[s])) for s in SPLITS}
    figure(frontiers, curves, chosen, reference,
           ROOT / "results" / "figures" / "second_freeze_gate3.png")
    pd.concat([pd.DataFrame({"split": s, "series": n, "gflops": [sb.DENSE[n]],
                             "building_iou": [frontiers[s].iou[n]]})
               for s in SPLITS for n in sb.DENSE]
              + [pd.DataFrame({"split": s, "series": "SB-CF", "gflops": sb.COST_GRID,
                               "building_iou": sb.at_costs(curves[s, chosen], sb.COST_GRID)})
                 for s in SPLITS]
              + [pd.DataFrame({"split": s, "series": "random tiles", "gflops": x,
                               "building_iou": y}) for s, (x, y) in reference.items()]
              ).to_csv(ROOT / "results" / "figures" / "second_freeze_gate3.csv", index=False)

    lines = ["Second freeze, designed after the first test run. Val and fold-2 CV only.", "",
             "Dense points (building IoU):", "",
             "| split | coarse 1024 | dense 2x | full res ctx-free | dense 3x | hull |",
             "|---|---|---|---|---|---|"]
    for s in SPLITS:
        f = frontiers[s]
        lines.append(f"| {s} | " + " | ".join(f"{f.iou[n]:.2f}" for n in sb.DENSE)
                     + " | " + ", ".join(v[2] for v in f.vertices) + " |")
    lines += ["", "Candidates (CV IoU at 552 / 684 / 816 GFLOPs; margins = largest over the "
              "[450, 1300] cost grid):", "",
              "| score | allocation | LOCO error | qualifies | CV IoU 552 | 684 | 816 | mean "
              "| max CV margin | max val margin |", "|---|---|---|---|---|---|---|---|---|---|"]
    for r in candidates.to_dict("records"):
        lines.append(f"| ({r['score']}) | {r['allocation']} | {r['loco_error']:.4f} | "
                     f"{'yes' if r['qualifies'] else 'no'} | {r['cv_iou_552']:.2f} | "
                     f"{r['cv_iou_684']:.2f} | {r['cv_iou_816']:.2f} | {r['cv_iou_mean']:.2f} | "
                     f"{r['cv_max_margin']:+.2f} | {r['val_max_margin']:+.2f} |")
    lines += ["", f"**Chosen: score ({score}) {sb.SCORES[score]}, {method}.**"
              + ("" if len(qualified) else " None qualified: smallest LOCO error."), "",
              "Chosen candidate against the frontier, every fourth grid cost:", "",
              "```", margins.iloc[::4].round(2).to_string(index=False), "```", "",
              f"Grid costs meeting all three conditions: {int(margins.passes.sum())} of "
              f"{len(margins)}"
              + (f" ({margins[margins.passes].gflops.min():.0f} to "
                 f"{margins[margins.passes].gflops.max():.0f} GFLOPs)." if passed else "."),
              f"Reported cost point (largest CV margin): **{report.gflops:.1f} GFLOPs**. CV "
              f"{report.cv_iou:.2f} against {report.cv_frontier:.2f} ({report.cv_margin:+.2f}, "
              f"95% interval {report.cv_ci_low:+.2f} to {report.cv_ci_high:+.2f}); val "
              f"{report.val_iou:.2f} against {report.val_frontier:.2f} "
              f"({report.val_margin:+.2f}). Random tiles there: CV {random_at['cv']:.2f}, val "
              f"{random_at['val']:.2f}.", "",
              f"## Gate 3 decision: **{'PASSED' if passed else 'FAILED'}**"]
    append_gate(ROOT / "docs" / "gates.md", "Gate 3 result (second freeze)", lines)
    (sb.OUT / "gate3_decision.json").write_text(
        pd.Series({"passed": passed, "score": score, "allocation": method,
                   "gflops": float(report.gflops)}).to_json(), encoding="utf-8")
    print("\n".join(lines))
    log_run(run_id="gate3", phase="second_freeze", dataset="inria", git_commit=commit, seed=0,
            config_path="scripts/gate3.py", start_time=started,
            end_time=datetime.now().isoformat(timespec="seconds"), status="complete")


if __name__ == "__main__":
    main()
