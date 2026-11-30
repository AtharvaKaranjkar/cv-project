"""Collect results into paper_inputs/ and zip it. No experiment, no training, CPU only.

    python scripts/make_paper_inputs.py

Stored CSVs are copied. Numbers that were not stored are derived from the stored per-tile
tables with the functions of the original runs, and checked against the committed values.
The only inference is the re-rendering of the one stored qualitative example (vienna29,
stored tile list, frozen weights), because its predicted maps were never saved.
Second freeze, designed after the first test run.
"""
import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import json
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src"), str(ROOT / "scripts")]

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml
from PIL import Image

torch.cuda.is_available = lambda: False      # CPU only (the PC is shared)

import e9
import prefreeze as pf
import sbcf_alloc as sb
import sbcf_test as st
from gainnet.evaluation.statistics import holm
from gainnet.sim.simulator import EPSILON
from gainnet.tables.schema import load_table
from gainnet.utils import set_seed

Image.MAX_IMAGE_PIXELS = None
OUT = ROOT / "paper_inputs"
CSV = OUT / "csv"
FIGS = OUT / "figures"
CROPS = FIGS / "qualitative_panels"
R = ROOT / "results"
SF = R / "second_freeze"
TEST = R / "test_second_freeze"
SPLITS = ["test-unseen", "test-seen", "val", "cv"]
TEST_SPLITS = SPLITS[:2]
RHOS = [0.1, 0.2, 0.3, 0.4, 0.5]
COST = 789.6819728
CITY_TARGETS = [0.1, 0.2, 0.3, 0.31, 0.4, 0.5]
COARSE, DENSE2X, TILE = sb.THUMB, sb.BASE, sb.TILE
CONTEXT, FREE = "first-freeze context", "coarse 1024 + context-free"
DENSE_NAMES = {"coarse1024": "coarse 1024", "dense2x": "dense 2x",
               "full": "full resolution, context-free", "dense3x": "dense 3x"}
checks, mismatches = [], []


def compare(what, a, b, tolerance=0.0051):
    a, b = float(a), float(b)
    ok = (np.isnan(a) and np.isnan(b)) or abs(a - b) <= tolerance
    checks.append(what)
    if not ok:
        mismatches.append(f"{what}: {a:.4f} against {b:.4f}")


def save(frame, name):
    frame.to_csv(CSV / f"{name}.csv", index=False)
    return frame


def load_pipeline(folder, split):
    data = e9.Data.__new__(e9.Data)
    data.ctx = pf.Context("inria")
    data.ctx.directory = ROOT / "gain_tables" / folder
    data.tables, data.pooled = {}, {}
    for name in {"val", "fold2"} | ({split} if split in TEST_SPLITS else set()):
        data.tables[name] = load_table(data.ctx.directory, "inria", name)
        data.pooled[name] = e9.test_run.pooled_features(data.ctx, name, data.tables[name][0])
    data.ctx.val, data.ctx.fold2 = data.tables["val"], data.tables["fold2"]
    return data


def points_of(ev, sweep, first_stage, tile):
    return [(first_stage + tile * sb.TILES * np.array([t[o].mean() for t in sweep]),
             np.array([ev.score(t[o])["building_iou"] for t in sweep]))
            for o in range(len(sweep[0]))]


def curve_costs(first_stage):
    steps = first_stage + 0.02 * sb.TILES * TILE * np.arange(0, 51)
    marks = [DENSE2X + r * sb.TILES * TILE for r in RHOS]
    marks += [COARSE + r * sb.TILES * TILE for r in RHOS]
    extra = [c for c in [*sb.COST_GRID, 551.8, 684.0, 816.1, COST, *marks] if c >= first_stage]
    return np.unique(np.round(np.concatenate([steps, extra]), 4))


def operating(ev, selections):
    out = [ev.score(s) for s in selections]
    return {"rho_realised": float(np.mean([s.mean() for s in selections])),
            "building_iou": float(np.mean([o["building_iou"] for o in out])),
            "damage_rate": float(np.mean([o["damage_rate"] for o in out]))}


def collect():
    cfg = st.final()
    first = yaml.safe_load((R / "final_configs" / "inria.yaml").read_text(encoding="utf-8"))
    splits = sb.Splits(allow_test=True)
    main_rows, sb_rows, free_rows, city_rows, damage_rows = [], [], [], [], []
    for split in SPLITS:
        print("==", split, flush=True)
        table = splits.table(split)
        ev = sb.evaluator(table)
        frontier = sb.Frontier(split, table)
        curves = []

        def add_curve(method, costs, values):
            keep = ~np.isnan(values)
            curves.append(pd.DataFrame({"split": split, "method": method,
                                        "gflops": np.asarray(costs)[keep],
                                        "building_iou": np.asarray(values)[keep]}))

        for key, name in DENSE_NAMES.items():
            add_curve(name, [sb.DENSE[key]], np.array([frontier.iou[key]]))
        xs = curve_costs(COARSE)
        xs = np.unique([*xs[xs < sb.DENSE["dense3x"]], *sb.DENSE.values()])
        add_curve("dense frontier", xs, frontier(xs))

        # SB-CF
        parts = splits.parts(split, "b")
        swept = sb.sweep(parts, cfg["allocation"])
        points = sb.curve_points(ev, swept, "b")
        costs = curve_costs(DENSE2X)
        add_curve("SB-CF (A4)", costs, sb.at_costs(points, costs))
        pipelines = {}
        for label, folder in ((CONTEXT, "inria"), (FREE, "nocontext")):
            data = load_pipeline(folder, split)
            other_parts, other = data.parts(split, first["a7"])
            if list(dict.fromkeys(other[0].image_id)) != list(dict.fromkeys(table[0].image_id)):
                raise AssertionError(f"{split}: image order differs in {folder}")
            other_ev = data.ctx.evaluator(other)
            for short, method in (("A1", "A1 fixed"), ("A2", "A2 threshold"),
                                  ("A4", "A4 controller, image head"),
                                  ("A5", "A5 global top-K"), ("A6", "A6 oracle allocation")):
                sweep = pf._sweep(other, other_parts, method)
                pts = points_of(other_ev, sweep, COARSE, TILE)
                grid = curve_costs(COARSE)
                note = " (oracle, upper bound)" if short == "A6" else ""
                add_curve(f"{label}, {short}{note}", grid, sb.at_costs(pts, grid))
                pipelines[label, short] = (other, other_parts, method, sweep, pts, other_ev)
        xr, yr, _ = st.random_curve(table)
        add_curve("SB-CF, random tiles", xr, yr)
        curves = pd.concat(curves, ignore_index=True)
        if split in ("val", "cv"):
            if split == "cv":
                rnp = pd.read_csv(SF / "rnp_cv_summary.csv")
                names = {"rnp": "RnP", "tent": "RnP control: TENT",
                         "random": "RnP control: random tiles"}
                for method, name in names.items():
                    part = rnp[rnp.method == method]
                    curves = pd.concat([curves, pd.DataFrame(
                        {"split": split, "method": name, "gflops": part.gflops,
                         "building_iou": part.building_iou})], ignore_index=True)
            else:
                g = pd.read_csv(R / "rnp_val_grid.csv")
                chosen = json.loads((SF / "rnp_chosen.json").read_text(encoding="utf-8"))
                row = g[(g.S == chosen["S"]) & np.isclose(g.lr, chosen["lr"])
                        & (g.tau == chosen["tau"]) & (g.beta == chosen["beta"])
                        & (g["params"] == chosen["params"])].iloc[0]
                curves = pd.concat([curves, pd.DataFrame(
                    [{"split": split, "method": "RnP (chosen config, rho 0.2, one order)",
                      "gflops": row.total_gflops, "building_iou": row.val_iou}])],
                    ignore_index=True)
        save(curves, f"curves_iou_vs_gflops_{split}")

        def at(method, cost):
            part = curves[(curves.method == method) & np.isclose(curves.gflops, cost, atol=1e-3)]
            return float(part.building_iou.iloc[0]) if len(part) else float("nan")

        # budgets
        for rho in RHOS:
            cost = DENSE2X + rho * sb.TILES * TILE
            nominal = operating(ev, sb.select(parts, cfg["allocation"], rho))
            value = float(sb.at_costs(points, [cost])[0])
            sb_rows.append({"split": split, "rho": rho, "gflops": cost, "building_iou": value,
                            "frontier": float(frontier(cost)),
                            "minus_frontier": value - float(frontier(cost)),
                            "nominal_target_rho_realised": nominal["rho_realised"],
                            "nominal_target_gflops": float(sb.cost_of(nominal["rho_realised"],
                                                                      "b")),
                            "nominal_target_iou": nominal["building_iou"]})
            compare(f"SB-CF {split} rho {rho}: budget table vs curve",
                    value, at("SB-CF (A4)", round(cost, 4)))
            for short in ("A2", "A4"):
                _, other_parts, method, _, pts, other_ev = pipelines[FREE, short]
                own = COARSE + rho * sb.TILES * TILE
                v_own = float(sb.at_costs(pts, [own])[0])
                v_same = float(sb.at_costs(pts, [cost])[0])
                nominal = operating(other_ev, [s for s in pf._sweep(
                    pipelines[FREE, short][0], other_parts, method)[int(round(rho * 100)) - 1]])
                free_rows.append({
                    "split": split, "allocation": short, "rho": rho, "gflops": own,
                    "building_iou": v_own, "frontier": float(frontier(own)),
                    "minus_frontier": v_own - float(frontier(own)),
                    "sbcf_gflops_at_same_rho": cost, "iou_at_sbcf_gflops": v_same,
                    "nominal_target_rho_realised": nominal["rho_realised"],
                    "nominal_target_iou": nominal["building_iou"]})

        # damage
        for name, label, short in (("SB-CF (A4)", None, None), (CONTEXT, CONTEXT, "A1"),
                                   (CONTEXT, CONTEXT, "A2"), (CONTEXT, CONTEXT, "A4"),
                                   (FREE, FREE, "A2"), (FREE, FREE, "A4")):
            if label is None:
                t_ev, t_parts, method = ev, parts, cfg["allocation"]
                near, first_stage = 0.31, DENSE2X
            else:
                _, t_parts, method, _, _, t_ev = pipelines[label, short]
                name = f"{label}, {short}"
                near, first_stage = round((COST - COARSE) / (sb.TILES * TILE), 2), COARSE
            for rho, where in [(r, "budget") for r in RHOS] + [(near, "about 790 GFLOPs")]:
                selections = []
                for mask, allocator in t_parts:
                    selections.append((mask, allocator(method, rho)))
                joined = []
                for order in range(len(selections[0][1])):
                    flags = np.zeros(len(t_ev.ids), dtype=bool)
                    for mask, made in selections:
                        flags[np.flatnonzero(mask)] = made[order]
                    joined.append(flags)
                o = operating(t_ev, joined)
                damage_rows.append({
                    "split": split, "method": name, "where": where, "target_rho": rho,
                    "rho_realised": o["rho_realised"],
                    "gflops": first_stage + o["rho_realised"] * sb.TILES * TILE,
                    "damage_rate_pct": 100 * o["damage_rate"]})
        for name, t_ev in (("SB-CF (A4)", ev), (CONTEXT, pipelines[CONTEXT, "A4"][5]),
                           (FREE, pipelines[FREE, "A4"][5])):
            everything = t_ev.score(np.ones(len(t_ev.ids), dtype=bool))
            damage_rows.append({"split": split, "method": name, "where": "every tile",
                                "target_rho": 1.0, "rho_realised": 1.0, "gflops": np.nan,
                                "damage_rate_pct": 100 * everything["damage_rate"]})

        if split not in TEST_SPLITS:
            continue

        # realised budget per city
        city = table[0]["city"].to_numpy()
        for rho in CITY_TARGETS:
            selections = sb.select(parts, cfg["allocation"], rho)
            for name in [*sorted(set(city)), "all images"]:
                mask = np.ones(len(city), bool) if name == "all images" else city == name
                shares = np.array([s[mask].mean() for s in selections])
                city_rows.append({"split": split, "city": name, "target_rho": rho,
                                  "rho_realised_mean": shares.mean(),
                                  "abs_delta_rho_mean_over_orders": np.abs(shares - rho).mean()})

        # main table at the reported cost
        committed = pd.read_csv(TEST / f"inria_{split}_sbcf_vs.csv")
        committed = committed[committed.reported_point].set_index("other")
        at_cost = np.array([COST])
        sbcf, sbcf_boot, _ = st.pipeline_curve(table, swept, at_cost, DENSE2X, 0.0, TILE)
        front_boot = frontier.resampled(at_cost)[:, 0]
        front = float(frontier(COST))
        compare(f"{split}: SB-CF at 790 recomputed vs committed",
                sbcf[0], committed.sbcf_iou.iloc[0], 1e-6)
        rows = []

        def row(method, gflops, value, boot, key):
            entry = {"split": split, "method": method, "gflops": gflops, "building_iou": value}
            minus = st.interval(value - front, boot - front_boot)
            if method == "dense frontier (matched cost)":
                minus = st.interval(np.nan, front_boot)
            entry.update({f"minus_frontier_{k}": minus[k] for k in
                          ("difference", "ci_low", "ci_high", "p_value")})
            if method == "SB-CF":
                against = st.interval(np.nan, front_boot)
            else:
                against = st.interval(sbcf[0] - value, sbcf_boot[:, 0] - boot)
            entry.update({f"sbcf_minus_{k}": against[k] for k in
                          ("difference", "ci_low", "ci_high", "p_value")})
            entry["sbcf_minus_p_holm"] = np.nan
            if key in committed.index:
                c = committed.loc[key]
                compare(f"{split} {method}: SB-CF difference recomputed vs committed",
                        against["difference"], c.difference, 1e-6)
                compare(f"{split} {method}: interval low vs committed",
                        against["ci_low"], c.ci_low, 1e-6)
                entry["sbcf_minus_p_holm"] = c.p_holm
            rows.append(entry)

        for key, name in DENSE_NAMES.items():
            boot = st.dense_resampled(frontier.matrices[key])
            row(name, sb.DENSE[key], frontier.iou[key], boot, name)
        row("dense frontier (matched cost)", COST, front, front_boot,
            "dense frontier (matched cost)")
        old = {(CONTEXT, "A4"): "first-freeze pipeline (context), A4",
               (CONTEXT, "A2"): "first-freeze pipeline (context), A2",
               (FREE, "A4"): "context-free pipeline (E9), A4",
               (FREE, "A2"): "context-free pipeline (E9), A2"}
        for label, short in [(CONTEXT, "A1"), (CONTEXT, "A2"), (CONTEXT, "A4"), (FREE, "A1"),
                             (FREE, "A2"), (FREE, "A4")]:
            other, _, _, sweep, _, _ = pipelines[label, short]
            value, boot, _ = st.pipeline_curve(other, sweep, at_cost, COARSE, 0.0, TILE)
            row(f"{label}, {short}", COST, float(value[0]), boot[:, 0], old.get((label, short)))
            compare(f"{split} {label} {short} at 790: table vs curve",
                    value[0], at(f"{label}, {short}", round(COST, 4)))
        row("SB-CF", COST, float(sbcf[0]), sbcf_boot[:, 0], None)
        c = committed.loc["random tiles (reference)"]
        rows.append({"split": split, "method": "SB-CF, random tiles", "gflops": COST,
                     "building_iou": c.other_iou, "sbcf_minus_difference": c.difference,
                     "sbcf_minus_ci_low": c.ci_low, "sbcf_minus_ci_high": c.ci_high,
                     "sbcf_minus_p_value": c.p_value, "sbcf_minus_p_holm": c.p_holm})
        frame = pd.DataFrame(rows)
        # Holm: against the frontier over this table's rows; the A1 rows (not in the test
        # run) are added to the committed family of the SB-CF comparisons.
        tested = frame.minus_frontier_p_value.notna()
        frame.loc[tested, "minus_frontier_p_holm"] = holm(frame.loc[tested,
                                                                    "minus_frontier_p_value"])
        for index in frame.index[frame.method.str.endswith("A1")]:
            if not np.isnan(frame.sbcf_minus_p_value[index]):
                family = [*committed.p_value.dropna(), frame.sbcf_minus_p_value[index]]
                frame.loc[index, "sbcf_minus_p_holm"] = holm(pd.Series(family))[-1]
        main_rows.append(frame)

        # committed first-freeze matched-budget values
        stored = pd.read_csv(R / "test" / f"inria_{split}_allocation_matched.csv")
        for short, method in (("A1", "A1 fixed"), ("A2", "A2 threshold")):
            pts = pipelines[CONTEXT, short][4]
            for rho in (0.1, 0.2, 0.3):
                part = stored[(stored.method == method) & np.isclose(stored.rho, rho)]
                compare(f"{split} context {short} rho {rho}: recomputed vs first freeze",
                        sb.at_costs(pts, [COARSE + rho * 100 * TILE])[0], part.building_iou.iloc[0])
        operating_csv = pd.read_csv(TEST / f"inria_{split}_sbcf_operating.csv").iloc[0]
        mine = [d for d in damage_rows if d["split"] == split and d["method"] == "SB-CF (A4)"
                and d["where"] == "about 790 GFLOPs"][0]
        compare(f"{split}: SB-CF damage rate vs committed operating point",
                mine["damage_rate_pct"], 100 * operating_csv.tile_damage_rate, 1e-6)

    main = save(pd.concat(main_rows, ignore_index=True), "c_main_table_790")
    budgets = save(pd.DataFrame(sb_rows), "d_sbcf_budgets")
    free = save(pd.DataFrame(free_rows), "e_context_free_thumbnail_budgets")
    cities = save(pd.DataFrame(city_rows), "f_budget_error_by_city")
    damage = save(pd.DataFrame(damage_rows), "g_damage_rate")

    e9_stored = pd.read_csv(R / "e9" / "allocation_matched.csv")
    e9_stored = e9_stored[e9_stored.refiner == "context-free"]
    names = {"A2": "A2 threshold", "A4": "A4 controller, image head"}
    for r in free.to_dict("records"):
        part = e9_stored[(e9_stored.split == r["split"])
                         & (e9_stored.method == names[r["allocation"]])
                         & np.isclose(e9_stored.rho, r["rho"])]
        if len(part):
            compare(f"{r['split']} context-free {r['allocation']} rho {r['rho']}: vs E9",
                    r["building_iou"], part.building_iou.iloc[0])
    return main, budgets, free, cities, damage


def copied():
    for source, name in [
            (SF / "gate3_candidates.csv", "b_gate3_candidates"),
            (SF / "gate3_margins.csv", "b_gate3_margins"),
            (SF / "gate3_curves.csv", "b_gate3_all_candidate_curves"),
            (SF / "gate3_loco_runs.csv", "b_gate3_leave_one_city_out_runs"),
            (SF / "rnp_cv_summary.csv", "i_gate4_cv_summary"),
            (R / "rnp_val_grid.csv", "i_gate4_val_grid")]:
        shutil.copy(source, CSV / f"{name}.csv")
    first = pd.read_csv(R / "tables" / "timing_inria.csv").assign(session="first freeze")
    second = pd.read_csv(SF / "timing.csv").assign(session="second freeze")
    save(pd.concat([second, first]), "h_timing_and_memory")
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    block = readme.split("<!-- demo timings -->")[1]
    lines = [x for x in block.splitlines() if x.startswith("|")]
    cells = [[c.strip() for c in x.strip("|").split("|")] for x in lines]
    save(pd.DataFrame(cells[2:], columns=cells[0]), "h_demo_timing")
    for split in TEST_SPLITS:
        for kind in ("by_city", "operating"):
            shutil.copy(TEST / f"inria_{split}_sbcf_{kind}.csv",
                        CSV / f"sbcf_{kind}_{split}.csv")
    shutil.copy(R / "figures" / "second_freeze_qualitative.csv", CSV / "fig_qualitative.csv")


def iou_figure(split):
    curves = pd.read_csv(CSV / f"curves_iou_vs_gflops_{split}.csv")
    red, green, blue, grey = "#B3261E", "#5DAA3A", "#1E5AA8", "#7A7A7A"
    styles = [("SB-CF (A4)", red, "-", 2.4, "SB-CF, A4 (second freeze)"),
              (f"{FREE}, A2", green, "-", 1.8, "coarse 1024 + context-free refiner, A2"),
              (f"{FREE}, A4", green, "-.", 1.4, "coarse 1024 + context-free refiner, A4"),
              (f"{CONTEXT}, A2", grey, "-", 1.4, "first-freeze context pipeline, A2"),
              (f"{CONTEXT}, A4", grey, "-.", 1.4, "first-freeze context pipeline, A4"),
              ("SB-CF, random tiles", red, ":", 1.4, "SB-CF with random tiles"),
              ("dense frontier", blue, "-", 1.4, "dense frontier")]
    low, high = 300, 1650
    fig, ax = plt.subplots(figsize=(7.2, 5.4))
    used = []
    for method, colour, line, width, label in styles:
        c = curves[curves.method == method].sort_values("gflops")
        ax.plot(c.gflops, c.building_iou, color=colour, ls=line, lw=width, label=label)
        used.append(c)
    dense = curves[curves.method.isin(list(DENSE_NAMES.values())[1:])]
    ax.plot(dense.gflops, dense.building_iou, "o", color=blue, ms=5, label="dense models")
    for r in dense.itertuples():
        name = r.method.replace("full resolution, context-free", "full res")
        left = r.method != "dense 3x"       # above-left, clear of the curves
        ax.annotate(name, (r.gflops, r.building_iou), textcoords="offset points",
                    xytext=(-5, 4) if left else (0, -13), ha="right" if left else "center",
                    color=blue, fontsize=8)
    ax.axvline(COST, color=grey, lw=0.6, ls=":")
    shown = pd.concat([*used, dense])
    shown = shown[(shown.gflops >= 370) & (shown.gflops <= high)]
    ax.set_xlim(low, high + 60)
    ax.set_ylim(shown.building_iou.min() - 1, shown.building_iou.max() + 0.8)
    ax.set_xlabel("GFLOPs per Inria image (vertical dotted line: reported cost, 790)")
    ax.set_ylabel("building IoU (%)")
    ax.set_title(f"{split}: second freeze, designed after the first test run", fontsize=9)
    fig.legend(loc="lower center", ncol=2, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.17, 1, 1))
    fig.savefig(FIGS / f"iou_vs_gflops_{split}.png", dpi=300, bbox_inches=None)
    plt.close(fig)
    pd.concat([*used, dense]).to_csv(CSV / f"fig_iou_vs_gflops_{split}.csv", index=False)


def figures():
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False, "savefig.bbox": None})
    for split in TEST_SPLITS:
        iou_figure(split)
    qualitative()


def qualitative():
    """Re-render the stored example on CPU: same image, same tiles, frozen weights."""
    import rnp
    from gainnet.data.labels import decode_inria
    from gainnet.data.thumbnail import downsample
    from gainnet.train.runs import dataset_config, load_segmenter
    from offline import model_args

    torch.set_num_threads(min(32, os.cpu_count() or 8))
    stored = pd.read_csv(CSV / "fig_qualitative.csv").iloc[0]
    image_id, chosen = stored.image_id, [int(i) for i in str(stored.tiles).split()]
    geometry = dataset_config({"dataset": "inria"})
    with Image.open(ROOT / "data" / "inria" / "images" / f"{image_id}.tif") as im:
        image = np.asarray(im.convert("RGB"))
    with Image.open(ROOT / "data" / "inria" / "gt" / f"{image_id}.tif") as im:
        label = decode_inria(np.asarray(im))[0]
    base_model, refiner = [load_segmenter(ROOT / "checkpoints" / run, geometry, False, "cpu",
                                          **model_args())
                           for run in ("inria_dense2x_coarse", "inria_gate0_refiner_nocontext")]
    boxes = rnp.boxes_of(geometry)
    with torch.no_grad():
        full = torch.from_numpy(image.copy()).permute(2, 0, 1).float() / 255
        logits = rnp.decode(base_model, rnp.encode(base_model, downsample(full, 2048)))
        base = rnp.tile_predictions(logits, boxes, geometry)
        refined = rnp.refine(refiner, image, boxes, chosen, geometry, "cpu")
        final = rnp.compose(base, refined, chosen)

    def to_map(x):
        return x.reshape(10, 10, 500, 500).permute(0, 2, 1, 3).reshape(5000, 5000).numpy()

    maps = {"2x dense": to_map(base), "SB-CF": to_map(final), "ground truth": label}

    def iou(pred):
        valid = label != 255
        p, y = (pred == 1) & valid, (label == 1) & valid
        return 100 * (p & y).sum() / (p | y).sum()

    values = {"2x dense": iou(maps["2x dense"]), "SB-CF": iou(maps["SB-CF"])}
    compare("qualitative 2x IoU, CPU re-render vs stored", values["2x dense"],
            stored.dense2x_iou, 0.05)
    compare("qualitative SB-CF IoU, CPU re-render vs stored", values["SB-CF"], stored.sbcf_iou,
            0.05)
    save(pd.DataFrame([{"image_id": image_id, "tiles_refined": len(chosen),
                        "stored_dense2x_iou": stored.dense2x_iou,
                        "stored_sbcf_iou": stored.sbcf_iou,
                        "cpu_render_dense2x_iou": values["2x dense"],
                        "cpu_render_sbcf_iou": values["SB-CF"]}]), "fig_qualitative_check")
    save(pd.DataFrame([{"tile": i, "x0": boxes[i][3], "y0": boxes[i][2], "x1": boxes[i][5],
                        "y1": boxes[i][4]} for i in chosen]), "fig_qualitative_tiles_5000px")

    step = 4
    small = image[::step, ::step]
    truth = maps["ground truth"][::step, ::step] == 1
    views = {"input": small}
    Image.fromarray(small).save(CROPS / f"{image_id}_input_raw.png", dpi=(300, 300))
    for name, mask in maps.items():
        m = mask[::step, ::step] == 1
        slug = {"2x dense": "dense2x", "SB-CF": "sbcf", "ground truth": "groundtruth"}[name]
        Image.fromarray((255 * m).astype(np.uint8)).save(
            CROPS / f"{image_id}_{slug}_mask.png", dpi=(300, 300))
        view = small.copy()
        colour = [0x1E, 0x5A, 0xA8] if name == "ground truth" else [0x5D, 0xAA, 0x3A]
        view[m] = (0.4 * view[m] + 0.6 * np.array(colour)).astype(np.uint8)
        if name != "ground truth":
            wrong = m != truth
            view[wrong] = (0.35 * view[wrong] + 0.65 * np.array([0xB3, 0x26, 0x1E])).astype(
                np.uint8)
        views[name] = view
        Image.fromarray(view).save(CROPS / f"{image_id}_{slug}_overlay.png", dpi=(300, 300))

    plt.rcParams.update({"font.size": 10})
    fig, axes = plt.subplots(2, 2, figsize=(8.6, 9.3), layout="constrained")
    for ax, (name, view) in zip(axes.ravel(), views.items()):
        ax.imshow(view)
        title = name
        if name in values:
            kept = stored.dense2x_iou if name == "2x dense" else stored.sbcf_iou
            title += f": building IoU {kept:.2f}"
        if name == "SB-CF":
            title += f"\n{len(chosen)} tiles refined (outlined yellow)"
            for i in chosen:
                _, _, y0, x0, y1, x1 = boxes[i]
                ax.add_patch(plt.Rectangle((x0 / step, y0 / step), (x1 - x0) / step,
                                           (y1 - y0) / step, fill=False, ec="#FFD400", lw=1.2))
        ax.set_title(title, fontsize=10)
        ax.axis("off")
    fig.suptitle(f"{image_id} (test-unseen, lower-median gain). Second freeze, designed after "
                 "the first test run.\nPredicted buildings green, wrong pixels red; ground "
                 "truth blue.", fontsize=10)
    fig.savefig(FIGS / "qualitative_unseen.png", dpi=300)
    plt.close(fig)


def documents():
    summary = (ROOT / "RESULTS_SUMMARY.md").read_text(encoding="utf-8")
    start = summary.index("## Second freeze: Gate 3")
    (OUT / "second_freeze_section.md").write_text(summary[start:], encoding="utf-8")
    gates = (ROOT / "docs" / "gates.md").read_text(encoding="utf-8")
    start = gates.index("## Gate 3 and Gate 4: pre-registration")
    (OUT / "gates_3_and_4.md").write_text(gates[start:], encoding="utf-8")


# ------------------------------------------------------------------ NUMBERS.md

def git(commit):
    return subprocess.run(["git", "log", "-1", "--format=%h|%ad", "--date=format:%Y-%m-%d %H:%M",
                           commit], cwd=ROOT, capture_output=True, text=True,
                          check=True).stdout.strip().split("|")


def f(x, d=2, sign=False):
    return "-" if pd.isna(x) else f"{x:{'+' if sign else ''}.{d}f}"


def ci(r, prefix, p=True):
    if pd.isna(r[f"{prefix}_difference"]):
        return "-"
    out = (f"{f(r[prefix + '_difference'], sign=True)} [{f(r[prefix + '_ci_low'], sign=True)},"
           f"{f(r[prefix + '_ci_high'], sign=True)}]")
    return out + (f" p={f(r[prefix + '_p_holm'], 3)}" if p else "")


def numbers(main, budgets, free, cities, damage):
    out = []

    def add(line):
        if line:
            out.append(line)

    add("a. PRE-REGISTRATION AND FREEZES (commit, local time UTC+4)")
    for label, commit in [("Gates 3 and 4 pre-registered", "7592873"),
                          ("Gate 3 decision: PASSED", "e16e0b5"),
                          ("RnP config frozen from val", "fee3cc1"),
                          ("Gate 4 decision: FAILED", "b23a9b0"),
                          ("Second freeze (SB-CF config)", "5054b68"),
                          ("SB-CF test run, once", "c77967c")]:
        short, when = git(commit)
        add(f"  {label}: {short}, {when}")

    add("")
    add("b. GATE 3 (val + fold-2 CV only). Costs 552/684/816 GFLOPs. csv: b_gate3_*")
    add("  score: a=cross-scale disagreement, b=2x entropy q90, c=mean rank of a and b")
    add("  score alloc  LOCO_err qualifies  CV552 CV684 CV816 mean")
    candidates = pd.read_csv(CSV / "b_gate3_candidates.csv")
    for r in candidates.to_dict("records"):
        add(f"  {r['score']}     {r['allocation'].split()[0]:5s}  {r['loco_error']:.4f}   "
            f"{'yes' if r['qualifies'] else 'no ':3s}        {r['cv_iou_552']:.2f} "
            f"{r['cv_iou_684']:.2f} {r['cv_iou_816']:.2f} {r['cv_iou_mean']:.2f}")
    add("  Chosen: b + A4. Rule: among LOCO error <= 0.02, highest mean CV IoU. A2 scored higher "
        "but broke the budget rule.")
    margins = pd.read_csv(CSV / "b_gate3_margins.csv")
    best = margins.loc[margins.cv_margin.idxmax()]
    add(f"  Reported cost {best.gflops:.1f} GF: CV {best.cv_iou:.2f} vs frontier "
        f"{best.cv_frontier:.2f} ({best.cv_margin:+.2f} [{best.cv_ci_low:+.2f},"
        f"{best.cv_ci_high:+.2f}]); val {best.val_iou:.2f} vs {best.val_frontier:.2f} "
        f"({best.val_margin:+.2f}). {int(margins.passes.sum())} of {len(margins)} costs pass.")

    add("")
    add("c. MAIN TABLE AT 789.7 GFLOPs. csv: c_main_table_790")
    add("  Columns: IoU @ own GFLOPs | method minus frontier@790 | SB-CF minus method")
    add("  [95% paired bootstrap] p = Holm. Dense rows keep their own cost. * = derived today.")
    for split in TEST_SPLITS:
        add(f"  {split} ({72 if split == 'test-unseen' else 15} images)")
        for r in main[main.split == split].to_dict("records"):
            star = "*" if r["method"].endswith("A1") else ""
            minus = "-" if pd.isna(r.get("minus_frontier_difference")) else ci(r, "minus_frontier")
            value = "curve ends before this cost" if pd.isna(r["building_iou"]) else (
                f"{r['building_iou']:.2f} @{r['gflops']:.0f}")
            add(f"    {r['method'] + star:34s} {value} | {minus} | {ci(r, 'sbcf_minus')}")

    add("")
    add("d. SB-CF (A4) AT MATCHED rho: IoU(frontier). GFLOPs = 375.6 + 1321.7*rho. "
        "csv: d_sbcf_budgets *")
    add("  rho:GFLOPs    " + "  ".join(
        f"{r:g}:{DENSE2X + r * 100 * TILE:.0f}" for r in RHOS))
    for split in SPLITS:
        part = budgets[budgets.split == split]
        add(f"  {split:12s} " + "  ".join(f"{a:.2f}({b:.2f})" for a, b in
                                          zip(part.building_iou, part.frontier)))

    add("")
    add("e. THUMBNAIL 1024 + CONTEXT-FREE AT THE SAME rho (cheaper: 44 + 1321.7*rho). "
        "csv: e_context_free_thumbnail_budgets")
    add("  rho:GFLOPs    " + "  ".join(f"{r:g}:{COARSE + r * 100 * TILE:.0f}" for r in RHOS))
    def pick(split, short):
        return free[(free.split == split) & (free.allocation == short)]

    for split in SPLITS:
        add(f"  {split:12s} " + "   ||   ".join(f"{short} " + " ".join(
            f"{f(a)}({f(b)})" for a, b in zip(pick(split, short).building_iou,
                                              pick(split, short).frontier))
            for short in ("A2", "A4")))
    add("  Same GFLOPs as SB-CF (SB-CF's cost at each rho in d); '-' = curve ends:")
    for split in SPLITS:
        add(f"  {split:12s} " + "   ||   ".join(f"{short} " + " ".join(
            f(a) for a in pick(split, short).iou_at_sbcf_gflops) for short in ("A2", "A4")))

    add("")
    add("f. SB-CF (A4) |delta rho| PER CITY, mean over 5 image orders (realised share). "
        "csv: f_budget_error_by_city *")
    add("  target        " + "  ".join(f"{r:<12g}" for r in CITY_TARGETS))
    for split in TEST_SPLITS:
        part = cities[cities.split == split]
        for name in dict.fromkeys(part.city):
            p = part[part.city == name]
            add(f"  {split[5:]:6s} {name:10s} " + "  ".join(
                f"{a:.3f}({b:.3f})" for a, b in
                zip(p.abs_delta_rho_mean_over_orders, p.rho_realised_mean)))
    add("  Per-city shares differ by design: one controller over a mixed-city stream.")

    add("")
    add("g. DAMAGE RATE %, refined tiles with g < -0.001 (g against that method's own base "
        "map). csv: g_damage_rate")
    add("  at about 790 GF (SB-CF target 0.31, thumbnail pipelines 0.56) | at rho 0.2 | "
        "every tile")
    for split in SPLITS:
        part = damage[damage.split == split]
        cells = []
        for method, label in [("SB-CF (A4)", "SB-CF"), (f"{CONTEXT}, A4", "context A4"),
                              (f"{CONTEXT}, A1", "context A1")]:
            near = part[(part.method == method) & (part["where"] == "about 790 GFLOPs")]
            mid = part[(part.method == method) & np.isclose(part.target_rho, 0.2)]
            key = "SB-CF (A4)" if label == "SB-CF" else CONTEXT
            every = part[(part.method == key) & (part["where"] == "every tile")]
            cells.append(f"{label} {near.damage_rate_pct.iloc[0]:.1f}|"
                         f"{mid.damage_rate_pct.iloc[0]:.1f}|{every.damage_rate_pct.iloc[0]:.1f}")
        add(f"  {split:12s} " + "   ".join(cells))

    add("")
    add("h. TIME AND MEMORY (RTX 4500 Ada, batch 1, warm-up, median of 5 over val images). "
        "csv: h_*")
    add("  method: ms per image, peak GiB. Sessions use different code; do not mix them.")
    timing = pd.read_csv(CSV / "h_timing_and_memory.csv")

    def t(session, method):
        r = timing[(timing.session == session) & (timing.method == method)].iloc[0]
        return f"{r.ms_per_image:.0f} ms, {r.peak_memory_gib:.2f} GiB"

    add(f"  second session: dense 2x {t('second freeze', 'dense 2x')}; SB-CF 31 tiles (785 GF, "
        f"the 790 GF point) {t('second freeze', 'SB-CF, 31 tiles')}")
    add(f"    full-res context-free {t('second freeze', 'full resolution, context-free')}; "
        f"coarse 1024 + context-free 56 tiles "
        f"{t('second freeze', 'coarse 1024 + context-free, 56 tiles')}; dense 3x "
        f"{t('second freeze', 'dense 3x')}")
    add(f"  first session: coarse 1024 {t('first freeze', 'coarse only (1024)')}; context "
        f"pipeline refine-all {t('first freeze', 'pipeline, refine all')}")
    add(f"    dense 2x {t('first freeze', 'dense 2x (2048)')}; full-res context-free "
        f"{t('first freeze', 'full resolution, context-free')}")
    add("  Not measured: coarse 1024 in the second session; SB-CF refine-all in either.")
    demo = pd.read_csv(CSV / "h_demo_timing.csv")
    add("  demo totals: " + "; ".join(
        f"{r['Device']} {r['Method']} {r['Image']} {r['total']} ({r['Tiles refined']} tiles)"
        for r in demo.to_dict("records")))

    add("")
    add("i. GATE 4 (RnP): FAILED, 0 of 3 budgets. csv: i_gate4_*")
    c = json.loads((SF / "rnp_chosen.json").read_text(encoding="utf-8"))
    grid = pd.read_csv(CSV / "i_gate4_val_grid.csv")
    add(f"  Chosen on val ({len(grid)} configs): S={c['S']}, lr={c['lr']}, tau={c['tau']:g}, "
        f"beta={c['beta']:g}, {c['params']} only. Val IoU range {grid.val_iou.min():.2f} to "
        f"{grid.val_iou.max():.2f}; SB-CF same tiles {grid.sbcf_same_tiles_iou.iloc[0]:.2f}.")
    add("  fold-2 CV: rho method IoU @GF | SB-CF at that GF | method minus SB-CF [95%] | "
        "damaged% fixed% of unrefined pixels")
    cv = pd.read_csv(CSV / "i_gate4_cv_summary.csv")
    names = {"sbcf": "SB-CF", "rnp": "RnP", "random": "random-tile RnP", "tent": "TENT"}
    for r in cv.to_dict("records"):
        extra = "" if r["method"] == "sbcf" else (
            f" | {r['sbcf_at_same_cost']:.2f} | {r['minus_sbcf']:+.2f} "
            f"[{r['minus_sbcf_low']:+.2f},{r['minus_sbcf_high']:+.2f}] | "
            f"{r['damage_rate_pct']:.3f} {r['fixed_rate_pct']:.3f}")
        add(f"    {r['rho']:g} {names[r['method']]:16s}{r['building_iou']:.2f} "
            f"@{r['gflops']:.0f}{extra}")
    for r in cv[cv.method == "rnp"].to_dict("records"):
        add(f"  rho {r['rho']:g}: RnP minus TENT {r['minus_tent']:+.3f} "
            f"[{r['minus_tent_low']:+.3f},{r['minus_tent_high']:+.3f}]; RnP minus random "
            f"{r['minus_random']:+.2f} [{r['minus_random_low']:+.2f},"
            f"{r['minus_random_high']:+.2f}]")
    add("  Why it failed: the decoder learns the refiner's answer on refined tiles but this "
        "barely changes other pixels, so the large adaptation cost buys nothing.")

    add("")
    add("j. DEVIATIONS (docs/deviations.md, second freeze)")
    deviations = (ROOT / "docs" / "deviations.md").read_text(encoding="utf-8")
    block = deviations.split("## Second freeze")[1]
    for line in block.splitlines():
        if line.startswith("| 2026"):
            _, when, text, _ = line.split("|", 3)
            add(f"  {when.strip()[11:]} {text.strip()}")
    add("  DECISIONS where the instruction was open (docs/gates.md)")
    gates = (ROOT / "docs" / "gates.md").read_text(encoding="utf-8")
    block = gates.split("### Details fixed here")[1].split("## Gate 3 result")[0]
    for line in block.splitlines():
        if line.startswith("| ") and not line.startswith("| Item"):
            item, text = [x.strip() for x in line.strip("|").split("|", 1)]
            add(f"  {item}: {text}")

    add("")
    add("k. README FACTS")
    add("  Reproduce: .venv\\Scripts\\python scripts\\reproduce_main_table.py --splits test "
        "(val run: zero difference; test mode NOT executed)")
    add("  Install: Python 3.11, py -3.11 -m venv .venv; pip install torch==2.14.1 (cu130 "
        "index); pip install -r requirements.txt; pip install -e . --no-deps; pytest")
    add("  Not tried on a clean machine. Data: Inria and DeepGlobe, not redistributed. "
        "Download link is a placeholder.")
    zipped = ROOT / "release" / "gainnet_checkpoints.zip"
    sha = [x.split()[0] for x in (ROOT / "release" / "SHA256SUMS.txt").read_text().splitlines()
           if x.endswith("gainnet_checkpoints.zip")][0]
    add(f"  gainnet_checkpoints.zip: {zipped.stat().st_size} bytes "
        f"({zipped.stat().st_size / 1e6:.1f} MB), SHA-256 {sha}")
    from gainnet.tables.builder import file_hash
    if file_hash(zipped) != sha:
        mismatches.append("release zip SHA-256 differs from release/SHA256SUMS.txt")
    checks.append("release zip SHA-256")
    return out


def check_text(body, section_text):
    """Numbers quoted in the stored section of RESULTS_SUMMARY.md against the new CSVs."""
    curves = {s: pd.read_csv(CSV / f"curves_iou_vs_gflops_{s}.csv") for s in ("val", "cv")}
    table = section_text.split("| GFLOPs | val SB-CF |")[1].split("The \"context-free")[0]
    for line in table.splitlines():
        if not re.match(r"\| \d", line):
            continue
        cells = [float(x) for x in line.strip("|").split("|")]
        cost = {552: 551.8, 684: 684.0, 790: COST, 816: 816.1}[int(cells[0])]
        for split, offset in (("val", 1), ("cv", 4)):
            for k, method in enumerate(["SB-CF (A4)", "dense frontier", f"{FREE}, A2"]):
                c = curves[split]
                v = c[(c.method == method) & np.isclose(c.gflops, cost, atol=1e-3)]
                compare(f"summary section: {split} {method} at {cells[0]:.0f} GF",
                        cells[offset + k], v.building_iou.iloc[0])


def main():
    set_seed(0)
    if OUT.exists():            # own output only
        shutil.rmtree(OUT)
    for folder in (CSV, FIGS, CROPS):
        folder.mkdir(parents=True, exist_ok=True)
    copied()
    tables = collect()
    figures()
    documents()
    body = numbers(*tables)
    check_text(body, (OUT / "second_freeze_section.md").read_text(encoding="utf-8"))
    q = pd.read_csv(CSV / "fig_qualitative_check.csv").iloc[0]
    head = [
        "GainNet paper inputs. Inria, building IoU (%). Second freeze, designed after the first "
        "test run.", "",
        f"MISMATCHES: {'none' if not mismatches else len(mismatches)} "
        f"({len(checks)} automatic checks)",
        *[f"  {m}" for m in mismatches], "",
        "NOTES",
        "  No new experiment, training or test run. Derived today on CPU from stored per-tile "
        "tables (marked *):",
        "  A1 rows, intervals against the frontier, tables d, e, f, g, and the curve CSVs. "
        "Stored values were reproduced.",
        "  Holm: SB-CF comparisons keep the test run's values; A1 is added to that family; "
        "frontier comparisons use this table's rows.",
        "  The qualitative panels needed predictions that were never saved: that one image was "
        "re-rendered on CPU (stored tiles, frozen weights).",
        "  Table i uses nominal targets (SB-CF 520/665/791 GF); table d uses matched rho (508/640/772 GF).",
        f"  CPU re-render IoU differs from the stored GPU values (2x {q.cpu_render_dense2x_iou:.3f} "
        f"vs {q.stored_dense2x_iou:.3f}, SB-CF {q.cpu_render_sbcf_iou:.3f} vs "
        f"{q.stored_sbcf_iou:.3f}); the figure titles show the stored values.",
        "  These intervals cover image sampling only; one training run per model."]
    (OUT / "NUMBERS.md").write_text("\n".join(head + body) + "\n", encoding="utf-8")
    archive = ROOT / "paper_inputs.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
        for path in sorted(OUT.rglob("*")):
            if path.is_file():
                z.write(path, path.relative_to(ROOT))
    print("lines in NUMBERS.md:", len(head + body))
    print("checks:", len(checks), "mismatches:", mismatches)
    print(archive, archive.stat().st_size)
    if torch.cuda.is_initialized():
        print("WARNING: CUDA was initialised")


if __name__ == "__main__":
    main()
