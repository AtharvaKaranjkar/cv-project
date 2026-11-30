"""Write RESULTS_SUMMARY.md from the saved result files.

    python scripts/make_results_summary.py
Tables are read from results/; the written statements are in this file and must be
checked against the tables whenever a result changes.
"""
import json

import numpy as np
import pandas as pd

from gainnet.evaluation.statistics import iou_metric
from gainnet.tables.schema import load_table
from gainnet.utils import ROOT, atomic_write

R = ROOT / "results"
T, TEST, STRONG = R / "tables", R / "test", R / "strong_base"
SPLITS = [("inria", "test-unseen"), ("inria", "test-seen"), ("deepglobe", "test")]
out = []


def say(text=""):
    out.append(text)


def fmt(value):
    if isinstance(value, (bool, np.bool_)):
        return str(bool(value))
    if isinstance(value, (float, np.floating)):
        if np.isnan(value):
            return ""
        if value != 0 and abs(value) < 0.001:
            return f"{value:.1e}"
        return f"{value:.3f}" if abs(value) < 2 else f"{value:.2f}"
    return str(value).replace("|", "/")


def table(frame, title=None):
    if title:
        say(f"**{title}**")
        say()
    say("| " + " | ".join(map(str, frame.columns)) + " |")
    say("|" + "---|" * len(frame.columns))
    for row in frame.itertuples(index=False):
        say("| " + " | ".join(fmt(v) for v in row) + " |")
    say()


def csv(path, title=None, **kwargs):
    if path.exists():
        table(pd.read_csv(path, **kwargs), title or path.relative_to(ROOT).as_posix())
    else:
        say(f"*Missing: {path.relative_to(ROOT).as_posix()}*")
        say()


def wide(frame, index, columns, value, title, digits=2):
    t = frame.pivot_table(index=index, columns=columns, values=value, sort=False)
    t.columns = [f"{c}" for c in t.columns]
    t = t.reset_index()
    for c in t.columns[len(index) if isinstance(index, list) else 1:]:
        t[c] = t[c].map(lambda v: "" if pd.isna(v) else f"{v:.{digits}f}")
    table(t, title)


# ------------------------------------------------------------------ sections

def dg_dense_sentence():
    path = R / "dg_dense" / "vs_pipeline.csv"
    if not path.exists():
        return "DeepGlobe has no dense comparison (not finished)."
    f = pd.read_csv(path)
    f = f[f.split == "test"].set_index("method")
    parts = []
    for method, short in (("A2 threshold", "A2"), ("A4 controller, image head", "A4")):
        r = f.loc[method]
        parts.append(f"{short} {r.pipeline_miou:.2f} ({r.difference:+.2f}, 95% interval "
                     f"{r.ci_low:+.2f} to {r.ci_high:+.2f}, Holm p {r.p_holm:.3f})")
    oracle = f.loc["A6 oracle allocation"]
    return (f"**DeepGlobe is different.** On test at the cost of the 2x dense model (73 "
            f"GFLOPs, mIoU {f.iloc[0].dense2x_miou:.2f}): " + "; ".join(parts)
            + f". Neither is significant, so the two cannot be told apart; the A6 oracle allocation "
              f"is {oracle.difference:+.2f} (significant), which needs ground truth. On val "
              f"no method differs significantly (dense 2x 73.03, the split its checkpoint "
              f"was picked on). One dense training run, context refiner only.")


def plain_words():
    say("""## 1. Results in plain words

**What the study set out to show did not hold up.** The planned context-conditioned
refiner turned out to be a large weakness, and on Inria a dense model is more efficient
than coarse-select-refine as built here (on DeepGlobe the two cannot be told apart). All Inria numbers
are building IoU.

### 1.1 Context (E9): the coarse context hurts the refiner

| Every tile refined | val | fold-2 CV | test-seen | test-unseen |
|---|---|---|---|---|
| Context refiner (planned design) | 72.71 | 74.54 | 73.65 | 60.12 |
| Context-free refiner | 74.05 | 76.19 | 74.83 | 69.50 |

- Both refiners have the same schedule, data and seed. The context-free one is higher
  everywhere, by 1.2 to 1.6 points on seen cities and **9.4 on unseen cities**. It is
  higher on 82% of unseen-city tiles with a defined IoU (74% on val).
- **At the same tile budget** (20%) the context-free pipeline gains +2.8 (A1), +5.5 (A2),
  +4.2 (A4) and +6.2 (A6) on unseen cities and +0.4 to +0.6 on seen cities, all
  significant after Holm. On val the gains are +0.3 to +0.4 and mostly not significant.
- **Diagnosis: wrong context content causes most of the damage.** The same context
  refiner given uniform (empty) context scores 67.88 on unseen cities, against 60.12 with
  the coarse output and 69.50 context-free. By coarse IoU on the tile, context minus
  context-free is -17.9 points where the coarse model is below 20 and +0.5 where it is
  above 80. About 1.6 points of the unseen gap (0.3 on val) remain with uniform context
  and are not explained.
- **The val numbers already showed the direction** (72.71 against 74.05) before the
  freeze. The context design was kept as planned and E9 was run only after the first test
  run. No setting was tuned on test, but the context-free pipeline is a **post-test
  ablation**, not the pre-specified method.

### 1.2 Dense models against the pipeline

| Dense point | GFLOPs | val | test-seen | test-unseen |
|---|---|---|---|---|
| Coarse, 1024 | 44 | 59.44 | 61.24 | 43.13 |
| Dense 2x | 376 | 68.52 | 69.86 | 62.48 |
| Full resolution, context-free | 1322 | 74.05 | 74.83 | 69.50 |
| Dense 3x | 1594 | 71.10 | 71.58 | 60.48 |

- **Context pipeline (the frozen method):** at the cost of dense 2x it is 9.2 (A2) and
  10.5 (A4) points behind on unseen cities, and 2.4 and 2.5 behind on seen cities
  (significant after Holm for A4 only). Even with every tile refined (1366 GFLOPs) it
  stays below dense 2x on unseen cities.
- **Context-free pipeline:** much closer, still not above at equal cost. Unseen: A2 -2.9
  (significant), A4 -5.4 (significant), A6 oracle -1.3 (not significant). Seen: A2 -1.9,
  A4 -1.8 (neither significant). Its A2 and A4 curves reach the dense-2x IoU at about 480
  to 630 GFLOPs (1.3 to 1.7 times the cost; read off the test curves afterwards), and with
  every tile refined it ends well above dense 2x.
- Dense 3x costs more than full resolution and is below it on val and both test splits; on
  unseen cities it is also below dense 2x.
- """ + dg_dense_sentence() + """

### 1.3 Allocation (how a tile budget is spent over a stream of images)

- **A4 (proposed) does not beat a plain threshold (A2)** at matched budget: -1.24 on
  unseen cities at 20% (significant), -0.14 seen and -0.09 DeepGlobe (not significant).
  With the context-free refiner A4 is also below A2 on unseen cities (54.57 against
  57.12; no interval computed for this pair).
- **A4 beats a fixed per-image budget (A1):** +1.80 unseen, +0.93 seen, +0.86 DeepGlobe,
  all significant. A2 beats A1 by more on unseen cities (+3.04).
- **A4 keeps the overall budget under city shift.** Mixed unseen-city stream at a 20%
  target: realised share off by 0.002 on average, against 0.045 for A2
  (leave-one-city-out: 0.004 against 0.155). It also holds better on DeepGlobe (0.002
  against 0.011). **Not on seen cities**, where A2 is closer (0.005 against 0.012).
  **Not per city:** at 20% A4 spends about 10% on Tyrol and 30% on Vienna (A2: 3.5% and
  45%).
- A7 (self-adjusting threshold) matches A2 on seen cities and DeepGlobe, is 0.21 below it
  on unseen cities, and drifts more from budget than A4 (0.021 unseen).
- The A3 / A4 per-image cap (60% of tiles) ends their curves early: on Inria they do not
  recover 90% of the refine-all gain.

### 1.4 Which signal ranks tiles

- **Learned selectors do not beat entropy on Inria.** On unseen cities the three learned
  selectors are about 0.15 to 0.2 points below entropy q90 (significant for the gain MLP
  and the GainNet variant); on seen cities there is no significant difference. On
  DeepGlobe the gain MLP is +0.23 above raw entropy, not significant after Holm. No
  learned variant passed the cross-validation stop rule, so C5 was not built.
- **The lost-detail cue did not help.** Residual energy alone ranks worse than entropy
  (oracle-gain capture at 20%: 0.66 against 0.70 unseen, 0.64 against 0.81 seen, 0.17
  against 0.37 DeepGlobe). Adding the C1 input to the learned selector left
  cross-validation capture unchanged (0.751 with and without).
- Cross-scale disagreement is +0.59 above entropy q90 on unseen cities at an equal tile
  count, but it needs a second pass that it does not pay for at matched total cost.
- **Simple uncertainty ranks well on Inria** (capture 0.70 unseen, 0.81 seen) and poorly
  on DeepGlobe (0.37), where about 29% of the tiles chosen by entropy get worse when
  refined.

### 1.5 Where refinement gain lives (E12)

- Gain is concentrated: mean tile gain is near zero in the lowest deciles of residual
  energy, gradient coherence and boundary-pixel share and about 0.1 in the highest (unseen
  cities). A cue that follows where gain is on average is still not the best ranker.
- By city: Vienna tiles gain about 7 times more than Tyrol tiles; Kitsap tiles about a
  tenth of Austin or Chicago tiles.
- Building size matters less: mean gain is 0.05 to 0.08 across the size groups (unseen).
- **Most fixed errors are not at edges:** only 10% (unseen) and 29% (seen) of the errors
  that refinement removes lie within 3 px of a building boundary.
- **Small buildings are hardly recovered by any method.** Components under 100 px are
  detected at about 0%; many are label fragments. At 100 to 399 px on unseen cities:
  context refine-all 14%, dense 2x 11%, pipeline (A4, 20%) 8%.

### 1.6 Strong base (2x dense as stage 1)

It failed its pre-registered rule: on val, A4 is at most 0.33 points above the dense line
(0.5 needed). With A2 it would reach 0.62, but the rule named A4. No second freeze; it was
never scored on test. It used the context refiner; a context-free strong base was not
tried.

### 1.7 Wall-clock time (Inria, batch of 1 image)

Coarse 91 ms, dense 2x 136 ms, context pipeline with 10 / 20 / 30 tiles 293 / 342 / 392
ms and every tile 607 ms, full resolution context-free 479 ms, dense 3x 301 ms. **Dense 2x
is faster than every pipeline setting**; the pipeline saves little peak memory (2.4 against
2.9 GiB). This is unoptimised research code.

### 1.8 What the paper can and cannot claim

**Supportable:** (a) within coarse-select-refine, a streaming controller holds an average
tile budget under city shift where a validation threshold overshoots, at a cost in
accuracy per tile; (b) conditioning a refiner on coarse predictions can damage it badly
under domain shift (post-test ablation with a diagnosis); (c) negative results for learned
selection and the lost-detail cue; (d) selective refinement should be compared with a
higher-resolution dense model.

**Not supportable:** that A4 is more accurate than a threshold, that learned selection
beats entropy, that context conditioning helps, or that the pipeline is more efficient
than a dense model (worse on Inria, not distinguishable on DeepGlobe).

**Limits.** One training run per segmenter (selectors: 3 seeds); costs are GFLOPs unless
time is stated; dense points are whole-image passes (tiled inference was not tested);
bootstrap intervals cover image sampling only; the per-city budget behaviour and the
context effect rest on Inria with two unseen cities (no context-free refiner was trained
for DeepGlobe).
""")


def datasets():
    say("## 2. Datasets")
    say()
    say("Inria: 5000 x 5000 images, 100 tiles of 500 px; seen cities Austin, Chicago, Kitsap "
        "(fold-1 39, fold-2 39, val 15, test-seen 15), unseen Tyrol-w and Vienna (test-unseen "
        "72). DeepGlobe: 2448 x 2448, 81 tiles of 272 px (fold-1 260, fold-2 260, val 100, "
        "test 183).")
    say()
    csv(T / "dataset_stats.csv", "Inria class shares (%)")
    csv(T / "dataset_stats_deepglobe.csv", "DeepGlobe class shares (%)")


def hardware():
    say("## 3. Hardware and training times")
    say()
    say("```")
    say((R / "env" / "hardware.txt").read_text(encoding="utf-8", errors="replace").strip())
    say("```")
    say("Shared lab PC. PyTorch 2.14.1+cu130, transformers 5.24.1.")
    say()
    runs = pd.read_csv(R / "runs.csv")
    runs = runs[runs.run_id.str.match(r"(inria|deepglobe)_(coarse|refiner|gate0|dense)")]
    hours = (pd.to_datetime(runs.end_time) - pd.to_datetime(runs.start_time))
    table(pd.DataFrame({"run": runs.run_id, "start": runs.start_time,
                        "hours": hours.dt.total_seconds() / 3600, "status": runs.status}),
          "Segmenter and dense-model training (wall clock)")
    csv(R / "env" / "throughput.csv", "Training throughput measured in Phase 0")
    csv(R / "costs.csv", "Component costs (fvcore GFLOPs; analytic where stated)")


def settings():
    say("## 4. Settings")
    say()
    for name in ("pipeline_inria.yaml", "pipeline_deepglobe.yaml", "budget.yaml",
                 "selector.yaml", "cues.yaml", "datasets.yaml"):
        say(f"**configs/{name}**")
        say("```yaml")
        say((ROOT / "configs" / name).read_text(encoding="utf-8").strip())
        say("```")
    for name in ("inria", "deepglobe"):
        say(f"**results/final_configs/{name}.yaml** (the frozen test configuration)")
        say("```yaml")
        say((R / "final_configs" / f"{name}.yaml").read_text(encoding="utf-8").strip())
        say("```")
    say()


def segmenter_table():
    rows = []
    for dataset in ("inria", "deepglobe"):
        building = 1 if dataset == "inria" else None
        for split, pair in (("val", "A"), ("fold2", "A"), ("fold1", "B")):
            _, a = load_table(ROOT / "gain_tables" / dataset, dataset, split)
            rows.append({"dataset": dataset, "split": split, "pair": pair,
                         "coarse only": float(iou_metric(a["confusion_coarse"].sum(0),
                                                         building)),
                         "refine all": float(iou_metric(a["confusion_refined"].sum(0),
                                                        building))})
    for dataset, split in SPLITS:
        f = pd.read_csv(TEST / f"{dataset}_{split}_ranking.csv")
        metric = "building_iou" if dataset == "inria" else "miou"
        f = f.set_index("method")[metric]
        rows.append({"dataset": dataset, "split": split, "pair": "A",
                     "coarse only": float(f["coarse only"]),
                     "refine all": float(f["refine all"])})
    table(pd.DataFrame(rows), "T1. Segmenters (building IoU for Inria, mIoU for DeepGlobe)")


def test_results():
    say("## 5. Test results (first freeze, run once on 2026-11-29)")
    say()
    segmenter_table()
    for dataset, split in SPLITS:
        d = f"{dataset}_{split}"
        metric = "building_iou" if dataset == "inria" else "miou"
        say(f"### {dataset} {split}")
        say()
        by_seed = pd.read_csv(TEST / f"{d}_ranking_by_seed.csv")
        by_seed = by_seed[by_seed.rho.isin([0.1, 0.2, 0.3, 0.5])]
        g = by_seed.groupby(["method", "rho"], sort=False)[metric]
        stats = pd.DataFrame({"mean": g.mean(), "sd": g.std(), "n": g.size()}).reset_index()
        stats["value"] = [f"{m:.2f} ± {s:.2f}" if n > 1 else f"{m:.2f}"
                          for m, s, n in zip(stats["mean"], stats.sd, stats.n)]
        t = stats.pivot(index="method", columns="rho", values="value")
        t = t.loc[list(dict.fromkeys(stats.method))].reset_index()
        t.columns = ["method"] + [f"rho {c}" for c in t.columns[1:]]
        table(t, "Ranking, fixed per-image budget A1 (mean ± sd over 3 seeds for learned)")
        full = pd.read_csv(TEST / f"{d}_ranking.csv")
        columns = ["method", "gain_capture", "spearman", "damage_rate", "boundary_iou"]
        if dataset == "inria":
            columns.append("small_building_recall")
        table(full[full.rho == 0.2][columns], "At rho 0.2")
        csv(TEST / f"{d}_ranking_bootstrap.csv",
            "Ranking: difference from the chosen signal (95% interval, Holm)")
        mc = pd.read_csv(TEST / f"{d}_matched_cost_signals.csv")
        wide(mc, "signal", "rho", metric, "Signals at matched total GFLOPs")
        am = pd.read_csv(TEST / f"{d}_allocation_matched.csv")
        am["value"] = am[metric]
        wide(am, "method", "rho", "value", "Allocation at matched realised budget")
        wide(am, "method", "rho", "sd_over_orders", "sd over 5 image orders", 3)
        an = pd.read_csv(TEST / f"{d}_allocation_nominal.csv")
        table(an, "Allocation at the nominal target: budget adherence")
        for b in ("A2", "A1"):
            csv(TEST / f"{d}_allocation_bootstrap_vs_{b}.csv",
                f"Allocation: difference from {b} at matched budget")
        bt = pd.read_csv(TEST / f"{d}_budget_to_target.csv")
        wide(bt, "method", "fraction_of_refine_all_gain", "rho_needed",
             "Share of tiles needed to recover a fraction of the refine-all gain", 3)
        if dataset == "inria":
            say(f"Dense points: 2x **{pd.read_csv(TEST / f'{d}_dense2x.csv').iloc[0, 1]:.2f}** "
                f"(376 GFLOPs), full resolution context-free "
                f"**{pd.read_csv(TEST / f'{d}_densefull.csv').iloc[0, 1]:.2f}** (1322 GFLOPs).")
            say()
    csv(TEST / "inria_pipeline_vs_dense.csv", "Inria: pipeline minus dense point at equal cost")


def e12():
    say("## 6. Where refinement gain lives (E12)")
    say()
    for dataset, split in SPLITS:
        d = f"{dataset}_{split}"
        f = pd.read_csv(TEST / f"{d}_e12.csv", dtype={"level": str})
        wide(f, ["factor", "level"], "selector", "capture",
             f"{dataset} {split}: oracle-gain capture at rho 0.2", 2)
        gain = f[f.selector == "gain oracle"][["factor", "level", "tiles", "mean_gain"]]
        table(gain, f"{dataset} {split}: tiles and mean gain per group")
        csv(TEST / f"{d}_e12_boundary_regions.csv", f"{dataset} {split}: boundary regions")


def strong_base():
    say("## 7. Strong base (val-only exploratory; never scored on test)")
    say()
    say("Pre-registered in docs/gates.md before any test run. **Rule not met.** The strong-base "
        "gain tables of the test images were built and not evaluated.")
    say()
    csv(STRONG / "refiner_check_val.csv", "Refiner reuse check (val)")
    csv(STRONG / "dense_points.csv", "Dense points, val and fold-2")
    csv(STRONG / "allocation_vs_dense_line.csv",
        "Strong base against the dense line (difference with 95% interval)")


def e9_section():
    say("## 7b. E9: the pipeline with the context-free refiner")
    say()
    e9 = R / "e9"
    if not (e9 / "free_vs_context.csv").exists():
        say("**Not done.**")
        say()
        return
    say("Completed after the first test run, no setting tuned on test (docs/deviations.md).")
    say()
    csv(e9 / "summary.csv", "Coarse only, refine-all, damage and capture by refiner")
    am = pd.read_csv(e9 / "allocation_matched.csv")
    for split in ["val", "cv", "test-unseen", "test-seen"]:
        part = am[am.split == split].copy()
        wide(part, ["refiner", "method"], "rho", "building_iou",
             f"{split}: building IoU at matched realised budget (0.251 = cost of the 2x "
             "dense model)")
    csv(e9 / "free_vs_context.csv", "Context-free minus context pipeline at the same budget")
    csv(e9 / "vs_dense2x.csv", "Pipelines minus the 2x dense model at equal cost")
    csv(e9 / "allocation_nominal.csv", "Budget adherence at the nominal target")
    csv(e9 / "refine_all_by_context.csv", "Refine-all building IoU by what the refiner is given")
    csv(e9 / "context_by_coarse_iou.csv", "Same tiles, binned by coarse-model IoU on the tile")
    for split in ["test-unseen", "test-seen"]:
        csv(TEST / f"inria_{split}_dense3x.csv", f"3x dense model, {split}")


def dg_dense():
    path = R / "dg_dense" / "vs_pipeline.csv"
    say("## 7c. DeepGlobe 2x dense model (optional)")
    say()
    if path.exists():
        say("B0 on 612 crops of 1224 thumbnails, fold-1, 20,000 iterations; checkpoint picked "
            "on val. Run after the first test run.")
        say()
        csv(path, "Pipeline minus the 2x dense model at equal cost (mIoU)")
    else:
        say("**Not done.**")
        say()


def validation():
    say("## 8. Validation and cross-validation results behind the choices")
    say()
    say("Selector build-up and variant tables are in `results/selector/`; the main ones follow.")
    say()
    for path in [T / "e0_headroom_inria_val.csv", T / "gate1_diagnostics_inria_val.csv",
                 R / "selector" / "baselines_val.csv", R / "selector" / "buildup_val.csv",
                 R / "selector" / "v2_buildup_val.csv", R / "selector" / "v2_variants.csv",
                 R / "selector" / "v2_c1_contribution.csv",
                 R / "selector" / "round2" / "steps.csv",
                 R / "selector" / "round2" / "variants.csv",
                 T / "inria_loco_diagnostic.csv", T / "inria_loco_budget.csv",
                 T / "inria_matched_cost_signals.csv", T / "inria_matched_allocation.csv",
                 T / "inria_matched_vs_a2.csv", T / "inria_matched_vs_a1_val.csv",
                 T / "inria_e6.csv", T / "inria_e6_bootstrap_vs_a1_val.csv",
                 T / "inria_budget_to_target_val.csv", T / "deepglobe_baselines_val.csv",
                 T / "deepglobe_matched_cost_signals.csv", T / "deepglobe_matched_allocation.csv",
                 T / "deepglobe_matched_vs_a2.csv", T / "deepglobe_matched_vs_a1_val.csv",
                 T / "deepglobe_e6.csv", T / "deepglobe_budget_to_target_val.csv"]:
        csv(path)


def timing():
    say("## 9. Wall-clock time and peak memory")
    say()
    path = T / "timing_inria.csv"
    if path.exists():
        say("Batch of 1 image, refiner tiles in batches of 8, 20 warm-up images, GPU "
            "synchronised, median of 5 passes over the 15 val images; disk decoding excluded.")
        say()
        csv(path)
    else:
        say("**Not measured yet.**")
        say()


def figures():
    say("## 10. Figures (results/figures/, each with a CSV of its data)")
    say()
    for name, caption in [
            ("a_iou_vs_gflops", "Building IoU against GFLOPs, val and test-unseen: pipeline "
             "curves and dense points; A4's curve ends where its per-image cap binds."),
            ("b_examples_unseen", "Two unseen-city images chosen by the fixed median rule: "
             "lost detail, tiles chosen by A2 and A4, and errors of coarse, pipeline and "
             "refine-all."),
            ("c_recall_by_size", "Buildings detected by size on test-unseen: coarse, dense 2x, "
             "pipeline (A4, 20%) and refine-all."),
            ("d_budget_adherence_unseen", "Realised against target share of tiles for A2 and "
             "A4 on the unseen cities, per city and together."),
            ("e_entropy_vs_gain", "Tile entropy q90 against refinement gain, val and "
             "test-unseen."),
            ("e_e12_curves", "Oracle-gain capture by residual energy, coherence, boundary "
             "share, building size and city."),
            ("e9_iou_vs_gflops", "Building IoU against GFLOPs on test-unseen and "
             "test-seen: pipeline with and without context, all dense points."),
            ("e9_context_scatter", "Tile building IoU of the context refiner against "
             "the context-free refiner, coloured by coarse-model IoU."),
            ("e9_example_unseen", "One unseen-city image chosen by a fixed rule: image, "
             "coarse, context refined, context-free refined, ground truth, with zoom.")]:
        say(f"- `{name}.png`: {caption}")
    say()


def appendices():
    for title, name in (("11. Gate decisions (docs/gates.md, verbatim)", "gates.md"),
                        ("12. Deviations and bugs (docs/deviations.md, verbatim)",
                         "deviations.md")):
        say(f"## {title}")
        say()
        text = (ROOT / "docs" / name).read_text(encoding="utf-8")
        say("\n".join("##" + line if line.startswith("#") else line
                      for line in text.splitlines()))
        say()


def unfinished():
    say("## 13. Not done")
    say()
    items = ["E3, E4, E5, E10 as test experiments (val / CV only; the selector track was "
             "stopped by its rule)", "C5 (not built: no learned encoder after the stop rule)",
             "E8 robustness and the B2 coarse model",
             "Wall-clock timing on DeepGlobe; DeepGlobe dense points other than 2x",
             "Pair B on test", "UMAP of embeddings (F4) and the pipeline diagram (F1)",
             "Strong base on test (rule not met)", "Literature check (team)"]
    if not (STRONG / "dense_dense3x_val_confusion.csv").exists():
        items.insert(0, "3x dense point (training not finished)")
    if not (T / "timing_inria.csv").exists():
        items.insert(0, "Wall-clock time and peak memory")
    if not (R / "e9" / "free_vs_context.csv").exists():
        items.insert(0, "E9 (context-free refiner)")
    if not (R / "dg_dense" / "vs_pipeline.csv").exists():
        items.insert(0, "DeepGlobe 2x dense model (optional)")
    for item in items:
        say(f"- {item}")


def main():
    say("# GainNet results summary (Team 11, BITS F459)")
    say()
    say("Generated by `scripts/make_results_summary.py`. IoU values are percentages. Inria "
        "metric: building IoU; DeepGlobe: mIoU.")
    say()
    for section in (plain_words, datasets, hardware, settings, test_results, e12, strong_base,
                    e9_section, dg_dense, validation, timing, figures, appendices, unfinished):
        section()
    second = ROOT / "docs" / "second_freeze_section.md"    # make_second_freeze_section.py
    if second.exists():
        out += ["", second.read_text(encoding="utf-8").rstrip()]
    with atomic_write(ROOT / "RESULTS_SUMMARY.md") as tmp:
        tmp.write_text("\n".join(out) + "\n", encoding="utf-8")
    print("wrote RESULTS_SUMMARY.md,", len(out), "lines")


if __name__ == "__main__":
    main()
