"""Write the second-freeze section of RESULTS_SUMMARY.md from the committed CSVs.

    python scripts/make_second_freeze_section.py
Replaces everything from the section heading to the end of RESULTS_SUMMARY.md.
"""
import json
import subprocess

import numpy as np
import pandas as pd

from gainnet.budget.matched import interpolate
from gainnet.utils import ROOT

HEAD = "## Second freeze: Gate 3 (SB-CF) and Gate 4 (RnP)"
S = ROOT / "results" / "second_freeze"
T = ROOT / "results" / "test_second_freeze"
COSTS = [551.8, 684.0, 789.7, 816.1]


def md(frame, digits=2):
    def cell(v):
        if isinstance(v, (float, np.floating)):
            return "-" if np.isnan(v) else f"{v:.{digits}f}"
        return str(v)
    lines = ["| " + " | ".join(frame.columns) + " |", "|" + "---|" * len(frame.columns)]
    return "\n".join(lines + ["| " + " | ".join(cell(v) for v in row) + " |"
                              for row in frame.itertuples(index=False)])


def commit(short):
    return subprocess.run(["git", "log", "-1", "--format=%ad", "--date=format:%Y-%m-%d %H:%M",
                           short], cwd=ROOT, capture_output=True, text=True,
                          check=True).stdout.strip()


def test_table(split):
    f = pd.read_csv(T / f"inria_{split}_sbcf_vs.csv")
    f = f[f.reported_point]
    rows = []
    for r in f.itertuples():
        reached = not np.isnan(r.difference)
        rows.append({"compared with": r.other, "its GFLOPs": f"{r.other_gflops:.0f}",
                     "its IoU": r.other_iou if reached else "curve ends before this cost",
                     "SB-CF minus it": r.difference,
                     "95% interval": (f"{r.ci_low:+.2f} to {r.ci_high:+.2f}" if reached else "-"),
                     "Holm p": f"{r.p_holm:.3f}" if reached else "-"})
    return f.sbcf_iou.iloc[0], md(pd.DataFrame(rows))


def frontier_by_cost():
    rows = []
    for split in ("test-unseen", "test-seen"):
        f = pd.read_csv(T / f"inria_{split}_sbcf_vs.csv")
        for name, short in (("dense frontier (matched cost)", "dense frontier"),
                            ("context-free pipeline (E9), A2", "context-free pipeline, A2")):
            g = f[f.other == name].sort_values("gflops")
            rows.append({"split": split, "SB-CF minus": short,
                         **{f"{r.gflops:.0f} GF": f"{r.difference:+.2f} ({r.ci_low:+.2f}, "
                            f"{r.ci_high:+.2f})" for r in g.itertuples()}})
    return md(pd.DataFrame(rows))


def val_cv():
    m = pd.read_csv(S / "gate3_margins.csv")
    curves = pd.read_csv(ROOT / "results" / "e9" / "curves.csv")
    rows = []
    for cost in COSTS:
        j = (m.gflops - cost).abs().idxmin()
        grid = m.gflops.to_numpy()
        row = {"GFLOPs": f"{cost:.0f}"}
        for split, key in (("val", "val"), ("cv", "cv")):
            iou = float(np.interp(cost, grid, m[f"{key}_iou"]))
            front = float(np.interp(cost, grid, m[f"{key}_frontier"]))
            g = curves[(curves.split == split) & (curves.refiner == "context-free")
                       & (curves.method == "A2 threshold")]
            other = float(interpolate(g.rho_realised, g.building_iou,
                                      [(cost - 43.977) / 1321.71776])[0])
            row.update({f"{split} SB-CF": iou, f"{split} frontier": front,
                        f"{split} context-free A2": other})
        rows.append(row)
        del j
    return md(pd.DataFrame(rows))


def main():
    d = json.loads((S / "gate3_decision.json").read_text())
    chosen = json.loads((S / "rnp_chosen.json").read_text())
    margins = pd.read_csv(S / "gate3_margins.csv")
    report = margins.loc[margins.cv_margin.idxmax()]
    candidates = pd.read_csv(S / "gate3_candidates.csv")[
        ["score", "allocation", "loco_error", "qualifies", "cv_iou_mean", "cv_max_margin",
         "val_max_margin"]]
    candidates["loco_error"] = candidates.loco_error.map("{:.4f}".format)
    rnp = pd.read_csv(S / "rnp_cv_summary.csv")
    names = {"sbcf": "(i) SB-CF", "rnp": "RnP", "random": "(ii) RnP, random tiles",
             "tent": "(iii) entropy adaptation"}
    rnp_rows = pd.DataFrame({
        "rho": rnp.rho.map("{:g}".format), "method": rnp.method.map(names),
        "CV IoU": rnp.building_iou, "GFLOPs": rnp.gflops.map("{:.0f}".format),
        "SB-CF at same GFLOPs": rnp.sbcf_at_same_cost, "difference": rnp.minus_sbcf,
        "damaged %": rnp.damage_rate_pct.map(lambda v: "-" if np.isnan(v) else f"{v:.3f}"),
        "fixed %": rnp.fixed_rate_pct.map(lambda v: "-" if np.isnan(v) else f"{v:.3f}")})
    r = rnp[rnp.method == "rnp"]
    gate_rows = pd.DataFrame({
        "rho": r.rho.map("{:g}".format),
        "RnP minus SB-CF (matched cost)": [f"{a:+.2f} ({b:+.2f}, {c:+.2f})" for a, b, c in
                                           zip(r.minus_sbcf, r.minus_sbcf_low,
                                               r.minus_sbcf_high)],
        "RnP minus (iii)": [f"{a:+.3f} ({b:+.3f}, {c:+.3f})" for a, b, c in
                            zip(r.minus_tent, r.minus_tent_low, r.minus_tent_high)],
        "RnP minus (ii)": [f"{a:+.2f} ({b:+.2f}, {c:+.2f})" for a, b, c in
                           zip(r.minus_random, r.minus_random_low, r.minus_random_high)]})
    p = rnp.pivot(index="rho", columns="method", values="building_iou")
    same = ", ".join(f"{p.rnp[i] - p.sbcf[i]:+.3f}" for i in p.index)
    grid = pd.read_csv(ROOT / "results" / "rnp_val_grid.csv")
    timing = pd.read_csv(S / "timing.csv")[["method", "ms_per_image", "peak_memory_gib"]]
    timing["ms_per_image"] = timing.ms_per_image.map("{:.0f}".format)
    operating = pd.concat([pd.read_csv(T / f"inria_{s}_sbcf_operating.csv")
                           for s in ("test-unseen", "test-seen")])
    operating = pd.DataFrame({
        "split": operating.split, "tile target": operating.target.map("{:g}".format),
        "realised": operating.rho_realised.map("{:.3f}".format),
        "building IoU": operating.building_iou,
        "refined tiles made worse": operating.tile_damage_rate.map("{:.1%}".format),
        "small-building recall": operating.small_building_recall.map("{:.1%}".format)})
    city = pd.concat([pd.read_csv(T / f"inria_{s}_sbcf_by_city.csv")
                      for s in ("test-unseen", "test-seen")])
    city["share_refined"] = city.share_refined.map("{:.0%}".format)
    unseen_iou, unseen = test_table("test-unseen")
    seen_iou, seen = test_table("test-seen")

    text = f"""{HEAD}

**Everything in this section is a second freeze, designed after the first test run.** The
test splits had already been scored, so these are not first-look test results. Inria only,
building IoU (%). No new model was trained.

### What worked and what did not

- **SB-CF passed its gate and held on test.** Running the 2x dense model everywhere and
  re-segmenting the most uncertain tiles with the context-free refiner is above the dense
  models at the same GFLOPs: on val, fold-2 CV and both test splits.
- **It is not the best selective method measured here.** The older pipeline (1024 thumbnail
  plus context-free refiner, a post-test ablation) with a plain threshold (A2) scores higher
  than SB-CF at the reported cost on both test splits (significantly on unseen cities).
  With the budget-keeping controller (A4) it is the other way round on unseen cities. So the
  gain against the dense models does not show that a stronger first stage is needed. This
  comparison was not part of the Gate 3 rule.
- **It is not faster.** SB-CF takes longer per image than the dense 2x model and not much
  less than refining every tile.
- **RnP did not work.** Adapting the 2x decoder on the refined tiles moves the 2x output
  towards the refiner on those tiles, but this does not carry over to other pixels. With
  the same tiles it changes CV IoU by {same} (needed: 0.3), and entropy-only adaptation is
  as good. Counting its cost, it is far behind SB-CF. RnP was not run on test.
- Section 1.2 says the pipeline is not above the dense models. That was measured at the cost
  of dense 2x. At higher costs the context-free pipeline lies above the dense frontier.

### Pre-registration and decisions

| step | commit | time (local) |
|---|---|---|
| Gate 3 and Gate 4 pre-registered | `7592873` | {commit('7592873')} |
| Gate 3 decision (passed) | `e16e0b5` | {commit('e16e0b5')} |
| RnP config frozen from val | `fee3cc1` | {commit('fee3cc1')} |
| Gate 4 decision (failed) | `b23a9b0` | {commit('b23a9b0')} |
| SB-CF second freeze (`results/final_configs/inria_sbcf.yaml`) | `5054b68` | {commit('5054b68')} |
| SB-CF test run, once | `c77967c` | {commit('c77967c')} |

Rules and the details fixed where the instruction left them open: `docs/gates.md`.

### Gate 3: val and fold-2 CV

{md(candidates)}

Chosen by the rule: score ({d['score']}), the q90 entropy of the 2x output, with
{d['allocation']}. At the reported cost (largest CV margin) of {report.gflops:.1f} GFLOPs: CV
{report.cv_iou:.2f} against a frontier of {report.cv_frontier:.2f} ({report.cv_margin:+.2f}, 95%
interval {report.cv_ci_low:+.2f} to {report.cv_ci_high:+.2f}); val {report.val_iou:.2f} against
{report.val_frontier:.2f} ({report.val_margin:+.2f}, only just above the 0.5 bar).
{int(margins.passes.sum())} of {len(margins)} cost points met all conditions. The A2 threshold
had higher margins but did not keep the budget under city shift.

{val_cv()}

The "context-free A2" columns are the 1024-thumbnail pipeline of E9, shown for comparison.

![Gate 3](results/figures/second_freeze_gate3.png)

### Test: SB-CF at the reported cost, 789.7 GFLOPs

**test-unseen** (72 images): SB-CF {unseen_iou:.2f}

{unseen}

**test-seen** (15 images): SB-CF {seen_iou:.2f}

{seen}

Paired bootstrap over images (10,000), Holm over the comparisons at each cost. Differences
at other costs, with 95% intervals:

{frontier_by_cost()}

![test-unseen](results/figures/second_freeze_test-unseen.png)

![test-seen](results/figures/second_freeze_test-seen.png)

Operating point (A4 at tile target 0.31):

{md(operating)}

{md(city.rename(columns={'dense2x_iou': 'dense 2x', 'sbcf_iou': 'SB-CF',
                         'every_tile_iou': 'every tile refined',
                         'share_refined': 'tiles refined'}))}

Qualitative example (unseen city, lower-median gain; no RnP panel, since RnP is not run on
test): `results/figures/second_freeze_qualitative.png`.

### Gate 4: RnP (val tuning, fold-2 CV)

Val grid: all {len(grid)} configs, none cut; val IoU {grid.val_iou.min():.2f} to
{grid.val_iou.max():.2f}, none above SB-CF with the same tiles
({grid.sbcf_same_tiles_iou.iloc[0]:.2f}). Chosen: S = {chosen['S']}, L = {chosen['lr']:g}, tau =
{chosen['tau']:g}, beta = {chosen['beta']:g}, {chosen['params']} only. Every config is in
`results/rnp_val_grid.csv`.

{md(rnp_rows)}

"damaged" and "fixed": share of pixels outside the refined cores that go from correct to
wrong, or from wrong to correct, relative to the 2x map.

{md(gate_rows)}

Cost: one decoder pass is {chosen['decoder_gflops']:.1f} GFLOPs (fvcore), so adaptation adds
{(3 * chosen['S'] + 1) * chosen['decoder_gflops']:.0f} GFLOPs per image (the pre-registered
rule; an upper bound when only the classifier is adapted). The verdict does not depend on it.

### Time and memory

Batch of 1 image on the RTX 4500 Ada, warm-up, median of 5 passes over the val images;
decoded image in memory to label map in memory; unoptimised research code. This is a new
measurement and not comparable with the table of Section 1.7.

{md(timing.rename(columns={'ms_per_image': 'ms per image',
                           'peak_memory_gib': 'peak GPU memory (GiB)'}))}

### Reproduction and demo

`scripts/reproduce_main_table.py --splits val` rebuilds the tables from checkpoints and raw
data and agrees with the committed CSVs with zero difference; the test mode was rehearsed
on val images but not run on test. `demo.py` takes about 0.4 to 0.55 s per image on the GPU
and 9 s on the CPU (SB-CF); see `docs/DEMO.md`. Released checkpoints and their SHA-256 are
listed in `README.md` (the download link is still a placeholder).

### Limits

One training run per model; the same test splits a second time; bootstrap intervals cover
image sampling only; costs are GFLOPs unless time is stated; the dense frontier is built
from whole-image passes joined by straight lines. The optional DeepGlobe study was not run
(there is no context-free DeepGlobe refiner and nothing new was to be trained).
"""
    path = ROOT / "RESULTS_SUMMARY.md"
    old = path.read_text(encoding="utf-8")
    old = old.split(HEAD)[0].rstrip() + "\n\n"
    note = ("> A second freeze, designed after the first test run, was added later: see the last "
            "section.\n> It changes how Sections 1.2, 1.6 and 1.8 should be read.\n")
    if note not in old:
        title, rest = old.split("\n", 1)
        old = title + "\n\n" + note + rest
    path.write_text(old + text, encoding="utf-8")
    (ROOT / "docs" / "second_freeze_section.md").write_text(text, encoding="utf-8")
    print(text[:6000])


if __name__ == "__main__":
    main()
