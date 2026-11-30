## Second freeze: Gate 3 (SB-CF) and Gate 4 (RnP)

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
  the same tiles it changes CV IoU by +0.008, +0.005, +0.003 (needed: 0.3), and entropy-only adaptation is
  as good. Counting its cost, it is far behind SB-CF. RnP was not run on test.
- Section 1.2 says the pipeline is not above the dense models. That was measured at the cost
  of dense 2x. At higher costs the context-free pipeline lies above the dense frontier.

### Pre-registration and decisions

| step | commit | time (local) |
|---|---|---|
| Gate 3 and Gate 4 pre-registered | `7592873` | 2026-11-30 09:25 |
| Gate 3 decision (passed) | `e16e0b5` | 2026-11-30 09:36 |
| RnP config frozen from val | `fee3cc1` | 2026-11-30 09:45 |
| Gate 4 decision (failed) | `b23a9b0` | 2026-11-30 09:52 |
| SB-CF second freeze (`results/final_configs/inria_sbcf.yaml`) | `5054b68` | 2026-11-30 09:54 |
| SB-CF test run, once | `c77967c` | 2026-11-30 09:55 |

Rules and the details fixed where the instruction left them open: `docs/gates.md`.

### Gate 3: val and fold-2 CV

| score | allocation | loco_error | qualifies | cv_iou_mean | cv_max_margin | val_max_margin |
|---|---|---|---|---|---|---|
| a | A2 threshold | 0.2670 | False | 73.23 | 1.00 | 0.87 |
| a | A4 controller, image head | 0.0101 | True | 73.05 | 0.79 | 0.57 |
| a | A7 self-adjusting threshold | 0.2189 | False | 73.21 | 0.93 | 0.86 |
| b | A2 threshold | 0.2389 | False | 73.50 | 1.22 | 0.89 |
| b | A4 controller, image head | 0.0078 | True | 73.38 | 1.06 | 0.54 |
| b | A7 self-adjusting threshold | 0.1842 | False | 73.44 | 1.12 | 0.78 |
| c | A2 threshold | 0.2643 | False | 73.27 | 1.07 | 0.80 |
| c | A4 controller, image head | 0.0073 | True | 73.10 | 0.84 | 0.43 |
| c | A7 self-adjusting threshold | 0.2082 | False | 73.24 | 0.96 | 0.79 |

Chosen by the rule: score (b), the q90 entropy of the 2x output, with
A4 controller, image head. At the reported cost (largest CV margin) of 789.7 GFLOPs: CV
74.12 against a frontier of 73.06 (+1.06, 95%
interval +0.71 to +1.40); val 71.46 against
70.94 (+0.52, only just above the 0.5 bar).
7 of 32 cost points met all conditions. The A2 threshold
had higher margins but did not keep the budget under city shift.

| GFLOPs | val SB-CF | val frontier | val context-free A2 | cv SB-CF | cv frontier | cv context-free A2 |
|---|---|---|---|---|---|---|
| 552 | 70.00 | 69.55 | 69.45 | 72.46 | 71.66 | 71.19 |
| 684 | 70.83 | 70.32 | 71.33 | 73.40 | 72.44 | 73.13 |
| 790 | 71.46 | 70.94 | 72.68 | 74.12 | 73.06 | 74.35 |
| 816 | 71.58 | 71.09 | 73.04 | 74.26 | 73.22 | 74.65 |

The "context-free A2" columns are the 1024-thumbnail pipeline of E9, shown for comparison.

![Gate 3](results/figures/second_freeze_gate3.png)

### Test: SB-CF at the reported cost, 789.7 GFLOPs

**test-unseen** (72 images): SB-CF 66.78

| compared with | its GFLOPs | its IoU | SB-CF minus it | 95% interval | Holm p |
|---|---|---|---|---|---|
| dense frontier (matched cost) | 790 | 65.55 | 1.23 | +0.79 to +1.73 | 0.002 |
| dense 2x | 376 | 62.48 | 4.30 | +3.63 to +5.06 | 0.002 |
| full resolution, context-free | 1322 | 69.50 | -2.73 | -3.31 to -2.17 | 0.002 |
| dense 3x | 1594 | 60.48 | 6.30 | +4.86 to +7.83 | 0.002 |
| coarse 1024 | 44 | 43.13 | 23.65 | +22.31 to +24.82 | 0.002 |
| first-freeze pipeline (context), A4 | 790 | 56.17 | 10.61 | +9.23 to +11.78 | 0.002 |
| first-freeze pipeline (context), A2 | 790 | 59.57 | 7.21 | +6.11 to +8.35 | 0.002 |
| context-free pipeline (E9), A4 | 790 | 63.27 | 3.51 | +2.57 to +4.34 | 0.002 |
| context-free pipeline (E9), A2 | 790 | 68.54 | -1.77 | -2.25 to -0.84 | 0.002 |
| random tiles (reference) | 790 | 64.69 | 2.09 | +1.60 to +2.66 | 0.002 |

**test-seen** (15 images): SB-CF 72.81

| compared with | its GFLOPs | its IoU | SB-CF minus it | 95% interval | Holm p |
|---|---|---|---|---|---|
| dense frontier (matched cost) | 790 | 72.04 | 0.77 | +0.26 to +1.43 | 0.003 |
| dense 2x | 376 | 69.86 | 2.94 | +2.28 to +3.76 | 0.002 |
| full resolution, context-free | 1322 | 74.83 | -2.03 | -2.62 to -1.37 | 0.002 |
| dense 3x | 1594 | 71.58 | 1.23 | +0.11 to +2.43 | 0.078 |
| coarse 1024 | 44 | 61.24 | 11.57 | +9.91 to +13.73 | 0.002 |
| first-freeze pipeline (context), A4 | 790 | 70.97 | 1.83 | +1.00 to +2.45 | 0.003 |
| first-freeze pipeline (context), A2 | 790 | 72.90 | -0.10 | -0.54 to +0.99 | 0.892 |
| context-free pipeline (E9), A4 | 790 | curve ends before this cost | - | - | - |
| context-free pipeline (E9), A2 | 790 | 73.99 | -1.19 | -1.56 to +0.07 | 0.127 |
| random tiles (reference) | 790 | 71.42 | 1.38 | +0.85 to +2.08 | 0.002 |

Paired bootstrap over images (10,000), Holm over the comparisons at each cost. Differences
at other costs, with 95% intervals:

| split | SB-CF minus | 552 GF | 684 GF | 790 GF | 816 GF |
|---|---|---|---|---|---|
| test-unseen | dense frontier | +0.91 (+0.52, +1.38) | +1.22 (+0.75, +1.74) | +1.23 (+0.79, +1.73) | +1.20 (+0.76, +1.68) |
| test-unseen | context-free pipeline, A2 | +0.48 (-0.97, +2.01) | -0.92 (-1.99, +0.29) | -1.77 (-2.25, -0.84) | -1.78 (-2.27, -1.09) |
| test-seen | dense frontier | +0.40 (+0.17, +0.70) | +0.55 (+0.19, +1.16) | +0.77 (+0.26, +1.43) | +0.80 (+0.27, +1.44) |
| test-seen | context-free pipeline, A2 | -0.08 (-1.94, +2.06) | -1.08 (-1.81, +0.86) | -1.19 (-1.56, +0.07) | -1.16 (-1.50, -0.07) |

![test-unseen](results/figures/second_freeze_test-unseen.png)

![test-seen](results/figures/second_freeze_test-seen.png)

Operating point (A4 at tile target 0.31):

| split | tile target | realised | building IoU | refined tiles made worse | small-building recall |
|---|---|---|---|---|---|
| test-unseen | 0.31 | 0.309 | 66.75 | 17.7% | 5.7% |
| test-seen | 0.31 | 0.318 | 72.84 | 6.3% | 28.0% |

| split | city | dense 2x | SB-CF | every tile refined | tiles refined |
|---|---|---|---|---|---|
| test-unseen | tyrol-w | 68.34 | 71.35 | 73.59 | 15% |
| test-unseen | vienna | 61.29 | 65.84 | 68.70 | 47% |
| test-seen | austin | 70.94 | 74.55 | 76.90 | 37% |
| test-seen | chicago | 70.04 | 72.79 | 74.51 | 42% |
| test-seen | kitsap | 60.00 | 61.18 | 63.68 | 17% |

Qualitative example (unseen city, lower-median gain; no RnP panel, since RnP is not run on
test): `results/figures/second_freeze_qualitative.png`.

### Gate 4: RnP (val tuning, fold-2 CV)

Val grid: all 72 configs, none cut; val IoU 68.89 to
70.56, none above SB-CF with the same tiles
(70.57). Chosen: S = 5, L = 0.0001, tau =
0, beta = 0, classifier only. Every config is in
`results/rnp_val_grid.csv`.

| rho | method | CV IoU | GFLOPs | SB-CF at same GFLOPs | difference | damaged % | fixed % |
|---|---|---|---|---|---|---|---|
| 0.1 | (i) SB-CF | 72.20 | 520 | 72.20 | 0.00 | - | - |
| 0.1 | RnP | 72.21 | 1684 | 76.16 | -3.95 | 0.013 | 0.016 |
| 0.1 | (ii) RnP, random tiles | 71.37 | 1684 | 76.16 | -4.79 | 0.015 | 0.016 |
| 0.1 | (iii) entropy adaptation | 72.20 | 1684 | 76.16 | -3.96 | 0.018 | 0.023 |
| 0.2 | (i) SB-CF | 73.27 | 665 | 73.27 | -0.00 | - | - |
| 0.2 | RnP | 73.27 | 1840 | 76.19 | -2.91 | 0.009 | 0.012 |
| 0.2 | (ii) RnP, random tiles | 72.23 | 1840 | 76.19 | -3.96 | 0.013 | 0.015 |
| 0.2 | (iii) entropy adaptation | 73.26 | 1840 | 76.19 | -2.92 | 0.015 | 0.019 |
| 0.3 | (i) SB-CF | 74.12 | 791 | 74.12 | 0.00 | - | - |
| 0.3 | RnP | 74.13 | 1979 | 76.19 | -2.06 | 0.008 | 0.009 |
| 0.3 | (ii) RnP, random tiles | 72.93 | 1979 | 76.19 | -3.25 | 0.013 | 0.014 |
| 0.3 | (iii) entropy adaptation | 74.12 | 1979 | 76.19 | -2.07 | 0.013 | 0.016 |

"damaged" and "fixed": share of pixels outside the refined cores that go from correct to
wrong, or from wrong to correct, relative to the 2x map.

| rho | RnP minus SB-CF (matched cost) | RnP minus (iii) | RnP minus (ii) |
|---|---|---|---|
| 0.1 | -3.95 (-4.47, -3.40) | +0.013 (+0.004, +0.024) | +0.84 (+0.61, +1.10) |
| 0.2 | -2.91 (-3.42, -2.39) | +0.009 (+0.004, +0.016) | +1.05 (+0.78, +1.36) |
| 0.3 | -2.06 (-2.51, -1.64) | +0.006 (+0.002, +0.010) | +1.19 (+0.93, +1.49) |

Cost: one decoder pass is 74.2 GFLOPs (fvcore), so adaptation adds
1188 GFLOPs per image (the pre-registered
rule; an upper bound when only the classifier is adapted). The verdict does not depend on it.

### Time and memory

Batch of 1 image on the RTX 4500 Ada, warm-up, median of 5 passes over the val images;
decoded image in memory to label map in memory; unoptimised research code. This is a new
measurement and not comparable with the table of Section 1.7.

| method | ms per image | peak GPU memory (GiB) |
|---|---|---|
| dense 2x | 95 | 2.86 |
| SB-CF, 31 tiles | 338 | 2.78 |
| RnP, 31 tiles (failed Gate 4) | 510 | 2.78 |
| coarse 1024 + context-free, 56 tiles | 391 | 2.77 |
| first-freeze context pipeline, 56 tiles | 416 | 2.78 |
| full resolution, context-free | 389 | 2.40 |
| dense 3x | 259 | 6.34 |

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
