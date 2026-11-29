# FREEZE SUMMARY (for team confirmation)

Written 2026-11-29. **No test split has been read for any choice or evaluation.** All numbers
are val or cross-validation (CV, 3 folds of fold-2 images). Val has 15 Inria and 100
DeepGlobe images.

## Verdict in plain words

- **READ FIRST: on Inria val, a single dense pass at 2x beats the whole pipeline at equal
  compute** (68.52 against 65.90 building IoU at 376 GFLOPs; section 5). The pipeline needs
  about 1.5 times the compute to match it. Decide how the paper handles this before
  confirming.
- **Against A2 (fixed threshold) at matched budget: the proposed method does NOT beat it.**
  A4 minus A2 at 20% budget: Inria val -0.23, CV -0.03; DeepGlobe val -0.14, CV +0.13.
  No difference is significant after Holm.
- **On staying on budget under city shift: it does beat A2.** Leave-one-city-out mean
  |realised - target| at 20%: A4 0.004, A2 0.155.
- Against a fixed per-image budget (A1), Inria val, matched budget: +0.45 / +0.98 / +1.43 at
  10 / 20 / 30%, significant after Holm. DeepGlobe val: +0.19 / +0.10 / +0.16, not significant.
- Learned in-image ranking (GainNet C2 / C3, pairwise ranker) does not beat simple signals.

Supportable claim: *within coarse-select-refine, about the same accuracy as a fixed
threshold, with reliable budget control when the city changes.* Not supportable: "more
accurate than a threshold", or "more efficient than a dense model" (section 5).

## 1. Proposed method: A4, streaming controller with image head

| Setting | Inria | DeepGlobe |
|---|---|---|
| Ranking signal | entropy q90 | raw mean entropy |
| Thumbnail long side | 1024 | 612 |
| Tiles per image | 100 (500 px) | 81 (272 px) |
| Segmenters scoring test | pair A | pair A |
| Metric | building IoU | mIoU |

- Targets 0.1, 0.2, 0.3; eta 0.1; at most ceil(0.6 x tiles) tiles per image.
- Per-image gain estimate: ridge regression on pooled coarse features and a 10-bin histogram
  of the signal, fitted on fold-2 images; penalty by leave-one-image-out.
- Per-tile ranking utility: isotonic regression of max(g, 0) on the signal (fold-2 tiles).
- Running mean starts from val; 5 random image orders, results averaged.
- Checkpoint hashes and every other setting: `results/final_configs/*.yaml`.

**How it was chosen** (rule written before A7 was computed, `docs/gates.md`): among A3, A4
and A7, keep those with leave-one-city-out deviation <= 0.02, then take the highest CV IoU.
It replaces the earlier instruction that named A3 as proposed.

## 2. What runs on test

Splits: Inria test-unseen (primary) and test-seen; DeepGlobe test.

- **Signals:** raw entropy, calibrated entropy, entropy q90, margin, cross-scale, RUE-style,
  residual energy. **References:** random, error oracle, gain oracle, coarse only, refine all.
- **Learned:** predicted error MLP, predicted gain MLP (3 seeds); Inria also the best
  learned GainNet variant, **(i) S1** (3 seeds, retrained; val scores identical to the round's).
- **Dense baseline:** Inria B0 coarse at 2048 (fold 1), `inria_dense2x_coarse`; and the context-free full-resolution refiner on every tile
  (`inria_gate0_refiner_nocontext`, val 74.05, about 1322 GFLOPs), added on 2026-11-29
  before the test run (team instruction).
- **Ranking budgets:** 0.1, 0.2, 0.3, 0.5 per image; also at matched total GFLOPs (0.1-0.3).
- **Allocation:** A1, A2, A2 on raw entropy, A3, **A4**, A5, A6, A7 at 0.1, 0.2, 0.3. Matched
  budget IoU, and realised budget at the nominal target (including controller budget
  adherence on test-unseen). A7: K = 0.5 x signal sd (Inria), 1.0 x (DeepGlobe).
- **Also:** budget-to-target, E12 breakdowns, paired bootstrap with Holm.

**Will not run:** C5; E3, E4, E5, E10 as test experiments (val / CV only); E8 robustness; B2
coarse model; the rest of E9; DeepGlobe leave-one-city-out (no cities). E11 figures come afterwards;
wall-clock timing is still to be measured on an idle GPU.

## 3. Evidence behind each choice

### Thumbnail size and Gate 1 (confirmed earlier)
G(640) 25.39, G(1024) 15.15, G(1280) 11.65 -> 1024. H(0.2) = 0.98.
Coarse / refine-all on val: Inria 59.44 / 72.71; DeepGlobe 71.38 / 73.61.

### Ranking signal: capture at matched cost, mean over 0.1-0.3 (chosen on fold-2)

| signal | Inria fold-2 | Inria val | DeepGlobe fold-2 | DeepGlobe val |
|---|---|---|---|---|
| entropy (raw) | 0.753 | 0.807 | **0.417** | 0.341 |
| entropy (calibrated) | 0.748 | 0.792 | 0.414 | 0.339 |
| entropy q90 | **0.761** | 0.809 | 0.389 | 0.299 |
| margin | 0.757 | 0.808 | 0.416 | 0.351 |
| cross-scale | 0.014 | 0.012 | 0.050 | 0.044 |
| RUE-style | 0.698 | 0.756 | 0.354 | 0.329 |
| residual energy | 0.572 | 0.613 | 0.151 | 0.194 |

The cost-free signals are nearly tied; the choice is for definiteness. Cross-scale scores low
only because its second pass uses up the budget.

### Val at 20% budget, fixed per image, extra cost not charged

| method | Inria building IoU | DeepGlobe mIoU |
|---|---|---|
| random | 61.92 | 71.82 |
| entropy (raw) | 63.48 | 72.76 |
| entropy q90 | 63.51 | 72.57 |
| cross-scale | 63.71 | 72.60 |
| predicted error MLP | 63.52 | 72.84 |
| predicted gain MLP | 63.51 | 72.87 |
| (i) S1 | 63.48 | - |
| error oracle | 63.89 | 73.39 |
| gain oracle | 64.41 | 75.37 |

Against the chosen signal (paired bootstrap, Holm), no learned selector and no other
uncertainty or frequency signal is significantly better. Only the oracles are better; on
Inria, residual energy is significantly worse.

### Learned ranking: stop rule (CV capture, pass mark raw entropy + 0.02 = 0.773)
(i) 0.748, (ii) 0.740, R+ 0.751, R- 0.751; raw entropy 0.753. None passes. C1 (R+ against R-)
adds nothing: 0.000 in CV.

### Allocation at matched budget

| Inria, building IoU | val 10 / 20 / 30% | CV 10 / 20 / 30% |
|---|---|---|
| A1 fixed | 61.64 / 63.51 / 65.19 | 62.90 / 65.00 / 66.82 |
| A2 threshold | 62.26 / 64.72 / 66.96 | 63.30 / 65.80 / 68.16 |
| A3 controller | 62.13 / 64.55 / 66.74 | 63.17 / 65.59 / 67.81 |
| **A4** | 62.09 / 64.49 / 66.62 | 63.30 / 65.78 / 68.14 |
| A7 | 62.27 / 64.64 / 66.88 | 63.31 / 65.80 / 68.20 |
| A5 global top-K | 62.27 / 64.74 / 66.97 | 63.37 / 65.79 / 68.17 |
| A6 oracle | 62.47 / 65.10 / 67.45 | 63.86 / 66.66 / 68.98 |

| DeepGlobe, mIoU | val 10 / 20 / 30% | CV 10 / 20 / 30% |
|---|---|---|
| A1 fixed | 72.31 / 72.76 / 73.02 | 69.90 / 70.66 / 71.13 |
| A2 threshold | 72.40 / 73.01 / 73.29 | 70.00 / 70.80 / 71.27 |
| A3 controller | 72.39 / 72.90 / 73.28 | 70.04 / 70.86 / 71.29 |
| **A4** | 72.50 / 72.87 / 73.18 | 70.14 / 70.93 / 71.31 |
| A7 | 72.35 / 72.97 / 73.31 | 70.01 / 70.84 / 71.31 |
| A5 global top-K | 72.41 / 73.02 / 73.29 | 69.99 / 70.79 / 71.29 |
| A6 oracle | 73.62 / 74.10 / 74.29 | 71.58 / 72.35 / 72.64 |

### Budget under city shift (Inria, leave-one-city-out)

| method | mean abs deviation at 10 / 20 / 30% | realised at a 20% target: Austin / Chicago / Kitsap |
|---|---|---|
| A2 | 0.133 / 0.155 / 0.218 | 21% / 48% / 3% |
| A3 | 0.005 / 0.009 / 0.015 | 20% / 21% / 19% |
| **A4** | 0.002 / 0.004 / 0.006 | 20% / 20% / 20% |
| A7 | 0.092 / 0.114 / 0.168 | 21% / 37% / 4% |

### Budget needed for 50 / 75 / 90% of the refine-all gain (val)

| method | Inria | DeepGlobe |
|---|---|---|
| A1 | 36 / 60 / 77% | 14 / 31 / 44% |
| A2 | 26 / 42 / 55% | 11 / 22 / 34% |
| A4 | 28 / 52 / never | 10 / 26 / 41% |

### DeepGlobe differs from Inria
Refinement damages 15% of DeepGlobe val tiles (Inria 1.1%) and helps 27% (Inria 71%).
Entropy correlates weakly with gain (0.11; Inria 0.72), and the gain oracle is 2.6 mIoU points
above raw entropy at 20% (Inria 0.9 building IoU points above q90).

## 4. Limits to state in the paper

- Leave-one-city-out shifts only the budget calibration: the segmenters saw all three cities.
- A4's image head is fitted on 39 Inria images, has no learned tile embedding, and A4 was on
  the plan's cut list.
- A3 also met the budget rule; A4 won on CV by 0.19 points.
- A4 cannot reach 90% of the Inria gain because of the 60% per-image cap.
- A7's K was chosen on CV, so its CV number is slightly optimistic.
- On test, thresholds are set on val; the val numbers above used fold-2 tiles instead.

## 5. 2x dense baseline (E2), Inria val

SegFormer-B0 coarse model, fold 1, whole 2048 thumbnail at inference (trained on 1024 crops
of it, 20,000 iterations). Costs are model GFLOPs per image.

| model | val building IoU | GFLOPs |
|---|---|---|
| coarse only (1024) | 59.44 | 44 |
| **2x dense** | **68.52** | **376** |
| pipeline, A2 threshold, rho 0.251 | 65.90 | 376 |
| pipeline, A4 (proposed), rho 0.251 | 65.61 | 376 |
| pipeline, A1 fixed, rho 0.251 | 64.34 | 376 |
| pipeline, A6 oracle allocation, rho 0.251 | 66.29 | 376 |
| pipeline, gain oracle per image, rho 0.251 | 65.34 | 376 |
| refine all (full resolution) | 72.71 | 1366 |

Cost for the pipeline to reach 68.52: A2 552 GFLOPs (rho 0.385), A4 594 (rho 0.416),
A1 744 (rho 0.530), A6 oracle allocation 520 (rho 0.360).

- At the budgets in this study (rho up to about 0.35), **the pipeline is less accurate than
  simply running the coarse architecture at twice the size**, even with oracle allocation.
- The pipeline still reaches higher accuracy than the dense model at larger budgets (refine
  all: 72.71).
- Limits: one training run; 15 val images; the dense checkpoint was picked on val (the last
  checkpoint, 68.34, gives the same conclusion); GFLOPs, not wall-clock time or memory; no
  DeepGlobe counterpart was trained.

## 6. To confirm

If the team confirms, the test run is (once, about an hour, estimate):

    .venv\Scripts\python scripts\test_run.py inria --approved-by-team
    .venv\Scripts\python scripts\test_run.py deepglobe --approved-by-team

No setting changes afterwards. If it stops partway, built tile tables are reused; rerun with
`--rerun` after recording the reason.

## 7. Added after the first test run (2026-11-29T09:20)

- The first freeze was run once on test on 2026-11-29 (`results/test/`).
- **No second freeze.** The pre-registered strong-base success rule was not met
  (`docs/gates.md`). Nothing in sections 1 to 6 was changed after the test run.
