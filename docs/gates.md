
## Gate 0 (2026-11-28T03:28)

Refine-all (context-free) building IoU on val: 74.05

| s | coarse IoU | G(s) |
|---|---|---|
| 640 | 48.66 | 25.39 |
| 1024 | 58.90 | 15.15 |
| 1280 | 62.39 | 11.65 |

Rule gives thumbnail long side **1024**.
Waiting for confirmation: set `inria.thumbnail_long_side` in `configs/datasets.yaml`.

Confirmed by the team on 2026-11-28: thumbnail long side 1024.

## Gate 1 (E0) (2026-11-28T16:15)

```
 rho  coarse_only  refine_all  random_mean  random_sd  entropy_calibrated  error_oracle  gain_oracle  gain_oracle_positive_only
0.05        59.44       72.71        60.05       0.06               60.57         60.83        61.13                      61.13
0.10        59.44       72.71        60.67       0.08               61.55         61.95        62.35                      62.35
0.20        59.44       72.71        61.92       0.10               63.43         63.89        64.41                      64.41
0.30        59.44       72.71        63.17       0.12               65.15         65.63        66.20                      66.20
0.50        59.44       72.71        65.82       0.14               68.09         68.53        69.10                      69.10
```
H(0.2) = 0.98 IoU points -> **Full plan, emphasis on C3, C4, E12 and transfer**
Gain oracle minus error oracle at 0.2: 0.53
(Gain oracle restricted to positive gains: 64.41)
Waiting for confirmation.

**Confirmed by the team on 2026-11-28, as written:** H(0.2) = 0.98, band 0.3 to 1.0,
"Full plan, with the paper's emphasis on C3 (damage), C4 (budget adherence), E12 and
transfer".

E0 settings, checked on 2026-11-28: the `entropy_calibrated` column is the mean
temperature-calibrated entropy (T = 1.597, pair A), and every row used a fixed per-image
budget of round(rho x 100) tiles. Rerunning the entropy, error-oracle and gain-oracle
columns through A1 gives identical values, so nothing was recomputed.

## Gate 1 diagnostics (2026-11-28T16:50)

**Diagnostics only. They do not change Gate 1.** Val split, building IoU.

| selection | 10% | 20% | 50% |
|---|---|---|---|
| gain oracle, A1 per image | 62.35 | 64.41 | 69.10 |
| IoU-greedy oracle, per image | 62.36 | 64.45 | 69.14 |
| IoU-greedy oracle, global | 63.19 | 65.90 | 71.44 |
| entropy, A1 per image | 61.55 | 63.43 | 68.09 |
| entropy, A5 global top-K | 62.23 | 64.68 | 70.62 |
| entropy, A6 oracle allocation | 62.52 | 65.12 | 70.92 |
| gain oracle, A5 global top-K | 63.14 | 65.85 | 71.40 |
| gain oracle, A6 oracle allocation | 63.14 | 65.85 | 71.40 |

Selections that used less than the budget: gain oracle, A1 per image at 50% used 44.4%; IoU-greedy oracle, per image at 50% used 44.4%.
A1, A5 and A6 skip utilities <= 0. A6 maximises the sum of g_t, not IoU.
The IoU-greedy oracle is a greedy search, not a proven optimum.

### Finding: refinement rarely damages a tile

Damage is g < -0.001 (the plan's threshold). The last column counts any g < 0.

| split | tiles | damage | neutral | help | any g < 0 |
|---|---|---|---|---|---|
| val | 1500 | 1.13% (17) | 27.53% | 71.33% | 1.73% |
| fold1 | 3900 | 3.67% (143) | 14.62% | 81.72% | 5.21% |
| fold2 | 3900 | 2.28% (89) | 15.03% | 82.69% | 3.46% |
| training pool | 7800 | 2.97% (232) | 14.82% | 82.21% | 4.33% |

## Selector ranking: final round (2026-11-28T18:48)

**Negative result: learned in-image ranking (GainNet C2 / C3 and the pairwise ranker) does not beat raw entropy.** Pre-set stop rule of the final selector round (docs/deviations.md). Training pool and val only; no test data.

Pass mark: CV capture on fold-2 images >= raw entropy (0.753) + 0.02.

| variant | CV capture mean +/- sd | val capture | passes |
|---|---|---|---|
| (i) | 0.748 +/- 0.001 | 0.810 | no |
| (ii) | 0.740 +/- 0.003 | 0.814 | no |
| R+ (with C1) | 0.751 +/- 0.005 | 0.809 | no |
| R- (without C1) | 0.751 +/- 0.005 | 0.808 | no |

Raw entropy: CV images 0.753, val 0.807.

No further selector variants are run. In-image ranking is frozen to the best simple signal at matched cost (capture, mean over rho 0.1, 0.2, 0.3):

| signal | fold-2 images | val |
|---|---|---|
| entropy (raw) | 0.753 | 0.807 |
| entropy (calibrated) | 0.748 | 0.792 |
| entropy q90 | 0.761 | 0.809 |
| margin | 0.757 | 0.808 |
| cross-scale | 0.014 | 0.012 |
| RUE-style | 0.698 | 0.756 |
| residual energy | 0.572 | 0.613 |

**Frozen ranking signal: entropy q90.** The differences among the cost-free signals are small; this is a choice for definiteness, not a shown advantage.

## C5 not built (team decision, 2026-11-28)

C5 will not be built. After the stop rule of the final selector round there is no learned
encoder to apply it to: in-image ranking is a fixed, untrained signal. Gate 2's rule
(build C5 if the relative drop is at least 10 percent) is therefore not applied. A
leave-one-city-out comparison is still run as a diagnostic, and the controller's budget
adherence on test-unseen stays in the test run.

## Rule for the proposed allocation method (fixed before A7 was computed, 2026-11-28)

Written after the val / CV results of A1 to A6 had been seen, and before A7 existed.

Among **A3, A4 and A7**, keep those whose leave-one-city-out mean |realised - target| is
at most **0.02** at target 0.2. Of these, choose the one with the highest mean CV building
IoU at matched realised rho = 0.2. If none qualifies, choose the one with the smallest
deviation. **A2 stays a baseline in all cases.** The rule is applied on Inria.

## Proposed allocation method (2026-11-28T20:36)

| method | LOCO mean abs deviation at 0.2 | qualifies (<= 0.02) | CV IoU at matched 0.2 |
|---|---|---|---|
| A3 controller | 0.0095 | yes | 65.59 |
| A4 controller, image head | 0.0039 | yes | 65.78 |
| A7 self-adjusting threshold | 0.1140 | no | 65.80 |
| A2 threshold (baseline) | 0.1546 | - | 65.80 |

**Proposed method by the rule: A4 controller, image head.**

## Strong-base study: pre-registration (2026-11-29T08:12, team instruction, before any test run)

Written before any test image has been scored for any method. Known when it was written:
all val / CV results of the first freeze, including that the 2x dense B0 (68.52) beats the
coarse-1024 pipeline at equal cost, and the Gate 0 val value of the context-free refiner
on every tile (74.05). Inria only.

**Pipeline.** Stage 1: the 2x dense B0 (`inria_dense2x_coarse`, fold 1) over the whole
image at long side 2048. Tiles ranked by entropy q90 of the stage-1 output. Allocation A4
(A1, A2 and A7 also reported). Refiner: full-resolution context refiner on 500-px tiles
with a 70-px border.

**Refiner rule.** Reuse `inria_refiner_A` with stage-1 probabilities as context if its
val refine-all building IoU is at least **72.2**. Otherwise retrain a context refiner on
fold 1 with stage-1 context.

**Dense reference points** (all trained on fold 1): thumbnail coarse (1024), 2x (2048),
3x (3072; B0 trained on 1024-px crops, same recipe as 2x) and full resolution (the
context-free refiner `inria_gate0_refiner_nocontext` on every tile). If the refiner has
to be retrained, 3x is not trained and the line runs from 2x to full resolution.

**Success rule.** On val building IoU against GFLOPs, strong base (A4) lies above the
straight line joining the neighbouring dense points by at least **0.5 IoU** at one or more
budgets, with the same sign on fold-2 images. If it succeeds, strong base becomes the
proposed method in a second freeze. Either way, all results are reported.

**Details fixed here, where the instruction leaves them open**

| Item | Definition |
|---|---|
| Budgets | Realised rho = 0.1, 0.2, 0.3, 0.5; IoU by interpolating the IoU-versus-realised-rho curve (mean over 5 image orders) |
| "Same sign" | The strong-base minus line difference is also positive on fold-2 at the same budget where val shows at least +0.5 |
| GFLOPs of a strong-base point | stage-1 pass + rho x 100 x one refiner tile |
| Neighbouring dense points | The dense points next below and next above that cost, measured on the same split |
| Fitting for val | Isotonic estimate, A4 head, thresholds, tau0 and running-mean start from fold-2 tables |
| Fitting for fold-2 | The same quantities by 3-fold cross-validation over whole fold-2 images |
| Fitting for test (only after a second freeze) | Isotonic estimate and head on fold-2; thresholds, tau0 and running-mean start from val |
| Controller and A7 | eta 0.1, k_max 0.6, 5 image orders; A7 multiplier 0.5 (as the first freeze) times the sd of entropy q90 over fold-2 tiles (no fold-1 table is built: stage 1 was trained on fold 1) |
| Stage-1 temperature | Fitted on val as for the other coarse models; entropy q90 as the table builder defines it |

**What a second freeze would mean.** It is a second pass over the same test splits, after
the first freeze's test results have been seen. The design, the rule and the details above
are fixed now so that those results cannot shape them. The paper must say that strong base
was pre-registered after the val dense-baseline result and tested second.

## Strong-base success rule (2026-11-29T09:20): NOT MET

| split | rho | GFLOPs | strong base (A4) | dense line | difference | 95% interval |
|---|---|---|---|---|---|---|
| val | 0.1 | 508 | 69.52 | 69.29 | +0.23 | [+0.06, +0.48] |
| val | 0.2 | 640 | 70.39 | 70.06 | +0.33 | [+0.02, +0.74] |
| val | 0.3 | 772 | 71.15 | 70.83 | +0.32 | [-0.08, +0.83] |
| val | 0.5 | 1036 | 72.21 | 72.38 | -0.17 | [-0.50, +0.13] |
| fold2 | 0.1 | 508 | 71.93 | 71.41 | +0.53 | [+0.32, +0.77] |
| fold2 | 0.2 | 640 | 72.86 | 72.18 | +0.68 | [+0.38, +1.02] |
| fold2 | 0.3 | 772 | 73.70 | 72.96 | +0.74 | [+0.38, +1.13] |
| fold2 | 0.5 | 1036 | 74.75 | 74.51 | +0.24 | [-0.10, +0.60] |

On val the largest difference is +0.33 (rho 0.2), below the pre-registered 0.5. **No
second freeze; strong base is not run on test** and is reported as val-only exploratory.

Stated for completeness, not used for the decision: with the A2 threshold instead of A4,
strong base is +0.51 (rho 0.2), +0.62 (0.3) and +0.62 (0.5) above the line on val and
+0.77, +0.89, +0.66 on fold-2. The rule was fixed for A4 and is not changed.

The 3x dense point cannot change the verdict: it costs 1594 GFLOPs, more than full
resolution (1322), so it neighbours no strong-base budget. The verdict was therefore
taken before 3x training finished.

# SECOND FREEZE, DESIGNED AFTER THE FIRST TEST RUN

Everything below this line is a "second freeze, designed after the first test run". Test
splits were already scored in the first freeze (and again for E9 and the 3x dense point).

## Gate 3 and Gate 4: pre-registration (2026-11-30T09:25, team instruction, before any Gate 3/4 number)

Known when this was written: all first-freeze val / CV / test results, E9 (context-free
refiner), the dense points on all splits, and the strong-base study with the context
refiner (not met; with A2 it was +0.62 on val above the dense line). No SB-CF or RnP number
existed. The two gates are the team's text, unchanged.

### Gate 3, SB-CF (strong-base, context-free selective refinement)

- Stage 1: dense 2x model over the whole image = base map. Refiner: context-free refiner on 500-px tiles, 70-px border; refined tile cores replace the base map.
- Tile score candidates: (a) cross-scale disagreement = fraction of tile pixels whose class differs between the 1024 thumbnail model and the 2x model; (b) q90 entropy of the 2x output; (c) mean of rank-normalised (a) and (b). Random = reference only.
- Allocation candidates: A2 val threshold, A7 self-correcting threshold, A4 controller (image head refitted on fold-2 SB-CF tables). Keep those with leave-one-city-out budget error <= 0.02 at rho=0.2; among them choose the highest fold-2 CV IoU at matched cost.
- Cost C = 376 + 44 (only if score uses the thumbnail) + k x 13.22 GFLOPs.
- Dense frontier = upper envelope of dense points (1024: 44 GF; 2x: 376; full-res context-free: 1322; 3x: 1594), linear between points.
- SUCCESS: chosen SB-CF is >= 0.5 building IoU above the frontier at >= 1 matched cost in [450, 1300] GFLOPs on BOTH val and fold-2 CV, and the paired bootstrap 95% CI over the 39 fold-2 images excludes zero at that cost. Reported cost point chosen by CV only.

### Gate 4, RnP (Refine-and-Propagate: refined tiles as per-image test-time supervision)

- Start from SB-CF at the Gate 3 chosen score/allocation (if Gate 3 fails, use score (a) with A2 anyway).
- After refining the selected tiles of an image, freeze the 2x encoder, cache its features once, and adapt ONLY the 2x decoder (SegFormer all-MLP head) on this image for S steps with Adam (lr L). Target = context-free refiner softmax on the refined tile cores, downsampled to the 2x output grid; use only pixels with refiner max-prob >= tau. Regulariser: beta x KL(adapted || original 2x) on unrefined pixels (random 25% subsample per step). Then re-run the adapted decoder over the whole image; refined cores keep refiner output, all other pixels take the adapted 2x output. Reset the decoder to its frozen weights before the next image.
- Hyperparameter grid, tuned on VAL ONLY: S in {5,10,20}, L in {1e-4,3e-4,1e-3}, tau in {0, 0.9}, beta in {0, 0.1}, params in {classifier layer only, whole decoder}. Pick by val IoU at rho=0.2 (ties -> cheaper).
- Required controls at the same S, L, params: (i) SB-CF without propagation; (ii) RnP with randomly chosen tiles (same k); (iii) TENT-style decoder adaptation = entropy minimisation on the whole 2x output, no refiner labels.
- Cost: add adaptation FLOPs (decoder fwd+bwd x S + one full decoder pass) to the SB-CF cost.
- SUCCESS: on fold-2 CV at rho in {0.1, 0.2, 0.3}, RnP beats SB-CF at matched total cost by >= 0.3 building IoU AND beats control (iii) by >= 0.3, at >= 2 of the 3 budgets; paired bootstrap 95% CI over 39 fold-2 images excludes zero at rho=0.2; RnP damage rate on unrefined pixels (pixels that go from correct to wrong) reported. Val is used only for tuning.
- If Gate 3 or Gate 4 fails: report val/CV as exploratory, no test run for that method.

### Details fixed here, where the text above leaves them open (same commit)

| Item | Definition |
|---|---|
| Checkpoints | Thumbnail model `inria_coarse_A` (the 1024 coarse model of results/final_configs/inria.yaml, fold 1); 2x `inria_dense2x_coarse`; refiner `inria_gate0_refiner_nocontext`; 3x dense `inria_dense3x_coarse` |
| Scores | Per 500-px tile core, from logits resampled to full resolution. (b) uses the uncalibrated 2x probabilities, as the table builder defines entropy q90. (c): each of (a), (b) is replaced by its empirical CDF over the fitting tiles (ties share the average rank), then the two are averaged |
| Tile gain g_t | Eq. 1 with the first-freeze class weights: weighted error of the 2x tile minus weighted error of the context-free refined tile |
| Fitting | val: isotonic estimate, A4 head, thresholds, tau0, running-mean start and CDFs from fold-2. fold-2 CV: 3-fold over whole images, everything from the other two folds. Test (only after a second freeze): isotonic estimate, head and CDFs from fold-2; thresholds, tau0, running-mean start from val |
| Allocators | As implemented for the first freeze (tiles with zero isotonic gain estimate are skipped). A4: eta 0.1, k_max 0.6, 5 image orders. A7: K = 0.5 x sd of the score over the fitting tiles, 5 image orders |
| Curves and matched cost | Targets 0, 0.02, ..., 1.00. Each target gives a realised cost C = 376 + extra + 100 x rho x 13.22; IoU at a given cost is linear interpolation per image order, then averaged. No value beyond the end of a curve |
| Cost grid | C = 419.6 + 26.43 x j (the 2% steps including the thumbnail pass), restricted to [450, 1300]; the same costs for every candidate |
| Leave-one-city-out | Fold-2 and val images; everything calibrated on two cities, the third is the stream, 5 orders; mean absolute (realised - 0.2) over 3 cities x 5 orders |
| Choice among the 9 candidates | Score and allocation are chosen jointly. Qualifiers: LOCO error <= 0.02. Among them: highest mean CV IoU at costs 551.8, 684.0, 816.1 (2x + thumbnail + 10 / 20 / 30 tiles). If none qualifies: smallest LOCO error |
| Frontier | Per split, upper concave hull of the four dense points measured on that split's images |
| Gate 3 interval | Paired bootstrap over images, 10,000, seed 0; the frontier is resampled with the same images, hull vertices fixed from the point estimate. "Excludes zero" = lower end > 0 |
| Reported cost point | The grid cost with the largest CV margin over the frontier (val is shown there whatever it is). Success itself: any grid cost meeting all three conditions |
| Random reference | Fixed k per image, mean of 20 draws |
| RnP target | Refiner softmax on refined cores, averaged onto the 512 x 512 2x output grid over covered pixels; a cell is supervised if at least half covered and its max-prob >= tau. Loss: mean soft cross-entropy over supervised cells + beta x mean KL over a random 25% of cells with no refined coverage. Final output keeps refiner output on every refined core pixel |
| RnP numerics | Decoder in eval mode (batch-norm statistics frozen, no dropout), float32; encoder as in inference (fp16 autocast). Fresh Adam per image. Seeds fixed per image. No refined tile: no adaptation and no adaptation cost |
| RnP parameter sets | "classifier layer only" = the final 1 x 1 convolution; "whole decoder" = all decode_head parameters |
| RnP cost | F_d = fvcore GFLOPs of one decoder forward at the cached feature sizes; backward counted as 2 x forward. Adaptation = (3S + 1) x F_d per adapted image, the same for both parameter sets (the team's formula; an upper bound for classifier-only). A cheaper classifier-only figure may be listed for information, never used in a gate. By hand, the decoder's fusing convolution alone is about 69 GFLOPs per pass, so adaptation will be expensive; the rule is not softened |
| RnP stream orders | Val grid: image order 0 only (compute). CV and test: all 5 orders |
| Val grid ties | Equal after rounding to 0.01 IoU: smaller S, then classifier only, then smaller L, tau 0, beta 0 |
| SB-CF at matched total cost | The chosen allocator's cost-IoU curve, extended linearly to the refine-every-tile point (376 + extra + 1322) and flat beyond it. RnP at target rho is compared with SB-CF at RnP's own total cost |
| Controls (ii), (iii) | (ii): the same number of tiles per image as RnP, drawn at random (fixed seed). (iii): same selection and refined cores as RnP; the loss is mean entropy over all 2x output cells; no tau, no beta; same cost as RnP |
| Gate 4 success, formally | A budget passes if RnP - SB-CF >= 0.3 and RnP - (iii) >= 0.3. Need 2 of 3 budgets, and at rho = 0.2 both paired differences with a 95% lower end > 0 |
| Damage rate | Unrefined valid pixels correct under 2x and wrong after adaptation, as a share of unrefined valid pixels; the share fixed is reported beside it |

## Gate 3 result (second freeze) (2026-11-30T09:36)

Second freeze, designed after the first test run. Val and fold-2 CV only.

Dense points (building IoU):

| split | coarse 1024 | dense 2x | full res ctx-free | dense 3x | hull |
|---|---|---|---|---|---|
| val | 59.44 | 68.52 | 74.05 | 71.10 | coarse1024, dense2x, full, dense3x |
| cv | 60.35 | 70.63 | 76.19 | 72.73 | coarse1024, dense2x, full, dense3x |

Candidates (CV IoU at 552 / 684 / 816 GFLOPs; margins = largest over the [450, 1300] cost grid):

| score | allocation | LOCO error | qualifies | CV IoU 552 | 684 | 816 | mean | max CV margin | max val margin |
|---|---|---|---|---|---|---|---|---|---|
| (a) | A2 threshold | 0.2670 | no | 72.19 | 73.29 | 74.19 | 73.23 | +1.00 | +0.87 |
| (a) | A4 controller, image head | 0.0101 | yes | 72.05 | 73.11 | 74.00 | 73.05 | +0.79 | +0.57 |
| (a) | A7 self-adjusting threshold | 0.2189 | no | 72.20 | 73.27 | 74.15 | 73.21 | +0.93 | +0.86 |
| (b) | A2 threshold | 0.2389 | no | 72.52 | 73.54 | 74.43 | 73.50 | +1.22 | +0.89 |
| (b) | A4 controller, image head | 0.0078 | yes | 72.46 | 73.40 | 74.26 | 73.38 | +1.06 | +0.54 |
| (b) | A7 self-adjusting threshold | 0.1842 | no | 72.53 | 73.48 | 74.30 | 73.44 | +1.12 | +0.78 |
| (c) | A2 threshold | 0.2643 | no | 72.21 | 73.33 | 74.26 | 73.27 | +1.07 | +0.80 |
| (c) | A4 controller, image head | 0.0073 | yes | 72.09 | 73.17 | 74.05 | 73.10 | +0.84 | +0.43 |
| (c) | A7 self-adjusting threshold | 0.2082 | no | 72.21 | 73.35 | 74.18 | 73.24 | +0.96 | +0.79 |

**Chosen: score (b) 2x entropy q90, A4 controller, image head.**

Chosen candidate against the frontier, every fourth grid cost:

```
 gflops  val_iou  val_frontier  val_margin  cv_iou  cv_frontier  cv_margin  cv_ci_low  cv_ci_high  passes
 472.47    69.39         69.08        0.31   71.76        71.20       0.56       0.40        0.76   False
 578.21    70.18         69.70        0.48   72.66        71.82       0.84       0.61        1.12   False
 683.94    70.83         70.32        0.51   73.40        72.44       0.96       0.67        1.32    True
 789.68    71.46         70.94        0.52   74.12        73.06       1.06       0.71        1.40    True
 895.42    71.98         71.55        0.42   74.65        73.68       0.96       0.65        1.29   False
1001.16    72.34         72.17        0.17   75.01        74.30       0.71       0.42        1.02   False
1106.89    72.65         72.79       -0.14   75.19        74.92       0.26      -0.01        0.56   False
1212.63      NaN         73.41         NaN     NaN        75.55        NaN        NaN         NaN   False
```

Grid costs meeting all three conditions: 7 of 32 (631 to 790 GFLOPs).
Reported cost point (largest CV margin): **789.7 GFLOPs**. CV 74.12 against 73.06 (+1.06, 95% interval +0.71 to +1.40); val 71.46 against 70.94 (+0.52). Random tiles there: CV 72.33, val 70.24.

## Gate 3 decision: **PASSED**

## Gate 4 config, chosen on val (second freeze) (2026-11-30T09:45)

Second freeze, designed after the first test run. SB-CF base: score (b), A4 controller, image head. All 72 configs ran (no grid cut); every row is in results/rnp_val_grid.csv. Val, rho = 0.2, image order 0.

Decoder forward: 74.22 GFLOPs (fvcore).

```
 S  lr  tau  beta     params  val_iou  sbcf_same_tiles_iou  damage_rate_pct  total_gflops
 5 0.0  0.0   0.1 classifier   70.562               70.568            0.011      1829.288
 5 0.0  0.0   0.0 classifier   70.562               70.568            0.011      1829.288
10 0.0  0.0   0.1 classifier   70.557               70.568            0.020      2942.624
10 0.0  0.0   0.0 classifier   70.557               70.568            0.020      2942.624
 5 0.0  0.0   0.1 classifier   70.549               70.568            0.031      1829.288
 5 0.0  0.0   0.0 classifier   70.549               70.568            0.031      1829.288
 5 0.0  0.9   0.1 classifier   70.547               70.568            0.022      1829.288
 5 0.0  0.9   0.0 classifier   70.547               70.568            0.022      1829.288
```

SB-CF with the same tiles: 70.57. Range of val IoU over the grid: 68.89 to 70.56.

**Frozen RnP config: S = 5, L = 0.0001, tau = 0, beta = 0, params = classifier.**

Formatting note: the L column above was rounded to 3 decimals and shows 0.0. The same rows with L written out:

```
 S     lr  tau  beta     params val_iou
 5 0.0001  0.0   0.1 classifier  70.562
 5 0.0001  0.0   0.0 classifier  70.562
10 0.0001  0.0   0.1 classifier  70.557
10 0.0001  0.0   0.0 classifier  70.557
 5 0.0003  0.0   0.1 classifier  70.549
 5 0.0003  0.0   0.0 classifier  70.549
 5 0.0001  0.9   0.1 classifier  70.547
 5 0.0001  0.9   0.0 classifier  70.547
```

## Gate 4 result (second freeze) (2026-11-30T09:52)

Second freeze, designed after the first test run. Fold-2 CV, 39 images, 5 image orders. Config: {"S": 5, "lr": 0.0001, "tau": 0.0, "beta": 0.0, "params": "classifier", "decoder_gflops": 74.222403584}.

```
 rho method  building_iou   gflops  sbcf_at_same_cost  minus_sbcf  minus_sbcf_low  minus_sbcf_high  damage_rate_pct  fixed_rate_pct
 0.1   sbcf        72.201  520.471             72.201       0.000          -0.000            0.000              NaN             NaN
 0.1    rnp        72.208 1683.669             76.157      -3.949          -4.473           -3.397            0.013           0.016
 0.1 random        71.368 1683.669             76.157      -4.789          -5.283           -4.310            0.015           0.016
 0.1   tent        72.195 1683.669             76.157      -3.962          -4.487           -3.409            0.018           0.023
 0.2   sbcf        73.269  664.504             73.269      -0.000          -0.000            0.000              NaN             NaN
 0.2    rnp        73.274 1839.882             76.186      -2.912          -3.424           -2.391            0.009           0.012
 0.2 random        72.227 1839.882             76.186      -3.959          -4.472           -3.514            0.013           0.015
 0.2   tent        73.265 1839.882             76.186      -2.921          -3.437           -2.399            0.015           0.019
 0.3   sbcf        74.123  791.186             74.123       0.000          -0.000            0.000              NaN             NaN
 0.3    rnp        74.126 1978.744             76.186      -2.060          -2.508           -1.636            0.008           0.009
 0.3 random        72.934 1978.744             76.186      -3.252          -3.786           -2.812            0.013           0.014
 0.3   tent        74.120 1978.744             76.186      -2.066          -2.515           -1.640            0.013           0.016
```

RnP against the controls:

```
     minus_sbcf  minus_sbcf_low  minus_sbcf_high  minus_tent  minus_tent_low  minus_tent_high  minus_random  minus_random_low  minus_random_high
rho                                                                                                                                             
0.1      -3.949          -4.473           -3.397       0.013           0.004            0.024         0.840             0.615              1.101
0.2      -2.912          -3.424           -2.391       0.009           0.004            0.016         1.047             0.778              1.360
0.3      -2.060          -2.508           -1.636       0.006           0.002            0.010         1.191             0.928              1.495
```

Budgets with both margins >= 0.3: 0 of 3 (need 2). Both intervals above zero at rho 0.2: no.

## Gate 4 decision: **FAILED**

Not part of the rule: with the same tiles and the adaptation cost ignored, RnP minus SB-CF is
  +0.008 (rho 0.1), +0.005 (rho 0.2), +0.003 (rho 0.3),
far below 0.3, so the verdict does not depend on how the cost was counted. Entropy-only adaptation (iii) is as good as RnP to within 0.013. RnP is not run on test; its val and CV numbers are exploratory.

## SB-CF second freeze (2026-11-30T09:54)

Second freeze, designed after the first test run. results/final_configs/inria_sbcf.yaml, code commit 7b8c90d12f9331830427d43d68e2f2900265c6e4. test-seen and test-unseen are run once. RnP is not frozen and is not run on test.
