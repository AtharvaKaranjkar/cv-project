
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
