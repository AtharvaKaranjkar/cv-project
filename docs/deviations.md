# Deviations and implementation choices

## Deviations from PLAN.md

| Date | Deviation | Reason |
|---|---|---|
| 2026-11-27 | Development started with a CPU-only PyTorch build; CUDA build still to be installed | Limited disk space on the lab PC |
| 2026-11-27 | Work started before the datasets (Day 1 order is Inria download first) | About 48 GB free; the plan asks for about 80 GB |

## Schedule

2026-11-27: the team asked to drop the day-by-day schedule and run the steps back to
back. Gates and the test-run freeze still need confirmation.

## Training and table choices (2026-11-27)

| Area | Choice |
|---|---|
| Data loading | Images held in RAM, no DataLoader workers (CLAUDE.md suggests 4), so batches depend only on (seed, iteration) |
| Image reading | Pillow instead of rasterio / tifffile |
| Coarse prediction | argmax of bilinearly upsampled logits, everywhere |
| Gate 0 refiner | 30,000 iterations (the plan gives no number for it) |
| Checkpoint selection | Both pairs use the val split |
| Temperature | Fit on 20,000 sampled pixels per val image |
| Buildings | 4-connected; predicted components formed within the tile core |
| Gate 1 gain oracle | Top-k by true gain like the other signals; the positive-gain-only version is also reported |

## Team decisions (2026-11-28)

Gate 1 confirmed as written (H(0.2) = 0.98, band 0.3 to 1.0; see `docs/gates.md`).
No Gate rule or threshold was changed.

Both decisions below were made after seeing val and training-pool gain statistics and
before any selector was trained. No test data was used.

| Plan | Deviation | Reason |
|---|---|---|
| 3.7: five bins as quantiles of g_t (strong damage ... strong help) | One damage bin (g < -0.001), one neutral bin (abs(g) <= 0.001), three help bins split at the terciles of positive gains (g > 0.001) on the training pool. Edges: 0.01662, 0.04448. Pool counts: 232, 1156, 2137, 2137, 2138 | Damage is about 3 percent of training tiles, so quantile bins would put helped tiles in the damage bins |
| 3.5: dense maps store the class-weighted fraction of fixed and broken pixels | Unweighted fractions per cell, always in [0, 1]. Class weights stay in g_t only. Gain tables rebuilt; nothing is clipped any more | Weighted fractions can exceed 1, which binary cross-entropy cannot take |

The old tables are kept in `gain_tables/inria_weighted_maps/` (not in git).

## Further choices

| Area | Choice |
|---|---|
| Entropy | Divided by log C, so the hard-negative threshold 0.05 is on a [0, 1] scale |
| C2 | The 4 x 4 feature vector joins after global pooling; the 16 x 16 maps are fused before it |
| RUE-style | Mean entropy x mean squared Laplacian of tile luminance |
| Bootstrap | Two-sided p from the share of resampled differences on each side of zero |
| Inria unpacking | Only train images and masks are extracted, straight from the .7z stream |

## Choices where PLAN.md does not specify (team to confirm before real tables are built)

| Area | Choice |
|---|---|
| Thumbnail | Antialiased bicubic downsample; values clamped to [0, 1] |
| C1 filters | Sobel (divided by 8) and Gaussian run on the whole residual with replicate padding, then cut into tiles |
| C1 coherence | "Energy-weighted" means weighted by residual energy R^2 per pixel |
| C1 histogram | Unsigned orientation [0, pi), normalised to sum 1 |
| C1 cells | Adaptive average pooling, since 500 / 16 and 272 / 16 need not give equal cells |
| DeepGlobe masks | "Corrected" pixel = any pixel not exactly matching a listed colour |
| Boundary mask | Computed on the full-image label (distance <= 3 px); edges against ignored pixels do not count |
| Damage metrics | net_damaged_pct = sum of -g * valid pixels over refined damaged tiles, divided by all valid pixels, x 100 |
| C3 | mu+ and mu- passed through softplus so they are non-negative |
| C4 | Running mean starts with the validation value as one observation and is updated after each image; balance D uses earlier images only; halves round up |
| A1, A5 | Skip tiles with U <= 0, as A3 does |
| A2 | Threshold never below 0 |
| A6 | Exact dynamic programme over per-image counts with total <= round(rho * N); no k_max cap (upper bound) |
| Checkpoints | Only the two newest periodic checkpoints and `best.pt` are kept; older periodic ones are deleted automatically (requested by the team, 2026-11-27) |
| Resume | Data-loader position is not saved, so training data order must depend only on (seed, iteration) |

A1 and A2 are applied to U_t here. Baseline signals in E1 that are not utilities
(entropy and so on) use `select_top_k` without the positivity rule.

## Selector training choices (2026-11-28, team to confirm)

| Area | Choice |
|---|---|
| Batch | 200 tiles, entropy-stratified, used for every learned model so ablations differ only in inputs and losses |
| Optimiser | AdamW, weight decay 1e-4 |
| Early stopping | Patience 15 epochs on mean val oracle-gain capture; lambda is chosen on val at each epoch |
| Scalar statistics | Standardised with training-pool mean and sd (selectors and MLP baselines) |
| Coarse features | Used as stored, not standardised |
| Predicted gain MLP | Treated as a utility (values <= 0 are never refined); predicted error MLP and hand-crafted signals are not |
| MLP baselines | Same selection criterion, seeds and learning rates as the selector; Huber delta 0.05 |
| Step S0 | C3 heads on a 2-layer network over the scalar statistics |
| Val reporting | Early stopping and settings are chosen on val, so val numbers of learned methods are optimistic. Only test numbers are final |
| Not yet built | Rank-N-Contrast variant (on the plan's cut list) |

## Findings that need a decision (2026-11-28, val only)

Mean oracle-gain capture over rho 0.1, 0.2, 0.3 (`results/selector/`):

| Method | Capture |
|---|---|
| Calibrated entropy | 0.792 |
| Predicted gain MLP | about 0.816 |
| S0: C3 heads on scalar statistics (3 seeds) | 0.792 |
| S1: semantic stream | about 0.725 |
| S2 to S5 (detail, map head, contrastive, hard negatives) | 0.68 to 0.80 |

- Section 11 step 1 asks that U_t rank at least as well as the gain MLP. It does not.
- Zeroing the 256-channel coarse features raises val capture (0.72 to 0.78 on both folds
  together), also when training only on fold 2, whose segmenter pair produced val.
- In Eq. 3 training the two Huber terms are 30 to 800 times smaller than the two
  cross-entropy terms after one epoch. Dividing the Huber terms by the training variance
  of g_t raised capture in a diagnostic (scalar 0.786 to 0.808, semantic 0.733 to 0.773,
  lambda 0 or 1, best of four fixed epochs). This changes nothing yet.

## Team decisions on the selector (2026-11-28, from val results only)

| Plan | Deviation | Reason |
|---|---|---|
| 3.8: L_util is the plain sum of two BCE and two Huber terms | The two Huber (size) terms are divided by the variance of g_t on the training pool | They were 30 to 800 times smaller than the BCE terms, so gain size was hardly learned |

**Feature alignment (problem found by the team).** Fold-1 tables come from segmenter
pair B and fold-2 tables from pair A (3.4). Their raw 4 x 4 x 256 decoder features are
not in a shared space, so one selector must not be trained on both. Two variants of
S1 to S5 are run:

- (i) model-agnostic inputs: no decoder features; coarse probabilities, entropy, scalar
  statistics, C1 maps and histogram, dense gain-map head; trained on folds 1 and 2.
- (ii) diagnostic: decoder features kept, trained on fold 2 (pair A) only.
- Added control, not part of the rule: model-agnostic inputs on fold 2 only, to separate
  the effect of the features from the effect of half as much data.

**Rule, written before the runs.** (i) counts as "at least as good" as (ii) if its mean
over S1 to S5 and 3 seeds is not lower on both val capture and cross-validation capture
on fold-2 images. If the two disagree, the team decides. If (i) is adopted, the
hyperparameter search runs on it.

**Collapse risk with the rescaled loss.** The size heads start at softplus(0) = 0.69,
about 20 times the gain scale. On synthetic data the network selectors then push both
size outputs to zero and refine nothing. Not seen in short probes on the real tables.
Every run records the share of val tiles with U > 0. The loss is as approved; the head
initialisation is unchanged. Unit tests of the training loop use the unscaled loss.

**Cross-validation capture** (not defined in the plan): 3 folds of whole training images,
spread over cities. Val picks epoch and lambda; the held-out fold is scored once.

## Result of the two variants (2026-11-28, val and training pool only)

Mean over S1 to S5 and 3 seeds (`results/selector/v2_*.csv`):

| Variant | Val capture | CV capture, fold-2 images |
|---|---|---|
| (i) model-agnostic, folds 1+2 | 0.807 | 0.641 |
| (ii) raw features, fold 2 only | 0.792 | 0.689 |

The two measures disagree, so under the rule above **the team decides; (i) was not
adopted and the search was not run.**

- Reference, raw entropy / margin capture: val 0.807 / 0.808, fold-2 images 0.753 / 0.757.
  No variant is clearly above these.
- C1 detail stream (S2 - S1): (i) val -0.002, CV +0.029; (ii) val +0.011, CV +0.010. The
  CV seed sd of (i) is 0.12 to 0.17, so no contribution is shown.
- Instability: the CV seed sd of (i) is 0.10 to 0.19. In the control (model-agnostic,
  fold 2 only) 6 of 45 CV runs had under half of val tiles with U > 0 (some none), so the
  collapse seen on synthetic data also occurs on real tables. Its val capture for S2 to
  S5 (about 0.61, sd 0.35) points to failed seeds. The cause is not diagnosed.
- Section 11 step 1: S0 val capture 0.803, predicted gain MLP 0.815. Still not passed.

## Final selector round: rules fixed before any run (2026-11-28, team instruction)

One bounded round. No further selector variants are run afterwards. No test data is used.

**Selector choices follow cross-validation (CV), not val.** Val is the final check. The
CV protocol is the one recorded above and is unchanged, so val still picks the epoch and
lambda inside each fit.

**CV measure.** Mean oracle-gain capture over rho 0.1, 0.2, 0.3 of the held-out scores on
the **fold-2 images** (the only set every variant shares), mean and sd over 3 seeds.
Reference: raw entropy (`entropy_mean`) on the same images.

**Variants (four).**
- (i) and (ii) as above, each taken as its mean over S1 to S5.
- R+: a ranker with one hidden layer of 32 units on entropy mean and q90, margin mean,
  residual energy mean and max (log), coherence mean, edge density and the coarse class
  histogram, standardised with training statistics. Trained on folds 1 and 2.
- R-: the same without the three residual inputs (isolates C1).

**Ranker training.** Logistic loss on all pairs of tiles of one image, weighted by the
gain difference; 8 images per batch; AdamW, learning rate 1e-3, weight decay 1e-4; same
early stopping. Its score is not a utility: tiles are not skipped for being <= 0.

**Size-head initialisation (deviation).** mu+ and mu- start at the mean g_t of the
training tiles of each fit (final-layer weights zero, bias = inverse softplus).

**Stop rule.** A variant passes if its mean CV capture is at least raw entropy + 0.02.
- If none passes: in-image ranking is frozen to the best simple signal under matched
  cost, the GainNet ranking result is recorded as negative in `docs/gates.md`, and work
  continues with C4, E12, Gate 2 and cost.
- If one passes: greedy (one setting at a time) search on the best passing variant only,
  at most 1 hour, accepting a change only if mean CV capture rises. (i), (ii): start from
  S5 and go through learning rate, alpha_map, alpha_contrast, temperature, gamma.
  Rankers: learning rate {3e-3, 1e-3, 3e-4}, weight decay {1e-4, 1e-2}.

**Simple signals and matched cost.** Entropy (raw, calibrated), q90, margin, cross-scale,
RUE-style, residual energy. Budget = coarse + rho x tiles x refine GFLOPs; a signal with
an extra cost refines floor((budget - coarse - signal) / refine) tiles per image. The best
is chosen by capture on fold-2 images; val is reported as the check.

**C4 and E6 with any score.** A utility keeps the plan's rule (G_hat = mean max(U, 0),
skip U <= 0). Any other score keeps its own ranking, and its per-tile gain estimate is an
isotonic regression of max(g_t, 0) on the score, fitted on fold-2 tiles (held-out scores
for learned scores); G_hat is the image mean of that estimate. E6 runs on val with five
random image orders; the running mean and the A2 threshold start from fold-2 tiles
because starting them from val would be circular. A4 (image head, on the cut list) is
left out. "Best learned score" = the single trained design with the highest mean CV
capture.

## Pre-freeze work: definitions fixed before running (2026-11-28, team instruction)

| Item | Definition |
|---|---|
| Leave-one-city-out diagnostic | rho 0.2, oracle-gain capture. "Seen": training-pool images of the two training cities (for the gain MLP: 3-fold held-out). "Unseen": training-pool images of the third city. Epoch chosen on val images of the two training cities only. Untrained signals are only scored |
| DeepGlobe ranking signal | Best simple signal by capture on fold-2 images at matched cost, mean over rho 0.1, 0.2, 0.3, metric mIoU, as on Inria. MLPs are reported but not eligible (learned). No new selector variants |
| A4 (in E6 again) | Image head without e_t (no learned encoder): ridge regression of G_i = mean max(g_t, 0) on the pooled coarse features and the 10-bin histogram of the score, trained on fold-2 images (pair A, as val), penalty chosen by leave-one-image-out |
| "A2-entropy" | A2 (fixed threshold) applied to raw entropy, whatever the chosen signal is |
| E6 on CV | Besides val: 3 folds of fold-2 images; controller start, thresholds and A4 come from the other two folds |
| Budget-to-target | Not defined in the plan. Smallest rho (steps of 0.01) at which a method reaches coarse + f x (refine-all - coarse), f = 0.5, 0.75, 0.9; also given as GFLOPs per image. For streaming methods the realised rho is reported |
| 2x dense baseline (E2) | B0 coarse model on fold 1 at 2048. Batch 8 at 2048 does not fit in 24 GB, so it trains on random 1024 x 1024 crops of the 2048 thumbnail; validation and inference use the whole thumbnail. 20,000 iterations |
| Disk check for DeepGlobe tables | The queue was already running; checked by estimate (about 1 GB of tables, 19 GB free) rather than by a step inside the queue |

## Allocation comparison and A7: fixed before computing (2026-11-28, team instruction)

| Item | Definition |
|---|---|
| Matched comparison | Each method is run at targets 0.01 to 1.00 in steps of 0.01. Building IoU at realised rho 0.1, 0.2, 0.3 is linearly interpolated on its (realised rho, IoU) curve; with image orders, per order and then averaged. These numbers are used for all allocation comparisons (A1 to A7 and A2 on raw entropy) |
| A7 (new, not in the plan) | Self-adjusting threshold on the chosen signal. tau starts at the A2 threshold tau0 (calibration tiles). Per image: refine tiles with signal > tau, at most k_max = ceil(0.6 x tiles), highest first. Then tau = tau0 + K x e, e = (tiles spent - target x tiles seen) / tiles seen, counted over all images so far |
| K | One of {0.5, 1, 2} x the sd of the signal on the training pool; the multiplier with the highest CV IoU at matched rho, mean over 0.1, 0.2, 0.3. Choosing it on CV makes A7's CV number slightly optimistic |
| Calibration on val / CV | As in E6: val is scored after calibrating on fold-2 tiles; CV is 3 folds of fold-2 images |
| Leave-one-city-out budget | Pair A tables only (fold-2 and val images). Thresholds, isotonic estimate, running mean, image head and tau0 are calibrated on two cities; the third city's images are the stream, 5 random orders. Segmenters are not refitted, so this tests budget calibration under city shift only. K keeps its multiplier, with the sd taken from the two calibration cities. Reported: realised rho and |realised - target| over the whole stream, mean over 3 cities x 5 orders |
| DeepGlobe | Same methods and matched comparison; no cities, so no leave-one-city-out. K chosen by its own CV. The proposed method is the one the Inria rule picks |

**Property of A7 seen in testing (formula unchanged).** The correction is proportional to
the average overspend so far, not accumulated, so a shifted threshold is only partly
corrected and a gap from the target remains. The unit test checks that equilibrium.

The unmatched tables (`*_e6.csv`, `*_e6_bootstrap_vs_a1_val.csv`) are kept for realised
budgets; allocation comparisons use `*_matched_allocation.csv` and `*_matched_vs_a2.csv`.

## Test run: definitions fixed before any test data is read (2026-11-29)

| Item | Definition |
|---|---|
| Script | `scripts/test_run.py`, settings from `results/final_configs/`, checkpoint hashes checked |
| Calibration | The isotonic estimate and A4's image head are fitted on fold-2 tables. Thresholds (A2, A2 on raw entropy), tau0 (A7) and the running-mean start (A3, A4) come from **val**, as PLAN.md says. The val / CV numbers calibrated on fold-2 tiles instead (calibrating val on itself would be circular), so realised budgets on test are not directly comparable with the val ones |
| Allocation statistics | IoU at matched realised rho by interpolation; paired bootstrap over images (10,000) against A2 and against A1; Holm within each table |
| Ranking statistics | Every signal and learned selector against the chosen signal, A1 at rho 0.1, 0.2, 0.3; paired bootstrap over images, Holm within each table. For learned selectors the confusion matrices of the 3 seeds are added together |
| Tile tables | Pair A, the same builder and settings as val |
| Dry run | `--dry-run` scores val with the val calibration. It reproduced the val ranking, matched-budget, nominal-budget, matched-cost, budget-to-target and E12 tables with zero difference. Table building was rehearsed on 2 val images per dataset (zero difference); the separate-calibration path was run on fold-2 |
| Not in the test run | C5; ablations E3, E4, E5, E10 (val / CV only; only the best learned variant, (i) S1, is a reported row); E8 robustness; B2 coarse model; E9 context-free refiner; E11 qualitative maps (made afterwards from the test tables); wall-clock timing |

## Strong-base study and second test pass (2026-11-29T08:12, team instruction)

| Item | Deviation |
|---|---|
| New method | The strong-base pipeline is not in PLAN.md. Pre-registration: docs/gates.md |
| Second test evaluation | PLAN.md Section 14 says all methods are run once on test. A second run, for strong base and the dense points only, is allowed if strong base is frozen by 17:00 on 2026-11-29. No setting of the first freeze changes after its test run |
| Deadline | Experiments stop at 20:00 on 2026-11-29; anything unfinished is listed in RESULTS_SUMMARY.md |
| Added to the first test run | The full-resolution context-free dense point on Inria (earlier listed as not run, as E9). DeepGlobe has no dense models, so it has no dense points |
| Wrong commit | Commit a1d5498 is titled "Pre-register the strong-base study" but only appended a duplicate of the selector-round section (a stale script was run). The next commit removes the duplicate and holds the pre-registration |

## Figure definitions, fixed before any test result was read (2026-11-29T08:17)

| Figure | Definition |
|---|---|
| (a) IoU against GFLOPs | A1, A2, A4 (and A6 as upper bound) over targets 0.01 to 1.00, with the dense points; val and test-unseen |
| (b) Two example images | In each unseen city, the test-unseen image whose refine-all minus coarse building IoU (per image) is the lower median of that city. Selections are A2 and A4 at target 0.2, A4 with image-order seed 0; the pipeline error map is A4's |
| (c) Recall by building size | The tables' bins: under 100, 100 to 399, 400 to 1599, 1600 pixels and up; only buildings fully inside one tile core (as the table builder counts them). Pipeline = A4 at target 0.2. Test-unseen |
| (d) Realised against target | A2 and A4, targets 0.05 to 0.50, test-unseen, by city; A4 averaged over 5 image orders |
| (e) Scatter and E12 | Entropy q90 against gain per tile, and the E12 curves; val and test-unseen |

These figures use the test tables after the test run. They choose nothing.

## Notes added on 2026-11-29T09:20

| Item | Note |
|---|---|
| 3x dense cost | A single B0 pass at 3072 is 1594 GFLOPs (cost = 27.33 P + 16.64 P^2, P in units of 1024^2 pixels; exact at 512, 1024, 1536, 2048). Attention grows with the square of the pixel count |
| Dense points are whole-image passes | Tiled inference of the same dense models would likely cost less. Not tested |
| Strong-base verdict before 3x finished | See docs/gates.md |
| Small-building recall | Inria labels hold many fragments: on test-unseen 13,336 label components are under 100 px, 5,037 of them under 10 px. They count as buildings in the PLAN metric (under 400 px), and almost none is detected by any method |

## E9: completed after the first test run (2026-11-29T09:31, team instruction)

E9 is a planned ablation ("Should") that was listed as not run in the first freeze. It is
completed **after** the first test run, on the same test splits. **No setting is tuned on
test.** Written before any E9 result existed. Known at that time: all first-freeze test
results, including that the context-free refiner on every tile beats context refine-all.

| Item | Definition |
|---|---|
| Pipeline | `inria_gate0_refiner_nocontext` (fold 1, from Gate 0) in place of refiner A. Same coarse A, thumbnail 1024, temperature, class weights, tiles and table builder |
| Frozen from the first freeze | Score = entropy q90 of the coarse output; A1, A2, A4, A5, A6; budgets 0.1, 0.2, 0.3, 0.5; controller eta 0.1, k_max 0.6, 5 image orders |
| Fitting | As in the first freeze, on the context-free tables: isotonic estimate and A4 head from fold-2; thresholds and starts from val for test, from fold-2 for val; 3-fold CV over fold-2 images for "CV" |
| Comparisons | Matched realised budget; against the context pipeline at the same budget (same GFLOPs) and against the 2x dense model at equal cost (rho 0.251); paired bootstrap over images, 10,000, Holm within each table |
| Context diagnosis | Tiles binned by coarse building IoU on the tile (0 to 1 in steps of 0.2; tiles with no building in truth or coarse prediction apart); pooled IoU of each refiner per bin; val and test-unseen |
| Added to the diagnosis | Refiner A with uniform probabilities as context (a form it saw in 30 percent of training), on val and test-unseen, to separate wrong context content from the other differences between the two refiners. Not asked for by the team |
| 3x dense on test | Scored on test-unseen and test-seen for the new figures |
| Qualitative example | The test-unseen image with the lower-median difference (context-free minus context refine-all building IoU, per image). Zoom: the 2 x 2 tile block where the two refined predictions differ in the most pixels |
| E12 | Already complete on val and test in the first freeze (distance to boundary as boundary-pixel-share deciles and a within-3-px table) |
| DeepGlobe 2x dense (optional) | B0 on 612 crops of 1224 thumbnails, fold 1, iterations and settings as the 612 coarse model; scored on val and test; compared with the pipeline at equal cost |

## Bugs found and fixed

| Date | Found by | Bug | Effect |
|---|---|---|---|
| 2026-11-27 | Pilot simulator test (0.0315 IoU points, limit 0.01) | Validation left models in training mode, so the reference refine-all result used a coarse model in the wrong mode | Gain tables and saved checkpoints were not affected. After the fix the difference was 0.0018 points |
| 2026-11-29T08:19 | First start of the test run (08:14) | Reading the image features of a test table went through the loader that refuses test splits; the dry run used val and did not reach it | The run stopped after building the Inria test-unseen tables, before any test metric was computed or saved. Fixed in scripts/test_run.py, rehearsed with val data under test names, then re-run |
| 2026-11-28 | Team review | The selector was trained on raw decoder features of two different segmenter pairs | Val build-up S1 to S5 of the first run is invalid; no test data involved |

## Second freeze, designed after the first test run (2026-11-30, team instruction)

| Time | Entry |
|---|---|
| 2026-11-30T09:25 | Gate 3 (SB-CF) and Gate 4 (RnP) pre-registered in docs/gates.md. Not in PLAN.md. Test splits were already used in the first freeze, so any test number from these gates is a second look at the same test sets |
| 2026-11-30T09:25 | "The 1024 thumbnail coarse model" is read as `inria_coarse_A` (the one in final_configs), not the Gate 0 model |
| 2026-11-30T09:25 | The team's instruction to work autonomously replaces CLAUDE.md's "wait for the human to confirm" at gates and before the test run, for Gate 3 and Gate 4 on this day only |
| 2026-11-30T09:36 | Gate 3 PASSED: score (b), A4. LOCO 0.0078; at 789.7 GFLOPs CV +1.06 [+0.71, +1.40], val +0.52; 7 grid costs (631-790) meet all conditions. Tables: no tile / every tile within 0.0003 IoU of the full-image runs |
| 2026-11-30T09:45 | Gate 4 val grid: all 72 configs, no cut. Decoder 74.22 GFLOPs per pass. Chosen S=5, L=1e-4, tau=0, beta=0, classifier: val 70.56 against SB-CF 70.57 on the same tiles; no config beat SB-CF on val. Checked on 3 val images that adaptation lowers the loss and moves the 2x map towards the refiner on refined cores (no implementation fault found). Configs share one 20-step run per image and are read at steps 5, 10, 20 (same seeds, same trajectory) |
| 2026-11-30T09:52 | Gate 4 FAILED on fold-2 CV (0 of 3 budgets; matched-cost RnP minus SB-CF -3.95 / -2.91 / -2.06; minus TENT +0.013 / +0.009 / +0.006). No second freeze for RnP, no test run |
| 2026-11-30T09:54 | The qualitative unseen-city figure has no RnP panel: Gate 4 failed, so RnP is not run on any test image. Controls (ii) and (iii) are not run on test for the same reason |
| 2026-11-30T09:54 | Where a first-freeze A4 curve does not reach a cost, the cell is left empty and excluded from Holm |
| 2026-11-30T10:01 | Optional DeepGlobe Gate 3 study not run: no context-free DeepGlobe refiner exists and no new training is allowed today. Not pre-registered |
| 2026-11-30T10:01 | Wall-clock is in results/second_freeze/timing.csv, measured with new code (label maps assembled on the GPU), so it is not comparable with the first-freeze timing table; dense 2x is 95 ms here and was 136 ms there |
| 2026-11-30T10:58 | reproduce_main_table.py: val run agrees with zero difference; test mode rehearsed on val images under test names, not run on test. After the rehearsal, deleted the rebuilt tables under results/tmp/reproduce (own output) |
| 2026-11-30T10:58 | demo.py: SB-CF run on two test-unseen images (tyrol-w1, vienna1) without ground truth, after the frozen test run; RnP and --gt only on a val image, since RnP failed its gate |
| 2026-11-30T10:58 | The demo models are built without downloading the ImageNet weights (scripts/offline.py); outputs are identical to the usual loading path on all five Inria checkpoints |
| 2026-11-30T16:20 | paper_inputs/ collected (scripts/make_paper_inputs.py), no new experiment or test run. Derived on CPU from stored tables: A1 rows, intervals against the frontier, budget, per-city, damage and curve tables. vienna29 re-rendered on CPU for the qualitative panels (maps were not saved): IoU within 0.01 of the stored values |
