GainNet paper inputs. Inria, building IoU (%). Second freeze, designed after the first test run.

MISMATCHES: none (143 automatic checks)

NOTES
  No new experiment, training or test run. Derived today on CPU from stored per-tile tables (marked *):
  A1 rows, intervals against the frontier, tables d, e, f, g, and the curve CSVs. Stored values were reproduced.
  Holm: SB-CF comparisons keep the test run's values; A1 is added to that family; frontier comparisons use this table's rows.
  The qualitative panels needed predictions that were never saved: that one image was re-rendered on CPU (stored tiles, frozen weights).
  Table i uses nominal targets (SB-CF 520/665/791 GF); table d uses matched rho (508/640/772 GF).
  CPU re-render IoU differs from the stored GPU values (2x 61.185 vs 61.193, SB-CF 64.368 vs 64.373); the figure titles show the stored values.
  These intervals cover image sampling only; one training run per model.
a. PRE-REGISTRATION AND FREEZES (commit, local time UTC+4)
  Gates 3 and 4 pre-registered: 7592873, 2026-11-30 09:25
  Gate 3 decision: PASSED: e16e0b5, 2026-11-30 09:36
  RnP config frozen from val: fee3cc1, 2026-11-30 09:45
  Gate 4 decision: FAILED: b23a9b0, 2026-11-30 09:52
  Second freeze (SB-CF config): 5054b68, 2026-11-30 09:54
  SB-CF test run, once: c77967c, 2026-11-30 09:55
b. GATE 3 (val + fold-2 CV only). Costs 552/684/816 GFLOPs. csv: b_gate3_*
  score: a=cross-scale disagreement, b=2x entropy q90, c=mean rank of a and b
  score alloc  LOCO_err qualifies  CV552 CV684 CV816 mean
  a     A2     0.2670   no         72.19 73.29 74.19 73.23
  a     A4     0.0101   yes        72.05 73.11 74.00 73.05
  a     A7     0.2189   no         72.20 73.27 74.15 73.21
  b     A2     0.2389   no         72.52 73.54 74.43 73.50
  b     A4     0.0078   yes        72.46 73.40 74.26 73.38
  b     A7     0.1842   no         72.53 73.48 74.30 73.44
  c     A2     0.2643   no         72.21 73.33 74.26 73.27
  c     A4     0.0073   yes        72.09 73.17 74.05 73.10
  c     A7     0.2082   no         72.21 73.35 74.18 73.24
  Chosen: b + A4. Rule: among LOCO error <= 0.02, highest mean CV IoU. A2 scored higher but broke the budget rule.
  Reported cost 789.7 GF: CV 74.12 vs frontier 73.06 (+1.06 [+0.71,+1.40]); val 71.46 vs 70.94 (+0.52). 7 of 32 costs pass.
c. MAIN TABLE AT 789.7 GFLOPs. csv: c_main_table_790
  Columns: IoU @ own GFLOPs | method minus frontier@790 | SB-CF minus method
  [95% paired bootstrap] p = Holm. Dense rows keep their own cost. * = derived today.
  test-unseen (72 images)
    coarse 1024                        43.13 @44 | -22.42 [-23.57,-21.04] p=0.002 | +23.65 [+22.31,+24.82] p=0.002
    dense 2x                           62.48 @376 | -3.08 [-3.49,-2.69] p=0.002 | +4.30 [+3.63,+5.06] p=0.002
    full resolution, context-free      69.50 @1322 | +3.95 [+3.45,+4.48] p=0.002 | -2.73 [-3.31,-2.17] p=0.002
    dense 3x                           60.48 @1594 | -5.07 [-6.40,-3.75] p=0.002 | +6.30 [+4.86,+7.83] p=0.002
    dense frontier (matched cost)      65.55 @790 | - | +1.23 [+0.79,+1.73] p=0.002
    first-freeze context, A1*          55.68 @790 | -9.87 [-11.14,-8.32] p=0.002 | +11.10 [+9.69,+12.30] p=0.002
    first-freeze context, A2           59.57 @790 | -5.99 [-7.34,-4.74] p=0.002 | +7.21 [+6.11,+8.35] p=0.002
    first-freeze context, A4           56.17 @790 | -9.39 [-10.63,-7.88] p=0.002 | +10.61 [+9.23,+11.78] p=0.002
    coarse 1024 + context-free, A1*    62.49 @790 | -3.07 [-4.12,-1.84] p=0.002 | +4.29 [+3.28,+5.18] p=0.002
    coarse 1024 + context-free, A2     68.54 @790 | +2.99 [+1.74,+3.76] p=0.002 | -1.77 [-2.25,-0.84] p=0.002
    coarse 1024 + context-free, A4     63.27 @790 | -2.28 [-3.28,-1.14] p=0.002 | +3.51 [+2.57,+4.34] p=0.002
    SB-CF                              66.78 @790 | +1.23 [+0.79,+1.73] p=0.002 | -
    SB-CF, random tiles                64.69 @790 | - | +2.09 [+1.60,+2.66] p=0.002
  test-seen (15 images)
    coarse 1024                        61.24 @44 | -10.80 [-12.66,-9.34] p=0.002 | +11.57 [+9.91,+13.73] p=0.002
    dense 2x                           69.86 @376 | -2.17 [-2.49,-1.84] p=0.002 | +2.94 [+2.28,+3.76] p=0.002
    full resolution, context-free      74.83 @1322 | +2.79 [+2.36,+3.20] p=0.002 | -2.03 [-2.62,-1.37] p=0.002
    dense 3x                           71.58 @1594 | -0.46 [-1.61,+0.55] p=0.781 | +1.23 [+0.11,+2.43] p=0.078
    dense frontier (matched cost)      72.04 @790 | - | +0.77 [+0.26,+1.43] p=0.003
    first-freeze context, A1*          70.57 @790 | -1.47 [-2.25,-0.63] p=0.007 | +2.24 [+1.48,+3.03] p=0.002
    first-freeze context, A2           72.90 @790 | +0.86 [-0.64,+1.34] p=0.644 | -0.10 [-0.54,+0.99] p=0.892
    first-freeze context, A4           70.97 @790 | -1.07 [-1.84,-0.33] p=0.029 | +1.83 [+1.00,+2.45] p=0.003
    coarse 1024 + context-free, A1*    71.54 @790 | -0.49 [-1.43,+0.65] p=0.781 | +1.26 [+0.39,+2.09] p=0.014
    coarse 1024 + context-free, A2     73.99 @790 | +1.96 [+0.25,+2.62] p=0.114 | -1.19 [-1.56,+0.07] p=0.127
    coarse 1024 + context-free, A4     curve ends before this cost | - | -
    SB-CF                              72.81 @790 | +0.77 [+0.26,+1.43] p=0.006 | -
    SB-CF, random tiles                71.42 @790 | - | +1.38 [+0.85,+2.08] p=0.002
d. SB-CF (A4) AT MATCHED rho: IoU(frontier). GFLOPs = 375.6 + 1321.7*rho. csv: d_sbcf_budgets *
  rho:GFLOPs    0.1:508  0.2:640  0.3:772  0.4:904  0.5:1036
  test-unseen  64.20(63.46)  65.56(64.44)  66.66(65.42)  67.37(66.40)  67.65(67.39)
  test-seen    70.88(70.56)  71.73(71.25)  72.67(71.95)  73.45(72.64)  73.91(73.33)
  val          69.64(69.29)  70.56(70.06)  71.37(70.83)  72.02(71.61)  72.44(72.38)
  cv           72.09(71.41)  73.10(72.18)  74.01(72.96)  74.68(73.73)  75.09(74.51)
e. THUMBNAIL 1024 + CONTEXT-FREE AT THE SAME rho (cheaper: 44 + 1321.7*rho). csv: e_context_free_thumbnail_budgets
  rho:GFLOPs    0.1:176  0.2:308  0.3:440  0.4:573  0.5:705
  test-unseen  A2 50.79(50.84) 57.12(58.55) 61.47(62.96) 64.67(63.94) 67.26(64.92)   ||   A4 49.11(50.84) 54.57(58.55) 59.14(62.96) 61.83(63.94) 63.03(64.92)
  test-seen    A2 64.11(64.68) 66.80(68.11) 69.21(70.20) 71.63(70.90) 73.31(71.59)   ||   A4 64.34(64.68) 66.84(68.11) 69.14(70.20) 70.99(70.90) 71.82(71.59)
  val          A2 62.31(63.06) 64.98(66.67) 67.45(68.90) 69.84(69.67) 71.59(70.44)   ||   A4 62.31(63.06) 64.91(66.67) 67.23(68.90) 69.13(69.67) 70.25(70.44)
  cv           A2 63.56(64.45) 66.40(68.54) 69.13(71.01) 71.53(71.79) 73.41(72.56)   ||   A4 63.69(64.45) 66.52(68.54) 69.09(71.01) 71.03(71.79) 72.42(72.56)
  Same GFLOPs as SB-CF (SB-CF's cost at each rho in d); '-' = curve ends:
  test-unseen  A2 63.20 66.01 68.30 69.22 69.37   ||   A4 60.70 62.61 63.24 - -
  test-seen    A2 70.42 72.55 73.88 74.44 74.74   ||   A4 70.16 71.53 - - -
  val          A2 68.69 70.87 72.50 73.72 73.92   ||   A4 68.22 69.90 - - -
  cv           A2 70.43 72.56 74.17 75.35 75.85   ||   A4 70.15 71.85 72.78 - -
f. SB-CF (A4) |delta rho| PER CITY, mean over 5 image orders (realised share). csv: f_budget_error_by_city *
  target        0.1           0.2           0.3           0.31          0.4           0.5         
  unseen tyrol-w    0.054(0.046)  0.109(0.091)  0.154(0.146)  0.158(0.152)  0.167(0.233)  0.140(0.360)
  unseen vienna     0.055(0.155)  0.110(0.310)  0.154(0.454)  0.156(0.466)  0.151(0.551)  0.091(0.591)
  unseen all images 0.001(0.100)  0.003(0.201)  0.003(0.300)  0.003(0.309)  0.008(0.392)  0.025(0.475)
  seen   austin     0.017(0.117)  0.036(0.236)  0.056(0.356)  0.057(0.367)  0.079(0.479)  0.062(0.562)
  seen   chicago    0.042(0.142)  0.082(0.282)  0.112(0.412)  0.112(0.422)  0.095(0.495)  0.071(0.571)
  seen   kitsap     0.048(0.052)  0.097(0.103)  0.141(0.159)  0.145(0.165)  0.176(0.224)  0.203(0.297)
  seen   all images 0.004(0.104)  0.007(0.207)  0.010(0.309)  0.010(0.318)  0.012(0.399)  0.023(0.477)
  Per-city shares differ by design: one controller over a mixed-city stream.
g. DAMAGE RATE %, refined tiles with g < -0.001 (g against that method's own base map). csv: g_damage_rate
  at about 790 GF (SB-CF target 0.31, thumbnail pipelines 0.56) | at rho 0.2 | every tile
  test-unseen  SB-CF 17.7|16.8|13.5   context A4 1.9|0.9|2.3   context A1 1.9|1.0|2.3
  test-seen    SB-CF 6.3|7.5|7.1   context A4 0.7|0.3|1.2   context A1 0.7|1.0|1.2
  val          SB-CF 4.0|4.3|4.2   context A4 0.7|0.5|1.1   context A1 0.6|0.3|1.1
  cv           SB-CF 8.1|7.8|8.2   context A4 1.5|1.5|2.3   context A1 1.4|0.9|2.3
h. TIME AND MEMORY (RTX 4500 Ada, batch 1, warm-up, median of 5 over val images). csv: h_*
  method: ms per image, peak GiB. Sessions use different code; do not mix them.
  second session: dense 2x 95 ms, 2.86 GiB; SB-CF 31 tiles (785 GF, the 790 GF point) 338 ms, 2.78 GiB
    full-res context-free 389 ms, 2.40 GiB; coarse 1024 + context-free 56 tiles 391 ms, 2.77 GiB; dense 3x 259 ms, 6.34 GiB
  first session: coarse 1024 91 ms, 0.78 GiB; context pipeline refine-all 607 ms, 2.38 GiB
    dense 2x 136 ms, 2.86 GiB; full-res context-free 479 ms, 2.38 GiB
  Not measured: coarse 1024 in the second session; SB-CF refine-all in either.
  demo totals: GPU sbcf tyrol-w1 (unseen) 0.53 s (13 tiles); GPU sbcf vienna1 (unseen) 0.43 s (50 tiles); GPU rnp austin1 (val) 0.84 s (26 tiles); CPU sbcf vienna1 (unseen) 8.97 s (41 tiles)
i. GATE 4 (RnP): FAILED, 0 of 3 budgets. csv: i_gate4_*
  Chosen on val (72 configs): S=5, lr=0.0001, tau=0, beta=0, classifier only. Val IoU range 68.89 to 70.56; SB-CF same tiles 70.57.
  fold-2 CV: rho method IoU @GF | SB-CF at that GF | method minus SB-CF [95%] | damaged% fixed% of unrefined pixels
    0.1 SB-CF           72.20 @520
    0.1 RnP             72.21 @1684 | 76.16 | -3.95 [-4.47,-3.40] | 0.013 0.016
    0.1 random-tile RnP 71.37 @1684 | 76.16 | -4.79 [-5.28,-4.31] | 0.015 0.016
    0.1 TENT            72.20 @1684 | 76.16 | -3.96 [-4.49,-3.41] | 0.018 0.023
    0.2 SB-CF           73.27 @665
    0.2 RnP             73.27 @1840 | 76.19 | -2.91 [-3.42,-2.39] | 0.009 0.012
    0.2 random-tile RnP 72.23 @1840 | 76.19 | -3.96 [-4.47,-3.51] | 0.013 0.015
    0.2 TENT            73.26 @1840 | 76.19 | -2.92 [-3.44,-2.40] | 0.015 0.019
    0.3 SB-CF           74.12 @791
    0.3 RnP             74.13 @1979 | 76.19 | -2.06 [-2.51,-1.64] | 0.008 0.009
    0.3 random-tile RnP 72.93 @1979 | 76.19 | -3.25 [-3.79,-2.81] | 0.013 0.014
    0.3 TENT            74.12 @1979 | 76.19 | -2.07 [-2.51,-1.64] | 0.013 0.016
  rho 0.1: RnP minus TENT +0.013 [+0.004,+0.024]; RnP minus random +0.84 [+0.61,+1.10]
  rho 0.2: RnP minus TENT +0.009 [+0.004,+0.016]; RnP minus random +1.05 [+0.78,+1.36]
  rho 0.3: RnP minus TENT +0.006 [+0.002,+0.010]; RnP minus random +1.19 [+0.93,+1.49]
  Why it failed: the decoder learns the refiner's answer on refined tiles but this barely changes other pixels, so the large adaptation cost buys nothing.
j. DEVIATIONS (docs/deviations.md, second freeze)
  09:25 Gate 3 (SB-CF) and Gate 4 (RnP) pre-registered in docs/gates.md. Not in PLAN.md. Test splits were already used in the first freeze, so any test number from these gates is a second look at the same test sets
  09:25 "The 1024 thumbnail coarse model" is read as `inria_coarse_A` (the one in final_configs), not the Gate 0 model
  09:25 The team's instruction to work autonomously replaces CLAUDE.md's "wait for the human to confirm" at gates and before the test run, for Gate 3 and Gate 4 on this day only
  09:36 Gate 3 PASSED: score (b), A4. LOCO 0.0078; at 789.7 GFLOPs CV +1.06 [+0.71, +1.40], val +0.52; 7 grid costs (631-790) meet all conditions. Tables: no tile / every tile within 0.0003 IoU of the full-image runs
  09:45 Gate 4 val grid: all 72 configs, no cut. Decoder 74.22 GFLOPs per pass. Chosen S=5, L=1e-4, tau=0, beta=0, classifier: val 70.56 against SB-CF 70.57 on the same tiles; no config beat SB-CF on val. Checked on 3 val images that adaptation lowers the loss and moves the 2x map towards the refiner on refined cores (no implementation fault found). Configs share one 20-step run per image and are read at steps 5, 10, 20 (same seeds, same trajectory)
  09:52 Gate 4 FAILED on fold-2 CV (0 of 3 budgets; matched-cost RnP minus SB-CF -3.95 / -2.91 / -2.06; minus TENT +0.013 / +0.009 / +0.006). No second freeze for RnP, no test run
  09:54 The qualitative unseen-city figure has no RnP panel: Gate 4 failed, so RnP is not run on any test image. Controls (ii) and (iii) are not run on test for the same reason
  09:54 Where a first-freeze A4 curve does not reach a cost, the cell is left empty and excluded from Holm
  10:01 Optional DeepGlobe Gate 3 study not run: no context-free DeepGlobe refiner exists and no new training is allowed today. Not pre-registered
  10:01 Wall-clock is in results/second_freeze/timing.csv, measured with new code (label maps assembled on the GPU), so it is not comparable with the first-freeze timing table; dense 2x is 95 ms here and was 136 ms there
  10:58 reproduce_main_table.py: val run agrees with zero difference; test mode rehearsed on val images under test names, not run on test. After the rehearsal, deleted the rebuilt tables under results/tmp/reproduce (own output)
  10:58 demo.py: SB-CF run on two test-unseen images (tyrol-w1, vienna1) without ground truth, after the frozen test run; RnP and --gt only on a val image, since RnP failed its gate
  10:58 The demo models are built without downloading the ImageNet weights (scripts/offline.py); outputs are identical to the usual loading path on all five Inria checkpoints
  16:20 paper_inputs/ collected (scripts/make_paper_inputs.py), no new experiment or test run. Derived on CPU from stored tables: A1 rows, intervals against the frontier, budget, per-city, damage and curve tables. vienna29 re-rendered on CPU for the qualitative panels (maps were not saved): IoU within 0.01 of the stored values
  DECISIONS where the instruction was open (docs/gates.md)
  Checkpoints: Thumbnail model `inria_coarse_A` (the 1024 coarse model of results/final_configs/inria.yaml, fold 1); 2x `inria_dense2x_coarse`; refiner `inria_gate0_refiner_nocontext`; 3x dense `inria_dense3x_coarse`
  Scores: Per 500-px tile core, from logits resampled to full resolution. (b) uses the uncalibrated 2x probabilities, as the table builder defines entropy q90. (c): each of (a), (b) is replaced by its empirical CDF over the fitting tiles (ties share the average rank), then the two are averaged
  Tile gain g_t: Eq. 1 with the first-freeze class weights: weighted error of the 2x tile minus weighted error of the context-free refined tile
  Fitting: val: isotonic estimate, A4 head, thresholds, tau0, running-mean start and CDFs from fold-2. fold-2 CV: 3-fold over whole images, everything from the other two folds. Test (only after a second freeze): isotonic estimate, head and CDFs from fold-2; thresholds, tau0, running-mean start from val
  Allocators: As implemented for the first freeze (tiles with zero isotonic gain estimate are skipped). A4: eta 0.1, k_max 0.6, 5 image orders. A7: K = 0.5 x sd of the score over the fitting tiles, 5 image orders
  Curves and matched cost: Targets 0, 0.02, ..., 1.00. Each target gives a realised cost C = 376 + extra + 100 x rho x 13.22; IoU at a given cost is linear interpolation per image order, then averaged. No value beyond the end of a curve
  Cost grid: C = 419.6 + 26.43 x j (the 2% steps including the thumbnail pass), restricted to [450, 1300]; the same costs for every candidate
  Leave-one-city-out: Fold-2 and val images; everything calibrated on two cities, the third is the stream, 5 orders; mean absolute (realised - 0.2) over 3 cities x 5 orders
  Choice among the 9 candidates: Score and allocation are chosen jointly. Qualifiers: LOCO error <= 0.02. Among them: highest mean CV IoU at costs 551.8, 684.0, 816.1 (2x + thumbnail + 10 / 20 / 30 tiles). If none qualifies: smallest LOCO error
  Frontier: Per split, upper concave hull of the four dense points measured on that split's images
  Gate 3 interval: Paired bootstrap over images, 10,000, seed 0; the frontier is resampled with the same images, hull vertices fixed from the point estimate. "Excludes zero" = lower end > 0
  Reported cost point: The grid cost with the largest CV margin over the frontier (val is shown there whatever it is). Success itself: any grid cost meeting all three conditions
  Random reference: Fixed k per image, mean of 20 draws
  RnP target: Refiner softmax on refined cores, averaged onto the 512 x 512 2x output grid over covered pixels; a cell is supervised if at least half covered and its max-prob >= tau. Loss: mean soft cross-entropy over supervised cells + beta x mean KL over a random 25% of cells with no refined coverage. Final output keeps refiner output on every refined core pixel
  RnP numerics: Decoder in eval mode (batch-norm statistics frozen, no dropout), float32; encoder as in inference (fp16 autocast). Fresh Adam per image. Seeds fixed per image. No refined tile: no adaptation and no adaptation cost
  RnP parameter sets: "classifier layer only" = the final 1 x 1 convolution; "whole decoder" = all decode_head parameters
  RnP cost: F_d = fvcore GFLOPs of one decoder forward at the cached feature sizes; backward counted as 2 x forward. Adaptation = (3S + 1) x F_d per adapted image, the same for both parameter sets (the team's formula; an upper bound for classifier-only). A cheaper classifier-only figure may be listed for information, never used in a gate. By hand, the decoder's fusing convolution alone is about 69 GFLOPs per pass, so adaptation will be expensive; the rule is not softened
  RnP stream orders: Val grid: image order 0 only (compute). CV and test: all 5 orders
  Val grid ties: Equal after rounding to 0.01 IoU: smaller S, then classifier only, then smaller L, tau 0, beta 0
  SB-CF at matched total cost: The chosen allocator's cost-IoU curve, extended linearly to the refine-every-tile point (376 + extra + 1322) and flat beyond it. RnP at target rho is compared with SB-CF at RnP's own total cost
  Controls (ii), (iii): (ii): the same number of tiles per image as RnP, drawn at random (fixed seed). (iii): same selection and refined cores as RnP; the loss is mean entropy over all 2x output cells; no tau, no beta; same cost as RnP
  Gate 4 success, formally: A budget passes if RnP - SB-CF >= 0.3 and RnP - (iii) >= 0.3. Need 2 of 3 budgets, and at rho = 0.2 both paired differences with a 95% lower end > 0
  Damage rate: Unrefined valid pixels correct under 2x and wrong after adaptation, as a share of unrefined valid pixels; the share fixed is reported beside it
k. README FACTS
  Reproduce: .venv\Scripts\python scripts\reproduce_main_table.py --splits test (val run: zero difference; test mode NOT executed)
  Install: Python 3.11, py -3.11 -m venv .venv; pip install torch==2.14.1 (cu130 index); pip install -r requirements.txt; pip install -e . --no-deps; pytest
  Not tried on a clean machine. Data: Inria and DeepGlobe, not redistributed. Download link is a placeholder.
  gainnet_checkpoints.zip: 288120773 bytes (288.1 MB), SHA-256 76758234e7b45876b4eecaf183906e20f9ac81443e7db6982d95c5148caf2598
