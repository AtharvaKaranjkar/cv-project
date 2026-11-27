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

## Open questions: the team must decide before selector training

1. **Gain bins (3.7).** The plan names the bins strong damage ... strong help but also
   says "quantiles of g_t". With about 10 percent damage, equal quintiles would put
   neutral tiles in the damage bins. The code follows "quantiles" literally.
2. **Dense map targets (3.5, 3.7).** Class-weighted cell fractions can exceed 1, which
   binary cross-entropy cannot take. The code clips them to 1.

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

## Bugs found and fixed

| Date | Found by | Bug | Effect |
|---|---|---|---|
| 2026-11-27 | Pilot simulator test (0.0315 IoU points, limit 0.01) | Validation left models in training mode, so the reference refine-all result used a coarse model in the wrong mode | Gain tables and saved checkpoints were not affected. After the fix the difference was 0.0018 points |
