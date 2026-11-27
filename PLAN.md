# GainNet: Research and Experimentation Plan (Version 2)

**Gain-aware selective refinement for ultra-high-resolution remote sensing segmentation**

BITS F459 Computer Vision, Team 11: Atharva Karanjkar, Arjav Bhatt, Himesh Soni, Yash Aroor, Aditya Sinha.
BITS Pilani Dubai Campus, I Semester 2026–27. Version 2.0, 27 November 2026.

This plan replaces Version 1. The project starts from an empty repository; no code from earlier repositories is used. Everything below is a specification to be implemented from scratch.

---

## 0. Changes from Version 1

| Change | Reason |
|---|---|
| Inria Aerial is the primary dataset; DeepGlobe is secondary | DeepGlobe labels are coarse region outlines, so full resolution has little to add and selection differences are small. Inria building outlines are precise and small buildings vanish at low resolution, so refinement has real headroom. |
| Thumbnail size for Inria chosen by a fixed rule (Gate 0) | If the thumbnail is too small the coarse model misses almost all buildings and every selector looks the same. |
| Tile grids changed: DeepGlobe 272-px tiles (81 per image), Inria 500-px tiles (100 per image), no partial tiles | 25 tiles per image (Version 1) was too coarse for budgets of 10 to 20 percent. |
| Two-fold cross-fitting of the segmenters | Gain tables exist for every training image, giving the selector about three times more data and the image-level estimate enough images. |
| New CV component C1: sampling-residual cue | Measures directly what the downsampling destroyed in each tile, which is the physical reason refinement helps. |
| New CV training signal: dense gain maps | The encoder learns where inside a tile refinement fixes or breaks pixels, not only a single number per tile. |
| Gradient reversal (C5) made conditional on a measured transfer drop, decided on seen cities only | Avoids spending days on a component that has nothing to fix, without using test data to decide. |
| Main Inria results reported on unseen cities (72 images) | The seen-city test split has only 15 images; intervals would be wide. |
| Pilot run on Day 1 | Catches pipeline bugs before long runs. |
| New analysis experiment E12 (where refinement gain lives) | A computer-vision analysis of gain against object size, boundary distance and lost detail. |

---

## 1. Rules That Apply Throughout

1. **Test splits are not touched until Section 14.** All choices are made on validation data. A result tuned on test data cannot be reported.
2. **Every run is logged** in `results/runs.csv` with config path, git commit, seed, hardware and start and end times.
3. **Decision rules (Gates 0, 1, 2) are fixed now** and are not changed after seeing numbers.
4. **Every long job is resumable**: checkpoints at least every 1,000 iterations and on exit, so a reboot costs minutes, not hours.
5. Priorities: **Must** (needed for the paper), **Should** (a reviewer will expect it), **Optional** (only if time remains).

---

## 2. Research Summary

### 2.1 Problem

Ultra-high-resolution (UHR) aerial images (Inria Aerial, 5000 × 5000 pixels at 0.3 m; DeepGlobe, 2448 × 2448 at 0.5 m) cannot be segmented at full resolution in one pass. The standard coarse-select-refine pipeline segments a downsampled thumbnail, chooses some tiles, re-segments them at full resolution and keeps the coarse prediction elsewhere. Existing methods choose tiles by uncertainty or predicted coarse error, assuming that a tile which is hard for the coarse model will be improved by refinement. This is often false: some hard tiles stay wrong at full resolution and some are made worse. Existing methods also give every image the same budget and are rarely tested on new cities.

### 2.2 Central idea

Refinement helps a tile only when two things are both true: **the downsampling destroyed visual detail in that tile**, and **that detail matters for the labels there** (near class boundaries, small objects). Neither uncertainty nor coarse error measures the first. GainNet measures both, learns from the measured outcome of refinement, and spends a fixed compute budget where the expected benefit is highest and the risk of damage is lowest.

### 2.3 Hypothesis

At equal total computational cost, a selector that combines the sampling residual (what the thumbnail lost) with coarse semantics, trained on measured refinement gain and damage, chooses better tiles than uncertainty-, error- and frequency-based selectors; a streaming budget controller allocates a fixed average budget better than a uniform per-image budget and stays on budget on unseen cities.

### 2.4 The GainNet components

| ID | Component | What it does | Type |
|---|---|---|---|
| C1 | Sampling-residual cue | Computes, per tile, the energy and edge structure of the detail lost by downsampling (full image minus upsampled thumbnail) | Core, CV |
| C2 | Gain-structured tile encoder | Two-stream encoder (semantic stream from the coarse pass, detail stream from C1) trained with dense gain-map supervision and a gain-contrastive loss with entropy-matched hard negatives | Core, CV |
| C3 | Risk-aware utility | Predicts probability and size of improvement and of damage; ranks tiles by expected utility with a risk parameter | Core |
| C4 | Streaming budget controller | Converts per-image estimated gain into a per-image tile count while keeping to a target average budget over a stream | Core |
| C5 | City-invariant tile features | Gradient reversal against a city classifier on the encoder | Conditional (Gate 2) |

### 2.5 Research questions

| ID | Question | Experiments |
|---|---|---|
| RQ1 | How large is the gap between oracle gain selection and entropy selection? How often do "hard" and "worth refining" disagree, and how often does refinement damage a tile? | E0, E12 |
| RQ2 | Does the sampling residual predict refinement gain beyond what the coarse prediction shows? | E4, E12 |
| RQ3 | At matched total cost, does GainNet select better tiles than uncertainty, error, frequency and residual baselines? | E1, E2 |
| RQ4 | Do dense gain-map supervision, the contrastive loss and risk-aware utility each contribute? | E3, E4, E5, E10 |
| RQ5 | Does the streaming controller improve accuracy at a fixed average budget and keep the realised budget on target on unseen cities? | E6 |
| RQ6 | How much does selection quality drop on unseen cities, and does C5 reduce the drop? | E7 |

### 2.6 Contributions and what must be checked

Each tool used (residual images, contrastive learning, gradient reversal) exists. The contributions are the formulations, the system and the evidence:

1. A measurement of how often coarse difficulty and refinement benefit disagree in UHR segmentation, and of refinement damage (E0, E12).
2. The sampling-residual cue: using the detail removed by the specific downsampling operator as a routing signal, combined with semantics (C1, C2).
3. Dense gain-map supervision for tile selection (C2).
4. Risk-aware expected-utility selection with damage as a first-class metric (C3).
5. A streaming budget controller judged by accuracy and by budget adherence under geographic shift (C4).
6. A matched-cost, city-held-out evaluation protocol.

**Literature check (Must, Days 1 to 4, one person):** for each contribution, search Google Scholar, arXiv and the CVPR, ICCV, ECCV, NeurIPS, ICLR, AAAI, WACV and IGARSS proceedings (2019 to 2026). Read in full: RUE (CVPR 2025), SparseRefine (ECCV 2024), PPN (AAAI 2020), MagNet (CVPR 2021), Anytime Dense Prediction (ICLR 2022), Revankar et al. (ICLR 2025), LDNet (ICME 2024), ISDNet (CVPR 2022), Learning to Downsample (ICLR 2022). For RUE in particular, record exactly how it uses high-frequency information, so the paper can state how the sampling-residual cue differs. Record every close paper with one sentence on the difference in `docs/related_work.md`. Do not write "first" in the paper unless this check supports it.

---

## 3. System Design

### 3.1 Notation

| Symbol | Meaning |
|---|---|
| I, I↓ | Full-resolution image; thumbnail (antialiased downsample) |
| Î | Thumbnail upsampled back to full resolution (bicubic) |
| R = Y(I) − Y(Î) | Sampling residual on luminance Y |
| t, T_i | A tile; the tiles of image i |
| s, b | Tile core size and context border |
| P^c, P^r | Coarse and refined class probabilities |
| g_t | Measured weighted gain of tile t (Eq. 1) |
| h_t, d_t | Help flag (g_t > ε), damage flag (g_t < −ε), ε = 0.001 |
| U_t | Risk-aware utility (Eq. 3) |
| ρ, ρ̄ | Fraction of tiles refined; target average fraction |
| C_coarse, C_sig, C_ref | GFLOPs of coarse pass, of the selection signal, of refining one tile |

### 3.2 Geometry

| | DeepGlobe | Inria |
|---|---|---|
| Image size | 2448 × 2448 | 5000 × 5000 |
| Thumbnail long side | 612 (1/4) | 640, 1024 or 1280, chosen at Gate 0 |
| Tile core s | 272 | 500 |
| Border b | 56 | 70 |
| Refiner input | 384 × 384 | 640 × 640 |
| Tiles per image | 81 (9 × 9) | 100 (10 × 10) |

Tile cores do not overlap and divide the image exactly. Borders outside the image are filled by edge replication for images and probabilities and by the ignore index for labels.

### 3.3 Fixed segmenters

- **Coarse model:** SegFormer-B0 (`nvidia/mit-b0` encoder from Hugging Face `transformers`) on the thumbnail.
- **Refiner:** SegFormer-B0 on the full-resolution crop (core plus border). **Context conditioning:** the coarse probabilities for the crop are resized to the decode head's fused feature map and concatenated to it before the final 1 × 1 classifier; the new classifier weights for these channels start at zero.
- **Context dropout:** during refiner training, with probability 0.3 the context is replaced by uniform probabilities; otherwise light Gaussian noise (σ = 0.05) is added before renormalising. This stops the refiner from copying overconfident coarse predictions.
- **Fusion:** the refined prediction replaces the coarse prediction on the tile core; border outputs are discarded.

### 3.4 Cross-fitting

The training pool of each dataset is split into two folds. Segmenter pair A (coarse and refiner) is trained on fold 1 and pair B on fold 2. Gain tables for fold-2 images are produced with pair A and for fold-1 images with pair B, so every training image gets gains from models that never saw it. Validation and test tables are produced with pair A, and pair A is the deployed system. The selector is trained on the tables of both folds.

### 3.5 Gain targets

For tile t with valid pixels Ω_t:

    g_t = (1/|Ω_t|) Σ_{p∈Ω_t} w_{y_p} ( 1[ŷ^c_p ≠ y_p] − 1[ŷ^r_p ≠ y_p] )        (1)

w_c is the inverse square root of class frequency in the training pool, normalised to mean 1. The **IoU-marginal gain** Δ_t (change in split-level mIoU when only tile t is refined, computed from confusion matrices) is a second target used in E3.

**Dense gain maps:** each tile core is divided into a 16 × 16 grid of cells. For each cell, store the weighted fraction of pixels fixed by refinement (coarse wrong, refined right) and broken by refinement (coarse right, refined wrong).

### 3.6 C1: Sampling-residual cue

Computed once per image while making the thumbnail:

1. Y = luminance of I (0.299R + 0.587G + 0.114B), in [0, 1].
2. Î = bicubic upsample of the thumbnail to full size; R = Y − Y(Î).
3. Sobel gradients of R; structure tensor smoothed with a Gaussian (σ = 2 pixels); eigenvalues λ1 ≥ λ2.
4. Per tile, on the 16 × 16 cell grid: **residual energy** (mean R²), **coherence** ((λ1 − λ2)/(λ1 + λ2 + 1e-6), energy-weighted mean), and per tile an **8-bin orientation histogram** of the residual gradient, weighted by gradient magnitude.

Interpretation: high energy means the thumbnail lost detail here. High coherence means the lost detail is straight, organised edges (building outlines, roads); low coherence means texture (forest canopy, fields). The cost of these operations is counted in C_sig. If profiling shows they take a noticeable share of runtime, compute them on the GPU.

### 3.7 C2: Gain-structured tile encoder

**Inputs per tile:**

- Semantic stream: coarse decoder features pooled to 4 × 4 (256 channels); coarse probabilities and entropy pooled to 16 × 16 (C + 1 channels).
- Detail stream: residual energy and coherence maps (16 × 16 × 2), log-scaled and normalised with training-pool statistics; orientation histogram (8).
- Scalar statistics: entropy mean, max and 90th percentile; margin mean; coarse class histogram; coarse edge density.

**Architecture:** semantic stream: two 3 × 3 conv layers (64 channels) on the 16 × 16 maps plus a linear layer on the flattened 4 × 4 features. Detail stream: two 3 × 3 conv layers (32 channels). The two streams are fused **at the 16 × 16 level** (concatenation followed by one 3 × 3 conv, 64 channels), so the network can learn where lost detail coincides with semantic boundaries. Global average pooling, concatenation with the detail histogram and scalar statistics, and a two-layer MLP give the embedding e_t (128-d). Target size: under 0.5 M parameters.

**Training signals:**

- **Dense gain-map head** (auxiliary): a 1 × 1 conv on the fused 16 × 16 map predicts the fix map and break map (binary cross-entropy against the stored cell fractions).
- **Gain-contrastive loss:** tiles are put into five gain bins (quantiles of g_t over the training pool: strong damage, mild damage, neutral, mild help, strong help). Supervised contrastive loss on a projection of e_t (128 → 64, L2-normalised) uses same-bin tiles as positives. **Hard negatives:** negatives whose mean coarse entropy is within τ_H = 0.05 of the anchor's have their denominator terms weighted by γ. Batches are built by entropy-stratified sampling (ten entropy deciles, equal draws). Variant: Rank-N-Contrast on continuous g_t.

### 3.8 C3: Risk-aware utility

Four heads on e_t: p_help (BCE, all tiles), μ+ = E[g | help] (Huber δ = 0.05, help tiles only), p_dmg (BCE, positives weighted by inverse damage rate), μ− = E[−g | damage] (Huber, damage tiles only).

    U_t = p_help · μ+ − λ · p_dmg · μ−        (3)

λ ∈ {1, 1.5, 2, 3} chosen on validation. Tiles with U_t ≤ 0 are never refined.

Total loss: L = L_util + α_map · L_map + α · L_con (+ β · L_adv if C5 is used).

### 3.9 C4: Streaming budget controller

Images arrive one at a time. For target ρ̄:

1. Estimate the image's available gain Ĝ_i. **Default:** Ĝ_i = mean over tiles of max(U_t, 0). **Variant:** a small image head (input: pooled coarse features, mean of e_t, 10-bin histogram of U_t) trained on G_i = mean_t max(g_t, 0).
2. Keep a running mean Ḡ of Ĝ (initialised from validation) and a budget balance D (allowance minus tiles spent).
3. k_i = clip(round(ρ̄ · |T_i| · Ĝ_i / Ḡ + η · D), 0, k_max), η = 0.1, k_max = ⌈0.6 |T_i|⌉.
4. Refine the top-k_i tiles by U_t, skipping U_t ≤ 0; unused tiles return to D.

Allocation methods compared (all use the same U_t ranking within an image):

| ID | Method | Streaming | Role |
|---|---|---|---|
| A1 | Fixed k_i = round(ρ̄ · \|T_i\|) | Yes | Standard baseline |
| A2 | Threshold on U_t set on validation to give ρ̄ | Yes | Strong simple baseline; may miss budget under shift |
| A3 | Controller, default estimate | Yes | Proposed |
| A4 | Controller, image-head estimate | Yes | Variant |
| A5 | Global top-K over the whole split | No | Offline reference |
| A6 | Oracle allocation with true gains | No | Upper bound |

### 3.10 C5: City-invariant features (conditional)

City classifier (128 → 64 → 3) on e_t through a gradient reversal layer, strength β_p = β · (2/(1 + exp(−10p)) − 1), β ∈ {0.1, 0.3, 1.0}. Used on Inria only and only if Gate 2 says so.

### 3.11 Cost accounting

    C_total = C_coarse + C_sig + k · C_ref        (4)

At a given budget C_budget, a method may refine k = floor((C_budget − C_coarse − C_sig)/C_ref) tiles. GFLOPs are measured with `fvcore` (or `thop`) at the exact input sizes; the residual cue's operations are counted analytically (operations per pixel × pixels). Wall-clock time is measured separately (E2).

---

## 4. Datasets and Splits

### 4.1 Inria Aerial Image Labeling (primary)

- Source: the official Inria Aerial Image Labeling project page. The download is several large 7z parts (tens of GB). **Start this download first on Day 1.** 7-Zip is needed to extract multi-part archives on Windows.
- Only the 180 training images (36 each from Austin, Chicago, Kitsap, West Tyrol, Vienna) have public labels; all evaluation uses these.
- Verify 5000 × 5000 RGB GeoTIFFs and binary masks (0 and 255 → 0 and 1).

| Split | Images | Rule |
|---|---|---|
| val | 15 | Images 1–5 of Austin, Chicago, Kitsap |
| test-seen | 15 | Images 6–10 of the seen cities |
| fold 1 | 39 | Images 11–23 of the seen cities |
| fold 2 | 39 | Images 24–36 of the seen cities |
| test-unseen | 72 | All images of West Tyrol and Vienna (primary Inria test) |

### 4.2 DeepGlobe Land Cover (secondary)

- Source: DeepGlobe 2018 Land Cover training set (commonly obtained from Kaggle; needs a Kaggle account and API token). 803 images 2448 × 2448 with masks.
- Classes: urban, agriculture, rangeland, forest, water, barren; "unknown" (black) is ignored (index 255). Map each mask pixel to the nearest valid colour and count corrected pixels.

| Split | Images |
|---|---|
| val | 100 |
| test | 183 |
| fold 1 | 260 |
| fold 2 | 260 |

Random assignment with seed 0. Save all splits as JSON in `splits/` and commit them.

### 4.3 Checks (Must)

1. No image in two splits (assertion script).
2. Image counts and class pixel percentages per split saved to `results/tables/dataset_stats.csv`.
3. Five image and mask overlays per dataset saved to `results/figures/data_check/` and inspected by a person.
4. Free disk space checked before extraction: plan for about 80 GB in total.

---

## 5. Phase 0: Environment (Day 1)

1. Record GPU (model, memory), driver, CUDA, CPU, RAM, free disk to `results/env/hardware.txt`.
2. Create the repository structure (CLAUDE.md, Section "Repository layout").
3. Create a Python environment (conda or venv, Python 3.11); install PyTorch with CUDA matching the driver, then `transformers`, `timm`, `numpy`, `pandas`, `pyarrow`, `scipy`, `scikit-learn`, `opencv-python`, `rasterio` or `tifffile`, `pillow`, `matplotlib`, `pyyaml`, `tqdm`, `fvcore`, `pytest`. Save `pip freeze` to `results/env/packages.txt`.
4. Confirm `torch.cuda.is_available()` and run a matrix multiply on the GPU.
5. Throughput test: 50 training iterations of SegFormer-B0 at batch 8 on the thumbnail size and of the refiner at its input size, mixed precision. Record time per iteration and peak memory, and adjust the schedule.

---

## 6. Phase 1: Pilot Run (Day 1, Must)

Before any long run, execute the whole pipeline on **20 Inria images** with very short training (500 iterations per model): data loading, coarse training, refiner training, gain-table generation for 5 images, the simulator unit test (Section 8.2), one baseline signal and one tiny selector. The aim is only to find bugs. Nothing from the pilot is reported.

---

## 7. Phase 2: Segmenters (Days 1–3)

### 7.1 Training recipe (both models, both datasets)

- AdamW; learning rate 6e-5 for the encoder, 6e-4 for the decoder; weight decay 0.01; 1,500 warm-up iterations; polynomial decay; mixed precision.
- Augmentation: flips, 90-degree rotations, mild colour jitter.
- Cross-entropy with ignore index 255.
- Coarse: default 20,000 iterations at batch 8. Refiner: default 30,000 iterations at batch 8 on random crops (sampled so at least 50 percent of Inria crops contain building pixels).
- Validate every 1,000 iterations; keep the best checkpoint by validation IoU (Inria building IoU; DeepGlobe mIoU).
- Adjust iteration counts to the measured throughput and record the change.

### 7.2 Gate 0: Inria thumbnail size (Day 2, Must)

Train fold-1 coarse models at thumbnail long sides 640, 1024 and 1280 (short schedule, 8,000 iterations each) and one **context-free** refiner on fold 1 (it is also used in E9). On val compute G(s) = building IoU(refine-all, context-free) − building IoU(coarse at s).

**Rule (fixed now):** choose the smallest s with G(s) ≤ 20 IoU points. If none qualifies, choose 1280. If G(1280) < 5 points, report to the team: refinement has too little to add on Inria at these scales and the plan needs review.

### 7.3 Final segmenters

For each dataset: pair A on fold 1 and pair B on fold 2 (coarse, then context-conditioned refiner using that pair's coarse model). Fit a temperature for each coarse model on val (minimise NLL) for calibrated-entropy baselines. Freeze all checkpoints and record their hashes.

**Check:** refine-all is clearly better than coarse-only on val for both datasets.

---

## 8. Phase 3: Gain Tables and Simulator (Days 3–5)

### 8.1 Gain tables

For every image in fold 1 (pair B), fold 2 (pair A), val, test, test-seen, test-unseen (pair A): run the coarse model once and the refiner on every tile. Store per tile:

| Field | Content |
|---|---|
| ids | dataset, split, fold, image_id, city, tile row and column, pixel box, valid-pixel count |
| semantic inputs | 4 × 4 × 256 features (float16); 16 × 16 probabilities and entropy (float16); scalar statistics |
| detail inputs | 16 × 16 residual energy and coherence; 8-bin orientation histogram |
| confusion | C × C confusion matrices of coarse and refined predictions on the core; the same restricted to pixels within 3 px of a ground-truth boundary |
| targets | weighted coarse error, weighted refined error, g_t, h_t, d_t, 16 × 16 fix and break maps |
| baselines | entropy mean (raw, calibrated), entropy q90, margin, cross-scale disagreement, RUE-style score, residual-energy mean |
| Inria objects | count of ground-truth buildings fully inside the core, binned by area (< 100, 100–400, 400–1600, > 1600 px), and how many each prediction detects (IoU ≥ 0.5) |

Per image: pooled coarse features, coarse-only and refine-all confusion matrices, measured GFLOPs. Storage: Parquet for scalar columns, compressed NumPy for arrays, one file per (dataset, split).

### 8.2 Simulator (Must)

One function used by every experiment: given selected tiles, sum refined confusion matrices of selected tiles and coarse matrices of the rest; return IoU per class, mIoU, building IoU, boundary IoU, damage statistics, small-building recall, realised ρ and GFLOPs.

**Unit test:** selecting no tiles and selecting all tiles must reproduce ordinary full-image coarse-only and refine-all results to within 0.01 IoU points. No experiment runs until this passes.

### 8.3 First diagnostics (val)

Histogram of g_t; damage rate under refine-all; Spearman correlation of g_t with entropy, with coarse error and with residual energy; scatter plots of g_t against entropy and against residual energy; distribution of per-image G_i.

---

## 9. Gate 1: Oracle Headroom (Experiment E0, Days 4–5)

On val, compute the primary metric at ρ ∈ {0.05, 0.1, 0.2, 0.3, 0.5} for coarse-only, refine-all, random (100 draws), calibrated entropy, error oracle and gain oracle. H(ρ) = metric(gain oracle) − metric(calibrated entropy).

| H(0.2) on Inria | Decision |
|---|---|
| ≥ 1.0 IoU point | Full plan |
| 0.3 to 1.0 | Full plan, with the paper's emphasis on C3 (damage), C4 (budget adherence), E12 and transfer |
| < 0.3 | Learned ranking cannot help much. Re-frame as an analysis of when selective refinement is worth its cost (E0, E2, E6, E12); report to the team before continuing |

Also report the gain-oracle versus error-oracle gap: this is the direct evidence that difficulty and benefit differ.

---

## 10. Phase 5: Baselines (Days 5–6)

| Signal | Definition | Extra cost |
|---|---|---|
| Random | 100 draws, mean and sd | 0 |
| Entropy mean | Raw and calibrated | ≈ 0 |
| Entropy q90 | 90th percentile per tile | ≈ 0 |
| Margin | Mean of 1 − (top-1 − top-2) | ≈ 0 |
| Cross-scale disagreement | Second coarse pass at 2× thumbnail size; fraction of pixels whose class differs | Extra pass (measured) |
| RUE-style | Entropy weighted by high-frequency energy of the tile. An adaptation of the RUE idea, not a reproduction of RUE; the paper must say so | Measured |
| Residual energy | Mean of C1 energy map, no learning | Residual cost |
| Predicted error MLP | 2-layer MLP (128, dropout 0.1) on scalar statistics, Huber on coarse error | Measured |
| Predicted gain MLP | Same, trained on g_t (the mid-semester method) | Measured |
| Error oracle / gain oracle | True values, reference only | Not deployable |

**Should:** a stronger single-pass model at its own cost on the accuracy-versus-cost plot (SegFormer-B2 at the thumbnail size, and B0 at 2× thumbnail size), to test whether the same compute is better spent on a dense pass.

---

## 11. Phase 6: GainNet Training (Days 6–9)

Built and tested in this order; each step must work before the next.

1. **C3 heads on scalar statistics only.** Check calibration of p_help and p_dmg (reliability diagram) and that U_t ranks at least as well as the gain MLP.
2. **C2 semantic stream only**, then **add the detail stream (C1)**, then **add the dense gain-map head**, then **add the contrastive loss** (γ = 1), then **hard negatives**. Each step is one row of Table T7.
3. **Embedding check:** UMAP of e_t on val coloured by g_t, by entropy and by residual energy.
4. **C4 controller and A1–A6** on val; five random image orders.
5. **Gate 2 and C5** (Section 12, E7).

**Hyperparameter search (val only):** α_map ∈ {0, 0.5, 1}; α ∈ {0, 0.1, 0.5, 1}; contrastive temperature ∈ {0.1, 0.2}; γ ∈ {1, 2, 4}; λ ∈ {1, 1.5, 2, 3}; learning rate ∈ {1e-3, 3e-4}; up to 100 epochs with early stopping. **Selection criterion:** mean oracle-gain capture over ρ ∈ {0.1, 0.2, 0.3} on val. One configuration per dataset. Every learned selector is trained with seeds 0, 1, 2.

---

## 12. Experiments

| ID | Question | Setup | Output | Priority |
|---|---|---|---|---|
| E0 | Is there headroom? | Section 9 | T2, F2 | Must |
| E1 | Does GainNet beat all baselines at fixed budgets? | All Section 10 signals and GainNet at ρ ∈ {0.1, 0.2, 0.3, 0.5}, fixed per-image budget (A1) | T3 (Inria unseen and seen), T4 (DeepGlobe) | Must |
| E2 | Does it hold at matched total cost and in wall-clock time? | Eq. 4; mIoU against GFLOPs; timing of final configurations; stronger dense models | T5, F3 | Must |
| E3 | Does the training target matter? | Same encoder trained on coarse error, g_t, Δ_t, and C3 utility | T6 | Must |
| E4 | Which inputs and training signals matter? | Semantic only; + detail stream; + gain-map head; + contrastive; + hard negatives; Rank-N-Contrast variant | T7, F4 | Must |
| E5 | Does risk modelling reduce damage? | λ sweep vs entropy and gain MLP | T8, F6 | Must |
| E6 | Does the budget controller help? | A1–A6 at ρ̄ ∈ {0.1, 0.2, 0.3} on DeepGlobe test and Inria test-unseen; realised ρ | T9, F5 | Must |
| E7 | How large is the transfer drop, and does C5 help? | Gate 2 below, then test-seen vs test-unseen | T10, F7 | Must (C5 conditional) |
| E8 | Robustness | Other Inria thumbnail sizes; B2 coarse model; tile sizes (DeepGlobe 204 / 408, Inria 250 / 1000) | T12 | Should (thumbnail, B2); Optional (tiles) |
| E9 | Does the refiner's coarse context matter? | Context-free refiner (from Gate 0) vs context-conditioned | Short table | Should |
| E10 | Component ablation | Full GainNet minus one component at a time | T11 | Must |
| E11 | Qualitative | Selected, missed and damaged tiles; residual maps; chosen by fixed rules | F8 | Must |
| E12 | Where does refinement gain live? | Mean g_t and each selector's capture as a function of building-size bin, distance to class boundary, residual energy decile and coherence decile | T13, F9 | Must |

**Gate 2 (decided on seen cities only, Day 8):** train the selector on two seen cities and evaluate on the third, for all three rotations (leave-one-city-out within the training pool). Compare with selectors evaluated on held-out images of the same cities. If the relative drop in oracle-gain capture at ρ = 0.2 is at least 10 percent, implement and tune C5 using the same leave-one-city-out scheme. Otherwise C5 is not built, and the paper reports that the selector transfers across cities, with the numbers.

---

## 13. Metrics and Statistics

| Metric | Definition |
|---|---|
| Building IoU (Inria), mIoU (DeepGlobe) | From summed confusion matrices of the split |
| Boundary IoU | IoU on pixels within 3 px of a ground-truth boundary |
| Small-building recall | Fraction of buildings under 400 px (about 36 m²) detected with IoU ≥ 0.5 |
| Oracle-gain capture | (method − coarse-only) / (gain oracle − coarse-only), same ρ |
| Spearman ρ_s | Rank correlation of scores with g_t, within each image, averaged |
| Damage rate | Fraction of refined tiles with g_t < −ε; net damaged weighted pixels |
| Cost | GFLOPs per image; ms per image (batch 1, 20 warm-up images, GPU synchronised, median of 5 passes, including thumbnail, residual, signal, cropping, refinement and stitching); peak memory |
| Budget adherence | Realised ρ, |realised − target|, 95th percentile of tiles per image |

**Statistics:** three selector seeds (mean ± sd); paired bootstrap over images, 10,000 resamples, 95 percent intervals for differences against each baseline; Holm correction within each table. **Practical significance (fixed now):** at least 0.5 IoU points, or at least 10 percent fewer GFLOPs at equal accuracy, with the interval excluding zero.

---

## 14. Freeze and Test Run (Day 10)

Write the final configuration of every method to `results/final_configs/`, commit, record the commit hash, then run all methods once on the test splits. No setting changes afterwards. If a bug is found after the test run, fix it, re-run everything on test, and record the re-run.

---

## 15. Tables and Figures to Produce

| ID | Content |
|---|---|
| T1 | Segmenters: coarse-only and refine-all on val and test, both datasets, both pairs; GFLOPs |
| T2 | E0 headroom on val |
| T3 | Inria main results: rows = all signals, GainNet, oracles; columns = building IoU at ρ 0.1/0.2/0.3/0.5, gain capture, damage rate, small-building recall at ρ 0.2; separate blocks for test-unseen and test-seen |
| T4 | DeepGlobe main results (same layout, mIoU) |
| T5 | Cost of each component (GFLOPs, ms, memory) |
| T6 | Training-target ablation |
| T7 | Input and training-signal ablation (E4) |
| T8 | Risk parameter and damage |
| T9 | Budget allocation A1–A6 with realised ρ |
| T10 | Transfer: Spearman and capture on seen vs unseen; C5 if run |
| T11 | Component ablation |
| T12 | Robustness |
| T13 | Gain and capture by building size, boundary distance, residual energy and coherence |
| F1 | Pipeline diagram |
| F2 | Headroom curves |
| F3 | Accuracy against GFLOPs, all methods, plus stronger dense models as points |
| F4 | Scatter: entropy vs g_t and residual energy vs g_t; UMAP of e_t |
| F5 | Distribution of per-image gain; controller allocation vs true gain |
| F6 | Damage rate against ρ for several λ |
| F7 | Transfer comparison |
| F8 | Qualitative maps |
| F9 | E12 curves |

Every figure is saved as PNG with the CSV of its plotted data.

---

## 16. Expected Results and Interpretation

| Hypothesis | Supported if | If not, we report |
|---|---|---|
| Difficulty ≠ benefit | Clear gain-oracle vs error-oracle gap; damage rate above a few percent | That difficulty is a good proxy on these data |
| Residual cue adds information | E4 detail-stream row improves Spearman and capture; residual energy correlates with g_t beyond entropy | That the coarse semantics already capture what is lost |
| GainNet beats baselines | Above all baselines at ρ 0.1–0.3 at matched GFLOPs, intervals excluding zero | Which baseline matches it and how much headroom remained |
| Controller helps | A3 above A1, near A5, realised ρ on target on unseen cities while A2 misses | How predictable per-image gain is |
| Transfer | Small drop, or a drop reduced by C5 | Size of the drop for every selector |

The most likely outcome is clear gains on Inria in damage reduction, small-building recall and budget adherence, and smaller ranking gains on DeepGlobe. Each outcome leads to a clear statement.

---

## 17. Schedule (12 working days from the first lab day)

| Day | GPU work | Parallel work | Exit check |
|---|---|---|---|
| 1 | Environment; start Inria download; DeepGlobe download; splits; pilot run | Literature check starts; synthetic gain table for selector code | Pilot passes end to end |
| 2 | Gate 0 (3 coarse models + context-free refiner, short schedules); DeepGlobe coarse A | Gain-table and simulator code | Thumbnail size fixed |
| 3 | Inria coarse A, B; Inria refiners A, B | Baselines code; C3 heads on synthetic data | Four Inria models frozen |
| 4 | DeepGlobe coarse B, refiners A, B; Inria gain tables | Simulator unit test on Inria; E0 Inria | Gate 1 decision recorded |
| 5 | DeepGlobe gain tables; cross-scale passes | E0 DeepGlobe; diagnostics; baselines trained | Baseline rows on val |
| 6–7 | FLOP and timing measurements | C1–C3 build-up and search on val | T7 val version |
| 8 | Optional B2 coarse for E8 | Gate 2; C5 if triggered; C4 on val | All components on val |
| 9 | – | Final choices; configuration freeze | Configs committed |
| 10 | Test run; wall-clock timing | E12 analysis | T1–T11, T13 filled |
| 11 | E8 robustness | Statistics, figures, qualitative maps | All tables and figures |
| 12 | – | Results package (Section 18) | Package sent |

**Cut list if time runs short (in this order):** E8 tile sizes; second robustness thumbnail; Rank-N-Contrast variant; C4 image-head variant (A4); B2 coarse model; E9. Never cut: E0, E1, E2, E3, E4, E5, E6, E10, E12.

### Team roles

| Role | Responsibility |
|---|---|
| R1 Data and segmenters (GPU owner) | Environment, data, splits, pilot, Gate 0, all segmenters |
| R2 Gain tables and simulator | Gain tables, simulator and unit test, E0, test run |
| R3 Representation | C1 residual cue, C2 encoder and losses, E4, E12, C5 |
| R4 Utility and budget | C3, C4, E3, E5, E6 |
| R5 Baselines, cost, analysis | Baselines, cost and timing, literature check, statistics, tables, figures |

R3 and R4 start on a **synthetic gain table** (same schema; gain correlated partly with entropy and partly with residual energy; about 10 percent negative gains) so their code is ready when real tables arrive.

---

## 18. Results Package for Writing the Paper

1. `results/main_results.csv`: one row per (dataset, split, method, budget, seed) with columns dataset, split, method, component_config, rho_target, rho_realised, gflops_per_image, ms_per_image, peak_mem_mb, primary_metric, miou, building_iou, boundary_iou, per-class IoU columns, small_building_recall, gain_capture, spearman, damage_rate, net_damaged_pct, seed.
2. `results/bootstrap.csv`: comparison, mean difference, 95 percent interval, Holm-adjusted p-value.
3. `results/costs.csv`, `results/env/`, `splits/`, `results/tables/dataset_stats.csv`.
4. `results/final_configs/` and the test-run commit hash.
5. `results/figures/` (PNG plus CSV for each).
6. `results/runs.csv`, `STATUS.md` (daily log) and `docs/deviations.md` (every change from this plan, every bug fixed, anything surprising).
7. Gate 0, 1 and 2 decisions with their numbers; `docs/related_work.md`.

---

## 19. Risks and Mitigations

| Risk | Sign | Mitigation |
|---|---|---|
| Small headroom | Gate 1 below 1 point | Follow Gate 1 rule |
| Thumbnail too small | Coarse finds almost no buildings | Gate 0 rule |
| Refiner copies context | Refine-all barely above coarse | Context dropout; E9 |
| Residual cue adds nothing | E4 detail row flat | Report it; the cue then serves as a baseline and E12 still explains where gain lives |
| Noisy gain labels | Low Spearman, high seed variance | Huber; binned contrastive; dense-map supervision; Δ_t check |
| Lab PC reboots or logs out | Training stops | Resumable checkpoints; run long jobs in a separate window; lock, do not log out |
| GPU slower than expected | Day 1 throughput | Shorten schedules; follow cut list |
| Windows data-loader problems | Hangs with workers > 0 | Main-guard in scripts; reduce workers; cache thumbnails |
| Close prior work found | Literature check | Re-state claims around what differs; cite prominently |
| Simulator mismatch | Unit test fails | Stop and fix before any experiment |

---

## 20. References

1. Wu et al. Patch Proposal Network for Fast Semantic Segmentation of High-Resolution Images. AAAI 2020.
2. Huynh et al. Progressive Semantic Segmentation (MagNet). CVPR 2021.
3. Qin et al. Boosting the Dual-Stream Architecture in Ultra-High Resolution Segmentation with Resolution-Biased Uncertainty Estimation. CVPR 2025.
4. Liu et al. Sparse Refinement for Efficient High-Resolution Semantic Segmentation. ECCV 2024.
5. Chen et al. Collaborative Global-Local Networks for Memory-Efficient Segmentation of Ultra-High Resolution Images. CVPR 2019.
6. Guo et al. ISDNet: Integrating Shallow and Deep Networks for Efficient Ultra-High Resolution Segmentation. CVPR 2022.
7. Jin et al. Learning to Downsample for Segmentation of Ultra-High Resolution Images. ICLR 2022.
8. Khosla et al. Supervised Contrastive Learning. NeurIPS 2020.
9. Zha et al. Rank-N-Contrast: Learning Continuous Representations for Regression. NeurIPS 2023.
10. Liu et al. Anytime Dense Prediction with Confidence Adaptivity. ICLR 2022.
11. Revankar et al. Scale-aware Recognition in Satellite Images under Resource Constraints. ICLR 2025.
12. Ji and Shan. LDNet: Semantic Segmentation of High-Resolution Images via Learnable Patch Proposal and Dynamic Refinement. ICME 2024.
13. Ganin et al. Domain-Adversarial Training of Neural Networks. JMLR 2016.
14. Guo et al. On Calibration of Modern Neural Networks. ICML 2017.
15. Cheng et al. Boundary IoU: Improving Object-Centric Image Segmentation Evaluation. CVPR 2021.
16. Xie et al. SegFormer: Simple and Efficient Design for Semantic Segmentation with Transformers. NeurIPS 2021.
17. Demir et al. DeepGlobe 2018: A Challenge to Parse the Earth through Satellite Images. CVPR Workshops 2018.
18. Maggiori et al. Can Semantic Labeling Methods Generalize to Any City? The Inria Aerial Image Labeling Benchmark. IGARSS 2017.
19. Geifman and El-Yaniv. SelectiveNet. ICML 2019.
