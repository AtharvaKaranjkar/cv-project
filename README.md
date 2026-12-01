# GainNet

Budgeted selective refinement for ultra-high-resolution (UHR) aerial image segmentation.
BITS F459 Computer Vision, Team 11, BITS Pilani Dubai Campus.

A segmenter labels a small copy of a large aerial image, a few tiles are chosen and segmented
again at full resolution, and the coarse labels are kept elsewhere, under a fixed compute
budget. We measure the three choices separately (which tiles, how many per image, and which
baseline of equal cost) with frozen SegFormer-B0 models on Inria Aerial and DeepGlobe, and
propose a streaming budget controller (A4). Main findings: on unseen cities, sharing the budget
across images matters more than ranking tiles better; coarse context given to the refiner hurts
it under city shift; and one dense pass at twice the thumbnail resolution beats the planned
selective pipeline on Inria at equal cost. A second pipeline, designed after the first test run
(SB-CF: dense 2x pass, then a context-free refiner on the tiles chosen by entropy and A4), is
**1.23 IoU points above the dense frontier on unseen cities** at 790 GFLOPs per image.

Also in this repository: the research plan [`PLAN.md`](PLAN.md), all results
[`RESULTS_SUMMARY.md`](RESULTS_SUMMARY.md), gate decisions [`docs/gates.md`](docs/gates.md) and
deviations [`docs/deviations.md`](docs/deviations.md).

All commands below are for **Windows PowerShell, run in the repository folder**.

## Install

Tested on Windows 11 Pro with **Python 3.11.9** (3.11 only), an **NVIDIA RTX 4500 Ada (24 GB)**,
driver 581.80, PyTorch 2.14.1 + CUDA 13.0. Inference needs about 3 GB of GPU memory (6.3 GB for
dense 3x); training needed 14 GB. Keep the path short, for example `C:\work\gainnet`.

```powershell
git clone https://github.com/AtharvaKaranjkar/cv-project.git
cd cv-project
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pip install -e ".[train,test]"
.venv\Scripts\python -m pytest
```

`requirements.txt` pins the versions used for the reported numbers. No activation is needed.
These steps have not been tried on a clean machine. Tests that need data tables or checkpoints
are skipped when those are absent.

## Data

Neither dataset is redistributed here, and `data/` is not tracked.

### Inria Aerial Image Labeling

Official page: <https://project.inria.fr/aerialimagelabeling/>. Files: the five parts
`aerialimagelabeling.7z.001` to `.005` (about 20 GB, from
`https://files.inria.fr/aerialimagelabeling/`; sizes in `configs/inria_download.yaml`). Only the
**180 labelled training images** (36 each of Austin, Chicago, Kitsap, West Tyrol, Vienna,
5000 x 5000) and their masks are used. Install [7-Zip](https://www.7-zip.org/), then:

```powershell
.venv\Scripts\python scripts\download_inria.py --sevenzip "C:\Program Files\7-Zip\7z.exe"
.venv\Scripts\python scripts\check_inria.py
```

The first command downloads (resumable) and extracts. If you downloaded the parts by hand into
`data\inria_archive\`, extract with:

```powershell
.venv\Scripts\python scripts\extract_inria.py --sevenzip "C:\Program Files\7-Zip\7z.exe" --archive data\inria_archive\aerialimagelabeling.7z.001 --out data\inria
```

### DeepGlobe 2018 Land Cover

The land cover training set of the DeepGlobe 2018 challenge (<http://deepglobe.org/>): 803
images of 2448 x 2448 with masks. We obtained it through Kaggle (needs an account; keep
`kaggle.json` outside the repository). Check with `.venv\Scripts\python scripts\check_deepglobe.py`.

### Expected layout

```
data\inria\images\austin1.tif ... vienna36.tif      (180 files)
data\inria\gt\austin1.tif ... vienna36.tif          (180 masks, same names)
data\deepglobe\<id>_sat.jpg and <id>_mask.png       (803 pairs)
```

### Splits

Committed in [`splits/inria.json`](splits/inria.json) and
[`splits/deepglobe.json`](splits/deepglobe.json). Use them as they are. Rules are in
`configs/datasets.yaml` and `gainnet/data/splits.py`; `scripts/make_splits.py` wrote them.

| Inria split | Images |
|---|---|
| val | Austin, Chicago, Kitsap 1-5 (15) |
| test-seen | Austin, Chicago, Kitsap 6-10 (15) |
| fold1 / fold2 (training) | Austin, Chicago, Kitsap 11-23 / 24-36 (39 / 39) |
| test-unseen | all of West Tyrol and Vienna (72); no model or setting used them |

DeepGlobe: random split with seed 0: val 100, test 183, fold1 260, fold2 260.

**How often the test splits were read.** In the first freeze each test split was scored once,
with no setting chosen on test. Some ablations (context-free refiner, DeepGlobe dense model)
were finished after that run. SB-CF was designed after it, pre-registered on validation data,
frozen again and scored once, so **Table 7's SB-CF numbers are a second look at the same test
sets**. The demo has also been run on a few unseen-city images without their masks.

## Reproduce the main tables

The numbers refer to the paper's Table 4 (allocation rules) and Table 7 (SB-CF against the
dense frontier at equal GFLOPs).

### (a) From the saved outputs: no GPU, no data, a few seconds

```powershell
.venv\Scripts\python scripts\paper_tables.py
```

It prints both tables and checks every IoU and budget error against the paper, and Table 7
against the test CSVs and a frontier recomputed from per-image confusion counts. It ends with
`all 58 checks passed`. Only numpy and pandas are needed.

| Table | Read from | Originally written by |
|---|---|---|
| 4 | `results/test/*_allocation_matched.csv`, `*_allocation_nominal.csv` | `scripts/test_run.py` |
| 7 | `paper_inputs/csv/c_main_table_790.csv` | `scripts/make_paper_inputs.py`, from stored per-tile tables |
| 7 (cross-check) | `results/test_second_freeze/`, `results/test/*_confusion.csv` | `scripts/sbcf_test.py`, `scripts/test_run.py` |

### (b) From the data and the released weights: GPU

This rebuilds per-tile tables from the images and compares them with the committed CSVs
(limit 0.02 IoU points). Outputs go to `results/tmp/reproduce/`; no committed file changes.

```powershell
New-Item -ItemType Directory -Force checkpoints | Out-Null
Copy-Item -Recurse -Force weights\* checkpoints\
.venv\Scripts\python scripts\reproduce_main_table.py --splits val
```

The `val` run was executed on 2026-11-30: 21 minutes, largest difference 0.00000. For the test
tables replace `val` with `test` (about 0.5 GPU hours). **`--splits test` reads the test images
again and has not itself been run**; the same code path was rehearsed on val images
(`--splits test --rehearse`). It covers the matched-budget IoU of Table 4 and SB-CF against the
frontier of Table 7, not Table 4's budget-error columns or every row of Table 7.

### (c) From scratch: training, about 30 GPU hours on the RTX 4500 Ada

This is the recorded order of the study. It has **not** been re-run end to end. The test scripts
refuse to overwrite existing results and check checkpoint hashes against
`results/final_configs/`, so retrained models need a fresh results folder and new frozen
configs. Training needs the ImageNet weights `nvidia/mit-b0` (downloaded once).

```powershell
# 1. data (above), then the models (hours per group in the comments); each resumes
$runs = @(
  "inria_gate0_coarse640", "inria_gate0_coarse1024", "inria_gate0_coarse1280"      # 3.5 h
  "inria_gate0_refiner_nocontext"                                                  # 2.4 h
  "inria_coarse_A", "inria_coarse_B", "inria_refiner_A", "inria_refiner_B"         # 11 h
  "inria_dense2x_coarse", "inria_dense3x_coarse"                                   # 8.4 h
  "deepglobe_coarse_A", "deepglobe_coarse_B", "deepglobe_refiner_A", "deepglobe_refiner_B"  # 4.8 h
)
foreach ($r in $runs) { .venv\Scripts\python scripts\train.py $r }

# 2. gain tables and selectors (val and training folds only)
.venv\Scripts\python scripts\run.py segmenters gate1
.venv\Scripts\python scripts\run.py segmenters --config configs\pipeline_deepglobe.yaml
.venv\Scripts\python scripts\train_selectors.py baselines variants search chosen
.venv\Scripts\python scripts\final_round.py
.venv\Scripts\python scripts\prefreeze.py inria signal matched locobudget rule e6 target e12 loco
.venv\Scripts\python scripts\prefreeze.py deepglobe signal baselines matched e6 target e12

# 3. first freeze and its single test run (Table 4)
.venv\Scripts\python scripts\make_final_configs.py
.venv\Scripts\python scripts\test_run.py inria --approved-by-team
.venv\Scripts\python scripts\test_run.py deepglobe --approved-by-team
.venv\Scripts\python scripts\e9.py tables dense3x analyse diagnose figures

# 4. second freeze (Table 7)
.venv\Scripts\python scripts\second_freeze.py tables
.venv\Scripts\python scripts\gate3.py
.venv\Scripts\python scripts\sbcf_test.py --run
.venv\Scripts\python scripts\export_demo_state.py
.venv\Scripts\python scripts\make_paper_inputs.py
.venv\Scripts\python scripts\paper_tables.py
```

The last command compares with the paper's values, so retrained models will show differences.

## Trained weights

All weights needed for the two main tables are in [`weights/`](weights/), tracked with git (each
file is under 100 MB, so no external download is needed). There are no selector weight files:
Table 4 and SB-CF rank tiles by entropy, and the A4 image head is a ridge regression fitted from
the tables (the SB-CF one is saved in `results/final_configs/inria_sbcf_allocator.npz`).

| File | Model | Used for | MB | SHA-256 (first 16) |
|---|---|---|---|---|
| `weights/inria_dense2x_coarse/best.pt` | dense 2x SegFormer-B0 | SB-CF stage 1, frontier, demo | 44.8 | `73d6bd9897d07714` |
| `weights/inria_gate0_refiner_nocontext/best.pt` | context-free refiner | SB-CF, full resolution, demo | 44.8 | `6a25bdf78c05e8cf` |
| `weights/inria_coarse_A/best.pt` | coarse (1024) | Tables 4 and 7 | 44.8 | `8a17a5d9e8baf95c` |
| `weights/inria_refiner_A/best.pt` | context refiner | Tables 4 and 7 | 44.8 | `af565a674b59ea96` |
| `weights/inria_dense3x_coarse/best.pt` | dense 3x | frontier of Table 7 | 44.8 | `df8f1b8dbe3399ae` |
| `weights/deepglobe_coarse_A/best.pt` | DeepGlobe coarse (612) | Table 4 | 44.9 | `c66a313efdd56787` |
| `weights/deepglobe_refiner_A/best.pt` | DeepGlobe context refiner | Table 4 | 44.9 | `8398d97087a566b0` |

## Demo

SB-CF on one image of any size (TIFF, JPG or PNG). Offline: it never trains or downloads.

```powershell
.venv\Scripts\python scripts\demo.py data\inria\images\austin1.tif --gt data\inria\gt\austin1.tif
.venv\Scripts\python scripts\demo.py data\inria\images\vienna1.tif --show
```

It saves `demo_out\<name>_sbcf.png` (input, coarse prediction, refined tiles outlined, final mask
overlay) and prints the tiles refined, GFLOPs and wall-clock time; with `--gt` also building IoU
of the coarse map and of SB-CF. Options: `--budget` (default 0.31, the frozen operating point of
about 790 GFLOPs), `--device cpu`, `--out <folder>`, `--show`.

| Input (measured 2026-12-01, RTX 4500 Ada) | Tiles | Pipeline time |
|---|---|---|
| `austin1.tif`, 5000 x 5000, val | 41 of 100 | 0.7 to 0.8 s |
| `vienna1.tif`, 5000 x 5000, unseen city | 60 of 100 | 0.7 to 0.8 s |
| 1730 x 1190 JPG crop | 3 of 12 | 0.3 s |
| `vienna1.tif`, CPU only | 60 of 100 | 10.7 s |

Loading the models adds about 1.2 s, and a whole GPU run with reading and saving takes about 3 s
(after Python has imported its libraries). The tile count follows the budget controller, so it
differs between images. The models were trained at 0.3 m per pixel; very small images may have no
tile refined. Presentation-day notes: [`docs/DEMO.md`](docs/DEMO.md).

## Repository layout

| Folder | Content |
|---|---|
| `gainnet/` | Python package: data, models, training, tables, selectors, budget rules, evaluation |
| `scripts/` | command-line entry points, including `paper_tables.py` and `demo.py` |
| `src/` | SB-CF inference and allocator code (second freeze) |
| `configs/` | YAML settings |
| `splits/` | split files |
| `results/` | result CSVs, frozen configs, run logs, plots |
| `paper_inputs/` | numbers and CSVs collected for the paper |
| `weights/` | trained weights used by the main tables and the demo |
| `tests/` | pytest suite |
| `docs/` | gates, deviations, demo notes; old working notes in `docs/dev_notes/` |
| `release/` | checksums of the checkpoint archive |

Figures that contain dataset imagery are not tracked, so a few image links in older documents do
not resolve. `demo.py` in the root is the earlier demo (it also shows the rejected RnP method);
use `scripts\demo.py`.

## Results

IoU in percent: building IoU on Inria, mIoU on DeepGlobe. Generated by
`scripts\paper_tables.py --markdown` from the CSVs.

**Table 4. Allocation rules with the frozen tile score.** IoU at a matched 20% budget; |err| is
the absolute error of the realised budget at the 20% target.

| Allocation | Inria unseen IoU | Inria unseen \|err\| | Inria seen IoU | Inria seen \|err\| | DeepGlobe IoU | DeepGlobe \|err\| |
|---|---|---|---|---|---|---|
| A1 fixed per image | 48.61 | 0.000 | 65.34 | 0.000 | 71.65 | 0.002 |
| A2 validation threshold | 51.65 | 0.045 | 66.41 | 0.005 | 72.60 | 0.010 |
| A7 self-correcting threshold | 51.44 | 0.021 | 66.44 | 0.009 | 72.60 | 0.009 |
| A4 controller (ours) | 50.41 | 0.002 | 66.27 | 0.012 | 72.51 | 0.002 |
| A5 global top-K (offline) | 51.66 | 0.000 | 66.42 | 0.000 | 72.60 | 0.000 |
| A6 oracle allocation | 52.49 | 0.000 | 66.81 | 0.000 | 74.01 | 0.000 |

**Table 7. Second freeze, at a matched cost of 790 GFLOPs** (Inria test). "ns": not significant
after Holm correction; "-": the curve ends before this cost.

| At 790 GFLOPs | Unseen IoU | Unseen vs frontier | Seen IoU | Seen vs frontier |
|---|---|---|---|---|
| Dense frontier | 65.55 | - | 72.04 | - |
| Context pipeline, A2 | 59.57 | -5.99 | 72.90 | +0.86 ns |
| Context pipeline, A4 | 56.17 | -9.39 | 70.97 | -1.07 |
| Thumbnail + context-free, A2 | 68.54 | +2.99 | 73.99 | +1.96 ns |
| Thumbnail + context-free, A4 | 63.27 | -2.28 | - | - |
| SB-CF, random tiles | 64.69 | -0.87 | 71.42 | -0.61 |
| SB-CF, A4 | 66.78 | +1.23 [+0.79, +1.73] (Holm p = 0.002) | 72.81 | +0.77 [+0.26, +1.43] (Holm p = 0.006) |

SB-CF is not the best selective configuration (thumbnail + context-free with A2 is higher at this
cost, a post-test observation), and it is not faster than the dense 2x model in wall-clock time.

## Citation and team

```bibtex
@misc{gainnet2026,
  title  = {Where to Look Closer? Gain, Allocation and Resolution in Budgeted Selective
            Refinement for Ultra-High-Resolution Segmentation},
  author = {Karanjkar, Atharva and Bhatt, Arjav and Soni, Himesh and Aroor, Yash and Sinha, Aditya},
  year   = {2026},
  note   = {BITS F459 Computer Vision course project, BITS Pilani, Dubai Campus}
}
```

Team 11: Atharva Karanjkar, Arjav Bhatt, Himesh Soni, Yash Aroor, Aditya Sinha.
