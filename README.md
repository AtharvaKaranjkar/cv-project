# GainNet

Gain-aware selective refinement for ultra-high-resolution remote sensing segmentation.
BITS F459 Computer Vision, Team 11. Specification: `PLAN.md`; working rules: `CLAUDE.md`;
results: `RESULTS_SUMMARY.md`; demo: `docs/DEMO.md`.

## 1. Reproduce the main result tables (one command)

After the installation (section 2), with the raw data in `data/` (section 3) and the
released checkpoints unzipped into the repository (section 6):

    .venv\Scripts\python scripts\reproduce_main_table.py --splits test

It checks the checkpoint hashes, rebuilds the needed per-tile tables from the checkpoints
and raw data, recomputes the tables below, compares them with the committed CSVs and prints
the largest difference of each (limit 0.02 IoU points). Everything is written to
`results/tmp/reproduce/`; no committed file is changed.

| Table | Content | Committed values |
|---|---|---|
| T1 | Dense points (coarse 1024, 2x, full-resolution context-free, 3x) | `results/test/` |
| T2 | First freeze: allocation at matched budget, Inria | `results/test/inria_*_allocation_matched.csv` |
| T3 | Context-free pipeline (post-test ablation E9) | `results/e9/allocation_matched.csv` |
| T4 | Second freeze: SB-CF and the dense frontier | `results/test_second_freeze/` |
| T5 | First freeze: allocation at matched budget, DeepGlobe | `results/test/deepglobe_test_allocation_matched.csv` |

Other uses:

    .venv\Scripts\python scripts\reproduce_main_table.py --splits val
    .venv\Scripts\python scripts\reproduce_main_table.py --splits test --rehearse
    .venv\Scripts\python scripts\reproduce_main_table.py --splits val --datasets inria

`--rehearse` runs the test code path on val images under test names and reads no test image.

**What has been run:** see section 7. `--splits test` itself was not executed after it was
written, because test splits are scored once; it shares its code with the rehearsal. RnP
has no test table (it failed its gate); its val and CV tables come from `scripts/gate4.py`.

## 2. Requirements and installation

- Windows 10/11 (developed on Windows 11 Pro), **Python 3.11.9** (3.11 only).
- NVIDIA GPU with a driver that supports CUDA 13.0 (developed with driver 581.80 on an RTX
  4500 Ada, 24 GB). Inference needs about 3 GB of GPU memory (6.3 GB for dense 3x);
  training at 1280 px needed 14 GB. The demo also runs on CPU.
- Exact package versions: `requirements.txt`. Main ones: PyTorch 2.14.1+cu130,
  transformers 5.24.1, numpy 2.4.6, pandas 3.1.1, scipy 1.17.1, pyarrow 26.0.1,
  Pillow 13.0.0, PyYAML 6.0.4, matplotlib 3.11.2, fvcore 0.1.5.post20221221, pytest 9.2.0.

PowerShell, in the repository folder:

    py -3.11 -m venv .venv
    .venv\Scripts\python -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130
    .venv\Scripts\python -m pip install -r requirements.txt
    .venv\Scripts\python -m pip install -e . --no-deps
    .venv\Scripts\python -m pytest

These install steps were not re-run on a clean machine.

Windows notes:

- Keep the repository path short (for example `C:\work\gainnet`) to stay under the
  Windows path-length limit.
- Run scripts from the repository folder with the venv's `python.exe`; no activation is
  needed. A different system Python (3.12+) will not work.
- Data loading keeps images in RAM and uses no DataLoader workers. Training holds many
  5000 x 5000 images in memory (the lab PC has 255 GB).
- Disk: about 15 GB for the data, 2.5 GB for checkpoints, a few GB for tables.
- Tests that need tables or checkpoints are skipped when these are absent.

## 3. Data

Neither dataset is redistributed here.

**Inria Aerial Image Labeling** (<https://project.inria.fr/aerialimagelabeling/>): the five
`aerialimagelabeling.7z.00x` parts (sizes in `configs/inria_download.yaml`, about 20 GB).
With 7-Zip installed:

    .venv\Scripts\python scripts\download_inria.py --sevenzip "C:\Program Files\7-Zip\7z.exe"

or download the parts by hand and run `scripts\extract_inria.py` (training images and
masks only). Result: `data/inria/images/*.tif` and `data/inria/gt/*.tif`, 180 of each.
Check with `scripts\check_inria.py`.

**DeepGlobe 2018 Land Cover**, training set (803 images of 2448 x 2448 with masks). We
obtained it through Kaggle (account and API token needed; keep `kaggle.json` out of git).
Put the files `<id>_sat.jpg` and `<id>_mask.png` directly in `data/deepglobe/`. Check with
`scripts\check_deepglobe.py`.

## 4. Splits

Committed in `splits/inria.json` and `splits/deepglobe.json`; do not regenerate them for
reproduction. Rules (`configs/datasets.yaml`, code `gainnet/data/splits.py`):

- Inria, seen cities Austin, Chicago, Kitsap, by image number within each city: val 1-5,
  test-seen 6-10, fold1 11-23, fold2 24-36. test-unseen: all of Tyrol-w and Vienna.
- DeepGlobe: random split with seed 0: val 100, test 183, fold1 260, fold2 260.

They were written with `scripts\make_splits.py --deepglobe-dir data\deepglobe`.

## 5. Training

One command per model; each reads the exact config used
(`results/run_configs/<run_id>.yaml`), resumes if interrupted, and needs the ImageNet
weights `nvidia/mit-b0` (downloaded once by Hugging Face).

    .venv\Scripts\python scripts\train.py <run_id>

| Order | run_id | Model | Hours on the lab GPU |
|---|---|---|---|
| 1 | `inria_gate0_coarse640`, `inria_gate0_coarse1024`, `inria_gate0_coarse1280` | Gate 0 coarse models | 0.5 / 1.2 / 1.8 |
| 2 | `inria_gate0_refiner_nocontext` | context-free refiner (released) | 2.4 |
| 3 | `inria_coarse_A`, `inria_coarse_B` | 1024 coarse models (A released) | 3.0 each |
| 4 | `inria_refiner_A`, `inria_refiner_B` | context refiners (after the coarse model of the pair; A released) | 2.5 each |
| 5 | `inria_dense2x_coarse` | 2x dense / SB-CF stage 1 (released) | 3.5 |
| 6 | `inria_dense3x_coarse` | 3x dense (released) | 4.9 |
| 7 | `deepglobe_coarse_A`, `deepglobe_coarse_B` | DeepGlobe coarse (A released) | 1.2 each |
| 8 | `deepglobe_refiner_A`, `deepglobe_refiner_B` | DeepGlobe refiners (A released) | 1.2 each |
| 9 | `deepglobe_dense2x_coarse` | DeepGlobe 2x dense | 1.4 |

Selector models (learned baselines and GainNet variants; not needed for T1-T5) need the
gain tables of folds 1 and 2:

    .venv\Scripts\python scripts\run.py segmenters gate1
    .venv\Scripts\python scripts\train_selectors.py baselines variants search chosen
    .venv\Scripts\python scripts\final_round.py
    .venv\Scripts\python scripts\prefreeze.py deepglobe baselines

SB-CF and RnP train nothing. The SB-CF allocator is fitted from the val and fold-2 tables
(`scripts\export_demo_state.py` saves it for the demo).

## 6. Released checkpoints

`scripts\make_release.py` builds `release/gainnet_checkpoints.zip`. Unzip it **in the
repository folder** (it contains `checkpoints/<run_id>/best.pt`).

**Download link:** `<PLACEHOLDER: link to gainnet_checkpoints.zip>`

<!-- release table -->

| File in the zip | Used for | Size (MB) | SHA-256 |
|---|---|---|---|
| `checkpoints/inria_dense2x_coarse/best.pt` | SB-CF stage 1; dense 2x; demo | 44.8 | `73d6bd9897d07714e27c8654e5664ea6d1e133069ddc4f4384f04912ab8b8d9a` |
| `checkpoints/inria_gate0_refiner_nocontext/best.pt` | context-free refiner; full resolution; demo | 44.8 | `6a25bdf78c05e8cffdde35f2d7c173ca916989570747cdf763acb5ef7793f701` |
| `checkpoints/inria_coarse_A/best.pt` | 1024 coarse model (first freeze, E9) | 44.8 | `8a17a5d9e8baf95ce114eb71c0537bcafe303587e571198a388f427d27857c53` |
| `checkpoints/inria_refiner_A/best.pt` | context refiner (first freeze) | 44.8 | `af565a674b59ea96e657e33a4885f8d40866ebd239fa8e3ff0dc704eee9e405a` |
| `checkpoints/inria_dense3x_coarse/best.pt` | dense 3x | 44.8 | `df8f1b8dbe3399aeae939b9b862e9f7b50b6f597a04de905d2cb691bc4ad74ee` |
| `checkpoints/deepglobe_coarse_A/best.pt` | DeepGlobe coarse (first freeze) | 44.9 | `c66a313efdd567879053388121506bd1ff196a44a2910b44250b51f1ca042f18` |
| `checkpoints/deepglobe_refiner_A/best.pt` | DeepGlobe refiner (first freeze) | 44.9 | `8398d97087a566b0dd60208cce5e2254e7a0fcb7d173a86eac4b3bbc61ac244d` |
| **gainnet_checkpoints.zip** | all of the above | 288.1 | `76758234e7b45876b4eecaf183906e20f9ac81443e7db6982d95c5148caf2598` |

## 7. Checks run on this code

<!-- checks -->

Run on 2026-11-30 on the lab PC:

- `reproduce_main_table.py --splits val`: all six comparisons (T1, T2, T3, T4 SB-CF, T4
  frontier, T5) agree with the committed CSVs with a largest difference of 0.00000 IoU
  points; 21 minutes (`results/second_freeze/reproduce_val_differences.csv`).
- `reproduce_main_table.py --splits test --rehearse`: ran to the end in 30 minutes. Its
  rows match the committed test CSVs key for key (checked separately), and its dense values
  (val images) equal the committed val values.
- `--splits test`: **not run**. Expect about 30 minutes.
- Both runs used this PC's data, environment and checkpoints. The installation steps of
  section 2 and the release zip were not tried on a clean machine.
- `pytest`: 93 passed.

## 8. Demo

    .venv\Scripts\python demo.py --image data\inria\images\vienna1.tif --budget 0.2 --method sbcf

Options: `--folder <dir>` (a key press per image), `--method {sbcf,rnp}`, `--device
{cuda,cpu}`, `--gt <mask or folder>`, `--save <dir>`, `--no-show`. Works offline. Exact
commands for presentation day: `docs/DEMO.md`.

<!-- demo timings -->

Timings measured on 2026-11-30 (lab PC: RTX 4500 Ada; CPU Threadripper PRO 7995WX, 32
threads), `--budget 0.2`, models loaded once. "total" excludes reading the file (0.1 to
0.2 s) and drawing the window.

| Image | Method | Device | Tiles refined | GFLOPs | 2x pass | score + choose | refine | adapt | total |
|---|---|---|---|---|---|---|---|---|---|
| tyrol-w1 (unseen) | sbcf | GPU | 13 | 547 | 0.08 s | 0.30 s | 0.15 s | - | 0.53 s |
| vienna1 (unseen) | sbcf | GPU | 50 | 1036 | 0.08 s | 0.15 s | 0.20 s | - | 0.43 s |
| austin1 (val) | rnp | GPU | 26 | 1907 | 0.08 s | 0.30 s | 0.21 s | 0.25 s | 0.84 s |
| vienna1 (unseen) | sbcf | CPU | 41 | 918 | 1.66 s | 4.10 s | 2.67 s | - | 8.97 s |

Model loading: about 1.2 s on the GPU (with warm-up), 0.2 s on the CPU, plus a few seconds
to import PyTorch. `--budget` is a target share for a stream of images: the controller gives
hard images more tiles (13 against 50 above; 41 when vienna1 is the first image).

## Working notes

- Long jobs: `.venv\Scripts\python scripts\launch.py <run_id> <script> [args]` opens a
  separate window and appends to `results\logs\<run_id>.log`.
- Training checkpoints are atomic; the last two plus `best.pt` are kept.
- Off-PC copy: `.venv\Scripts\python scripts\backup.py <folder>`.
- Every run is listed in `results/runs.csv`; deviations in `docs/deviations.md`; gate
  decisions in `docs/gates.md`.
