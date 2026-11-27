# CLAUDE.md: Instructions for Claude Code in this repository

## What this project is

GainNet is a BITS F459 (Computer Vision) research project by Team 11. It studies **gain-aware selective refinement for ultra-high-resolution (UHR) remote sensing segmentation**: segment a downsampled thumbnail, choose which tiles to re-segment at full resolution, and keep the coarse prediction elsewhere, under a fixed compute budget.

The full specification is in **PLAN.md**. Read all of it before writing any code, and re-read the relevant section before starting each phase. If anything in this file conflicts with PLAN.md, PLAN.md wins on research decisions and this file wins on how to work.

This repository starts from scratch. Do not copy code from any other repository. Standard public libraries (PyTorch, Hugging Face `transformers`, etc.) are fine.

## Non-negotiable research rules

1. **Never use test splits (test, test-seen, test-unseen) for any choice.** Not for hyperparameters, thresholds, early stopping, checkpoint selection, Gate decisions or debugging. Test evaluation happens once, in PLAN.md Section 14, after the human confirms the configuration freeze.
2. **Never change a Gate rule or a pre-registered threshold** (PLAN.md Sections 7.2, 9, 12, 13). If a rule seems wrong, stop and explain to the human.
3. **Log every run** to `results/runs.csv` (run_id, date, phase, dataset, config_path, git_commit, seed, gpu, start_time, end_time, status, notes). Commit code before launching a run so the hash is real.
4. **Every result must be reproducible from a config file.** No hard-coded hyperparameters in scripts; use YAML configs in `configs/`.
5. **Fix seeds** (Python, NumPy, PyTorch) in every script.
6. **Do not fabricate or estimate results.** If something did not run, the table cell stays empty and the reason goes in `docs/deviations.md`.
7. **Record every deviation** from PLAN.md in `docs/deviations.md` with date and reason.

## Machine: Windows lab PC

- The machine is a shared Windows PC in the college lab. Use paths via `pathlib`; never hard-code `C:\Users\...`. Keep the repository path short (for example `C:\work\gainnet`) to avoid Windows path-length problems.
- Every script with a DataLoader must use `if __name__ == "__main__":` (Windows spawns worker processes). Start with `num_workers=4`; reduce if loaders hang.
- **Long jobs (anything over about 10 minutes) must survive this Claude Code session ending.** Launch them in a separate window, for example with PowerShell `Start-Process` running a script that writes stdout and stderr to `results/logs/<run_id>.log`. Then check progress by reading the log. Tell the human how to check the job themselves.
- **All training is resumable:** save a checkpoint (model, optimiser, scheduler, scaler, iteration, RNG state) every 1,000 iterations and on exit; on start, resume automatically from the latest checkpoint for that run_id.
- Check free disk space before downloads and extraction. Datasets plus tables need about 80 GB.
- If the GPU is shared with other users, check `nvidia-smi` before launching and do not kill other people's processes.

## Ask the human before

- Downloading anything over 1 GB, or installing system-level software (7-Zip, Git, CUDA, drivers).
- Deleting any file outside `results/tmp/` or any checkpoint.
- Anything needing an account or credentials (Kaggle API token, GitHub login, dataset registration). The human enters credentials themselves; never print, log or commit them. `kaggle.json` and any `.env` files must be in `.gitignore`.
- Running on test splits (PLAN.md Section 14).
- Any change to a research decision in PLAN.md.

## Repository layout

```
gainnet/
  CLAUDE.md  PLAN.md  LAB_START_HERE.md  README.md  STATUS.md
  pyproject.toml          # package metadata and dependencies
  configs/                # YAML: datasets, models, selectors, experiments
  gainnet/                # Python package
    data/                 # dataset readers, splits, tiling, thumbnails
    models/               # coarse SegFormer-B0, context-conditioned refiner
    train/                # segmenter training (resumable)
    cues/                 # C1 sampling-residual cue
    tables/               # gain-table builder and schema
    sim/                  # selection simulator (confusion-matrix based)
    signals/              # baseline selection signals
    selector/             # C2 encoder, C3 heads, losses, sampler, C5 GRL
    budget/               # C4 controller and allocation methods A1-A6
    evaluation/           # metrics, cost (GFLOPs), timing, statistics, figures
  scripts/                # thin command-line entry points, one per step
  tests/                  # pytest; includes the simulator unit test
  splits/                 # split JSON files (committed)
  results/                # CSVs, small tables, figures, logs (committed except large logs)
  docs/                   # deviations.md, related_work.md, gate decisions
  data/  checkpoints/  gain_tables/   # large, git-ignored
```

## How to work

- Work phase by phase in the order of PLAN.md. At the start of each session read `STATUS.md` to see where things stand; at the end of each session (or when the human says they are leaving) update `STATUS.md`: what finished, what is running (with log paths and how to check), what failed, and the next three steps.
- Write small, tested pieces. Add a pytest for every non-trivial function (tiling, residual cue, gain computation, simulator, controller). The simulator test in PLAN.md Section 8.2 is mandatory and blocks all experiments.
- Before any full-size run, run the same script on a tiny subset (2 images, 20 iterations) to catch errors.
- Use mixed precision for training and inference. Choose batch sizes from the measured GPU memory; record them.
- Count GFLOPs with `fvcore` (or `thop`) at exact input sizes; count the residual-cue operations analytically. Store cost numbers with each result.
- Commit after each working step with a clear message. Do not commit data, checkpoints, gain tables or credentials. Push to the GitHub remote when the human has set it up.
- When a Gate (0, 1, 2) is reached, compute its numbers, write them to `docs/gates.md`, state the decision the pre-registered rule gives, and wait for the human to confirm before moving on.

## Output contract

Results must follow PLAN.md Section 18 exactly (`results/main_results.csv` columns, `bootstrap.csv`, `costs.csv`, figures with their CSV data). These files are used later to write the paper, so column names and units must be consistent.
