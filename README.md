# GainNet

Gain-aware selective refinement for ultra-high-resolution remote sensing segmentation.
BITS F459 Computer Vision, Team 11. Specification: `PLAN.md`; working rules: `CLAUDE.md`.

## Setup (Windows, Python 3.11)

    py -3.11 -m venv .venv
    .venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
    .venv\Scripts\python -m pip install -e ".[test]"

On the GPU machine, install the CUDA build of PyTorch instead of the CPU one.
Add `.[train]` for the segmenter dependencies.

## Run

    .venv\Scripts\python -m pytest
    .venv\Scripts\python scripts\make_splits.py
    .venv\Scripts\python scripts\make_synthetic_table.py
    .venv\Scripts\python scripts\record_hardware.py

## Surviving a shutdown

- Training uses `gainnet.train.checkpoint.train_loop`: atomic checkpoints, the last
  two plus `best.pt` are kept, and rerunning the same command resumes.
- Long jobs: `.venv\Scripts\python scripts\launch.py <run_id> <script> [args]`
  opens a separate window and appends to `results\logs\<run_id>.log`.
- Gain tables: write through `gainnet.tables.shards.ShardWriter`.
- Off-PC copy: `.venv\Scripts\python scripts\backup.py <folder on USB or cloud>`.
- Commit and push code after each working step. Lock the screen; do not log out.
