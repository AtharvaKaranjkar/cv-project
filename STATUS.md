# STATUS

## 2026-11-27

### Finished (code only; no datasets, no training, no results)
- Repository layout, configs, `.venv` (Python 3.11.9, CPU PyTorch), 22 tests passing.
- Tiling, thumbnails, split rules, mask decoding, C1 residual cue.
- Gain targets, simulator (tested on random predictions), gain-table schema, synthetic table.
- C3 utility heads and losses; C4 controller and allocation A1-A6.
- `splits/inria.json`; hardware and packages in `results/env/`.

### Running
- Nothing.

### Not done
- No commits: git name and email are not set. No remote.
- CUDA PyTorch and training dependencies (`.[train]`); throughput test.
- Inria and DeepGlobe downloads; 7-Zip; DeepGlobe split file; data checks.
- Segmenters, training loop, gain-table builder, C2 encoder, baselines, cost and timing,
  statistics, figures, literature check.
- The simulator test must also pass on real predictions before any experiment.

### Next three steps
1. Set git identity for this repository, commit, add the remote and push.
2. Download and unpack Inria (needs approval and 7-Zip), before the CUDA environment.
3. Install CUDA PyTorch and run the throughput test, then the pilot.
