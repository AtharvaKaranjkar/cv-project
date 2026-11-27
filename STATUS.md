# STATUS

## 2026-11-27

### Finished (code only; no datasets, no training, no results)
- Repository layout, configs, `.venv` (Python 3.11.9, CPU PyTorch), 30 tests passing.
- Tiling, thumbnails, split rules, mask decoding, C1 residual cue.
- Gain targets, simulator (tested on random predictions), gain-table schema, synthetic table.
- C3 utility heads and losses; C4 controller and allocation A1-A6.
- Shutdown safeguards: atomic checkpoints with resume, resumable gain-table shards,
  separate-window launcher, backup script.
- C2 encoder, map and contrastive losses, stratified sampler; baseline signals;
  paired bootstrap and Holm (44 tests passing).
- `scripts/extract_inria.py` unpacks training files without storing the inner zip
  (tested on small synthetic zips only, not on the real archive).
- Freed temp files, pip cache and Recycle Bin: about 42 GB free.
- `splits/inria.json`; hardware and packages in `results/env/`.
- Committed and pushed to `origin` (private repository `cv-project`).

### Added after the download started
- Segmenter models, training, gain-table builder, pilot, Gate 0, Gate 1 and throughput
  stages (`scripts/run.py`). 51 tests pass on CPU with tiny made-up data; nothing has
  run on the GPU or on real images.
- After extraction: install CUDA PyTorch, then
  `scripts\launch.py stages1 scripts\run.py throughput pilot gate0`.
- Still to write: selector training and experiments E1-E12, cost and timing, figures,
  DeepGlobe.

### Running
- Inria download then extraction, started 20:07, separate window.
  Log: `results/logs/inria_download.log`. Check:
  `Get-Content C:\work\gainnet\results\logs\inria_download.log -Tail 5`
  Restart after any interruption (it resumes):
  `.venv\Scripts\python scripts\launch.py inria_download scripts\download_inria.py --sevenzip C:\work\tools\7zip\extra\x64\7za.exe`
- Portable 7-Zip 26.06 is in `C:\work\tools\7zip`.
- When the log reports 180 images and 180 masks: ask before deleting
  `data/inria_archive`, then install CUDA PyTorch.

### Not done
- Backup destination for checkpoints and gain tables not chosen.
- Not checked: whether a launched job survives closing the Claude Code session.
- CUDA PyTorch and training dependencies (`.[train]`); throughput test.
- Inria and DeepGlobe downloads; 7-Zip; DeepGlobe split file; data checks.
- Segmenters and their training code, gain-table builder, selector training script, cost
  and timing, figures, literature check.
- Open questions at the top of `docs/deviations.md` need a team decision.
- Lab staff: ask about `C:\hiberfil.sys` (102 GB) and the Windows Update cache (15 GB).
- The simulator test must also pass on real predictions before any experiment.
- Team to confirm the choices listed in `docs/deviations.md`.

### Next three steps
1. Download Inria and unpack with `scripts/extract_inria.py` (needs approval and a
   portable 7-Zip), before the CUDA environment.
2. Install CUDA PyTorch and run the throughput test.
3. Write the segmenter training code on `train_loop`, then run the pilot.
