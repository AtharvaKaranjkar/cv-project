# STATUS

## 2026-11-27

### Finished
- Code: tiling, splits, C1, gain targets, simulator, C2, C3, C4, baseline signals,
  statistics, segmenters, resumable training, gain-table builder, stages up to Gate 1.
  52 tests passing.
- Inria downloaded, unpacked and checked (180 images and masks); archive parts deleted.
  `results/tables/dataset_stats.csv`, overlays in `results/figures/data_check/`
  (**a person still has to inspect the overlays**, Section 4.3).
- CUDA PyTorch 2.14.1; throughput in `results/env/throughput.csv`.
- Pilot passed on 2026-11-27 after fixing one bug (see `docs/deviations.md`).

### Running
- Gate 0 training, started 21:37: coarse at 640, 1024, 1280 (8,000 iterations each), then
  the context-free refiner (30,000). Estimated 6 to 7 hours.
  Check: `Get-Content C:\work\gainnet\results\logs\gate0.log -Tail 5`
  Resume after an interruption:
  `.venv\Scripts\python scripts\launch.py gate0 scripts\run.py gate0`
- Result goes to `docs/gates.md`.

### Next
1. Team confirms Gate 0, then set `inria.thumbnail_long_side` in `configs/datasets.yaml`.
2. `scripts\launch.py stages2 scripts\run.py segmenters gate1`. Before this, check GPU
   memory for the cross-scale pass (twice the thumbnail size), which is untested above 1280.
3. Write selector training, experiments E1-E12, cost and timing, figures.

### Not done
- DeepGlobe (needs `kaggle.json`), literature check, backup destination.
- Open questions at the top of `docs/deviations.md` need a team decision.
- Lab staff: ask about `C:\hiberfil.sys` (102 GB) and the Windows Update cache (15 GB).
