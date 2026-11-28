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

### Gate 0 (finished 2026-11-28 03:28, confirmed by the team)
- G(640) = 25.39, G(1024) = 15.15, G(1280) = 11.65 points; thumbnail long side **1024**.
- The 2048 cross-scale pass fits in GPU memory (3.2 GiB peak for one image's table).

### Running
- `segmenters` then `gate1`, started 2026-11-28 about 05:15. Stops at Gate 1.
  Check: `Get-Content C:\work\gainnet\results\logs\stages2.log -Tail 5`
  Resume after an interruption:
  `.venv\Scripts\python scripts\launch.py stages2 scripts\run.py segmenters gate1`

### Next
1. Team confirms Gate 0, then set `inria.thumbnail_long_side` in `configs/datasets.yaml`.
2. `scripts\launch.py stages2 scripts\run.py segmenters gate1`. Before this, check GPU
   memory for the cross-scale pass (twice the thumbnail size), which is untested above 1280.
3. Write selector training, experiments E1-E12, cost and timing, figures.

### Not done
- DeepGlobe (needs `kaggle.json`), literature check, backup destination.
- Open questions at the top of `docs/deviations.md` need a team decision.
- Lab staff: ask about `C:\hiberfil.sys` (102 GB) and the Windows Update cache (15 GB).
