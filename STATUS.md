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

### Gate 1 confirmed (2026-11-28)
- New gain bins and unweighted dense maps in place; gain tables rebuilt (only the two map
  arrays changed). Diagnostics are in `docs/gates.md`. See `docs/deviations.md`.
- Selector training and baselines are written (60 tests passing) and run on val.
- Option 1 applied (size terms / var(g)). Feature variants run: val and CV disagree, so
  **the team decides which design to keep.** Search not run. Selector training is
  unstable across seeds (see `docs/deviations.md`).
- DeepGlobe downloaded and unpacked (`data/deepglobe`, 803 pairs); `splits/deepglobe.json`
  committed. Mask check and training stages for it are not written. `kaggle.json` is still
  in Downloads: remove it when done.

### Final segmenters and Gate 1 (finished 2026-11-28 16:15)
- Four models and the val / fold1 / fold2 gain tables are built. Hashes in
  `results/tables/inria_segmenters.json`. Back up `checkpoints/`: no copy exists yet.
- H(0.2) = 0.98 IoU points: "Full plan, emphasis on C3, C4, E12 and transfer".
  Details in `docs/gates.md`. Nothing is running.

### Next
1. Team confirms Gate 0, then set `inria.thumbnail_long_side` in `configs/datasets.yaml`.
2. `scripts\launch.py stages2 scripts\run.py segmenters gate1`. Before this, check GPU
   memory for the cross-scale pass (twice the thumbnail size), which is untested above 1280.
3. Write selector training, experiments E1-E12, cost and timing, figures.

### Not done
- DeepGlobe (needs `kaggle.json`), literature check, backup destination.
- Open questions at the top of `docs/deviations.md` need a team decision.
- Lab staff: ask about `C:\hiberfil.sys` (102 GB) and the Windows Update cache (15 GB).
