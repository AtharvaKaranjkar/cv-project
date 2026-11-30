# STATUS

## 2026-11-30: second freeze finished

See `docs/STATUS.md` and the last section of `RESULTS_SUMMARY.md`. Nothing is running.

## 2026-11-29 morning (deadline for experiments 20:00)

- First freeze run once on test; results in `results/test/`, summary in `RESULTS_SUMMARY.md`.
- Strong-base rule not met: no second freeze (`docs/gates.md`).
- 3x dense, timing and E9 (context-free pipeline, post-test ablation) are done and in
  `RESULTS_SUMMARY.md`. Main finding: the context refiner is below the context-free one,
  by 9.4 points on unseen cities.
- DeepGlobe 2x dense done (test mIoU 71.53; the pipeline at equal cost is not
  distinguishable from it). **All jobs for 2026-11-29 are finished; nothing is running.**
  Unfinished items are listed in `RESULTS_SUMMARY.md` section 13.
- Needs the team: back up `checkpoints/`; delete `kaggle.json` and expire the token; sign
  this PC out of GitHub; literature check; inspect `results/figures/data_check/`.

## 2026-11-29, night: pre-freeze work

**Read `FREEZE_SUMMARY.md`.** The project stops at the configuration freeze. Test data has
not been used.

- Proposed method (pre-set rule): A4, controller with image head. It does not beat the A2
  threshold at matched budget; it holds the budget far better under city shift.
- DeepGlobe segmenters, gain tables and val / CV analysis done. Ranking signal: raw entropy.
- Test script rehearsed on val: `scripts/test_run.py`, settings in `results/final_configs/`.
- Inria 2x dense baseline done: val 68.52 at 376 GFLOPs, **above the pipeline at equal cost**
  (65.90). See `FREEZE_SUMMARY.md` section 5. Nothing is running.

### Needs the team
1. Confirm the freeze (`FREEZE_SUMMARY.md`, section 6) before the test run.
2. A person must inspect the overlays in `results/figures/data_check/`.
3. Back up `checkpoints/` (only copy). Remove `kaggle.json`, expire the token, and sign the
   shared PC out of GitHub (Windows Credential Manager).
4. Literature check; backup destination; ask lab staff about disk space.

### Not done
Wall-clock timing, figures, E8, E9, E11, B2 coarse model, test run.

## Earlier

- Gate 0 (2026-11-28): thumbnail long side 1024, confirmed.
- Gate 1 (2026-11-28): H(0.2) = 0.98, "Full plan, emphasis on C3, C4, E12 and transfer",
  confirmed.
- Inria: four segmenters and gain tables built; hashes in
  `results/tables/inria_segmenters.json`.
- DeepGlobe: downloaded, checked (803 masks decode), splits committed.
- `gain_tables/inria_weighted_maps` (superseded) was not deleted: free space stayed above 15 GB.
