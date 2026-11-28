# STATUS

## 2026-11-29, night: pre-freeze work

**Read `FREEZE_SUMMARY.md`.** The project stops at the configuration freeze. Test data has
not been used.

- Proposed method (pre-set rule): A4, controller with image head. It does not beat the A2
  threshold at matched budget; it holds the budget far better under city shift.
- DeepGlobe segmenters, gain tables and val / CV analysis done. Ranking signal: raw entropy.
- Test script rehearsed on val: `scripts/test_run.py`, settings in `results/final_configs/`.
- Running: Inria 2x dense baseline (`results/logs/dense2x.log`), val only. Resume with
  `.venv\Scripts\python scripts\launch.py dense2x scripts\queue_dense_2x.py`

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
