# STATUS

## 2026-11-28, evening

### Final selector round (pre-registered; no further selector variants)

CV capture is on the fold-2 images, mean over 3 seeds; (i) and (ii) are means over S1-S5.

| variant | CV capture mean +/- sd | val capture | beats raw entropy by >= 0.02 |
|---|---|---|---|
| (i) model-agnostic, folds 1+2 | 0.748 +/- 0.001 | 0.810 | no |
| (ii) raw features, fold 2 only | 0.740 +/- 0.003 | 0.814 | no |
| R+ pairwise ranker with C1 inputs | 0.751 +/- 0.005 | 0.809 | no |
| R- pairwise ranker without C1 | 0.751 +/- 0.005 | 0.808 | no |
| reference: raw entropy | 0.753 | 0.807 | - |

- **GainNet in-image ranking is a negative result** (`docs/gates.md`). Ranking is frozen
  to entropy q90 (best simple signal at matched cost; the cost-free signals are nearly tied).
- C1: R+ against R- is 0.000 in CV and +0.001 on val.

### E6 on val (budget allocation)
- Controller (A3) minus fixed budget (A1), frozen signal: +0.70, +1.56, +1.81 building IoU
  points at 10 / 20 / 30 percent. **Not significant after Holm correction** (15 images).
- A2 (threshold) overshoots the budget; its higher IoU is not at matched budget.
- `results/tables/e6_inria_val*.csv`, `e6_a3_vs_a1_bootstrap_inria_val.csv`.

### E12 on val
`results/tables/e12_inria_val.csv`, `e12_boundary_regions_inria_val.csv`. Figure F9 not made.

### Cost
GFLOPs in `results/costs.csv`. **Wall-clock timing not measured**: needs an idle GPU.

### Running
DeepGlobe: coarse A, coarse B, refiner A, refiner B, then gain tables (started 18:23).
Expected to finish about 1 to 2 am on 2026-11-29.
- Check: `Get-Content C:\work\gainnet\results\logs\deepglobe.log -Tail 5`
- Resume after an interruption:
  `.venv\Scripts\python scripts\launch.py deepglobe scripts\run.py segmenters --config configs\pipeline_deepglobe.yaml`

### Needs the team
1. **Gate 2 as written does not apply**: it trains the selector on two cities, and ranking
   is now an untrained signal. Suggested: record C5 as not built and report per-city capture
   (in the E12 table) as a diagnostic. No decision has been recorded.
2. A person must inspect the overlays in `results/figures/data_check/`.
3. Back up `checkpoints/` (only copy). Remove `kaggle.json` and expire the token.
4. Literature check; backup destination; ask lab staff about `C:\hiberfil.sys` (102 GB).

### Not done
Wall-clock timing, figures, DeepGlobe selection experiments, E1-E5 and E9-E11 as written for
the frozen result, configuration freeze and test run.

## Earlier

- Gate 0 (2026-11-28): thumbnail long side 1024, confirmed.
- Gate 1 (2026-11-28): H(0.2) = 0.98, "Full plan, emphasis on C3, C4, E12 and transfer",
  confirmed.
- Inria: four segmenters and gain tables built; hashes in
  `results/tables/inria_segmenters.json`.
- DeepGlobe: downloaded, checked (803 masks decode), splits committed.
- `gain_tables/inria_weighted_maps` (superseded) was not deleted: free space stayed above 15 GB.
