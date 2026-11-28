
## Gate 0 (2026-11-28T03:28)

Refine-all (context-free) building IoU on val: 74.05

| s | coarse IoU | G(s) |
|---|---|---|
| 640 | 48.66 | 25.39 |
| 1024 | 58.90 | 15.15 |
| 1280 | 62.39 | 11.65 |

Rule gives thumbnail long side **1024**.
Waiting for confirmation: set `inria.thumbnail_long_side` in `configs/datasets.yaml`.

Confirmed by the team on 2026-11-28: thumbnail long side 1024.

## Gate 1 (E0) (2026-11-28T16:15)

```
 rho  coarse_only  refine_all  random_mean  random_sd  entropy_calibrated  error_oracle  gain_oracle  gain_oracle_positive_only
0.05        59.44       72.71        60.05       0.06               60.57         60.83        61.13                      61.13
0.10        59.44       72.71        60.67       0.08               61.55         61.95        62.35                      62.35
0.20        59.44       72.71        61.92       0.10               63.43         63.89        64.41                      64.41
0.30        59.44       72.71        63.17       0.12               65.15         65.63        66.20                      66.20
0.50        59.44       72.71        65.82       0.14               68.09         68.53        69.10                      69.10
```
H(0.2) = 0.98 IoU points -> **Full plan, emphasis on C3, C4, E12 and transfer**
Gain oracle minus error oracle at 0.2: 0.53
(Gain oracle restricted to positive gains: 64.41)
Waiting for confirmation.

**Confirmed by the team on 2026-11-28, as written:** H(0.2) = 0.98, band 0.3 to 1.0,
"Full plan, with the paper's emphasis on C3 (damage), C4 (budget adherence), E12 and
transfer".

E0 settings, checked on 2026-11-28: the `entropy_calibrated` column is the mean
temperature-calibrated entropy (T = 1.597, pair A), and every row used a fixed per-image
budget of round(rho x 100) tiles. Rerunning the entropy, error-oracle and gain-oracle
columns through A1 gives identical values, so nothing was recomputed.
