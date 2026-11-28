"""E12 on val: where does refinement gain live, and what does each selector capture there?

    python scripts/run_e12.py
Capture in a group = sum of g over the selector's tiles in the group / the same sum for
the gain oracle, both at rho = 0.2 per image (A1). Distance to a class boundary is only
available as two regions (within 3 px or not), which is what the gain tables store.
Per-city rows are a diagnostic, not Gate 2. Test splits are never read.
"""
import json
from datetime import datetime

import numpy as np
import pandas as pd

from gainnet.evaluation.selection import Evaluator
from gainnet.selector.train import load_splits
from gainnet.utils import ROOT, atomic_write, git_commit, load_config, log_run

OUT = ROOT / "results" / "tables"
ROUND = ROOT / "results" / "selector" / "round2"
RHO = 0.2
AREAS = ["<100 px", "100-400 px", "400-1600 px", ">1600 px"]


def deciles(values) -> np.ndarray:
    """1..10 by rank, so every group has the same number of tiles."""
    rank = np.argsort(np.argsort(values, kind="stable"), kind="stable")
    return rank * 10 // len(values) + 1


def main():
    started, commit = datetime.now().isoformat(timespec="seconds"), git_commit()
    cfg = load_config(ROOT / "configs" / "selector.yaml")
    scalars, arrays = load_splits(ROOT / cfg["table_dir"], cfg["dataset"], ["val"])
    evaluator = Evaluator(scalars, arrays)
    gain = scalars["gain"].to_numpy()
    frozen = json.loads((ROUND / "frozen_signal.json").read_text(encoding="utf-8"))
    decision = json.loads((ROUND / "decision.json").read_text(encoding="utf-8"))
    variant, step = decision["best_design"]

    def pick(column, utility=False):
        return [evaluator.select(scalars[column].to_numpy(float), RHO, utility)]

    selectors = {"gain oracle": pick("gain", True), "raw entropy": pick("entropy_mean"),
                 f"frozen: {frozen['signal']}": pick(frozen["column"]),
                 "cross-scale (extra pass)": pick("cross_scale"),
                 "residual energy": pick("residual_energy_mean")}
    run_id = {"(i)": "r2_d0", "(ii)": "r2_d1", "R+ (with C1)": "r2_rank0",
              "R- (without C1)": "r2_rank1"}[variant] + ("" if step == "-" else f"_{step}")
    learned = []
    for seed in cfg["seeds"]:
        record = json.loads((ROUND / "runs" / f"{run_id}_s{seed}.json").read_text("utf-8"))
        with np.load(ROUND / "scores" / f"{run_id}_s{seed}.npz") as data:
            learned.append(evaluator.select(data["val"], RHO, record["is_utility"]))
    selectors[f"best learned: {variant} {step}"] = learned
    oracle = selectors["gain oracle"][0]

    energy = arrays["residual_energy"].reshape(len(gain), -1).mean(1)
    coherence = arrays["residual_coherence"].reshape(len(gain), -1).mean(1)
    boundary = arrays["confusion_coarse_boundary"].sum((1, 2)) / scalars["valid_pixels"].to_numpy()
    groups = []
    for factor, values in [("residual energy decile", energy), ("coherence decile", coherence),
                           ("boundary pixel share decile", boundary)]:
        d = deciles(values)
        groups += [(factor, k, d == k) for k in range(1, 11)]
    groups += [("has a building of size", name, arrays["buildings_total"][:, k] > 0)
               for k, name in enumerate(AREAS)]
    groups += [("city (diagnostic)", city, scalars["city"].to_numpy() == city)
               for city in sorted(scalars["city"].unique())]

    rows = []
    for factor, level, mask in groups:
        available = float(gain[oracle & mask].sum())
        for name, selections in selectors.items():
            captured = np.mean([gain[s & mask].sum() for s in selections])
            rows.append({"factor": factor, "level": level, "selector": name,
                         "tiles": int(mask.sum()), "mean_gain": float(gain[mask].mean()),
                         "capture": float(captured / available) if available > 0 else np.nan,
                         "share_selected": float(np.mean([s[mask].mean() for s in selections]))})
    frame = pd.DataFrame(rows)
    with atomic_write(OUT / "e12_inria_val.csv") as tmp:
        frame.to_csv(tmp, index=False)

    # error reduction near class boundaries and away from them, refining every tile
    rows = []
    near_c, near_r = (arrays[f"confusion_{k}_boundary"].sum(0) for k in ("coarse", "refined"))
    all_c, all_r = (arrays[f"confusion_{k}"].sum(0) for k in ("coarse", "refined"))
    for region, coarse, refined in [("within 3 px", near_c, near_r),
                                    ("farther", all_c - near_c, all_r - near_r)]:
        pixels = coarse.sum()
        wrong_c, wrong_r = pixels - np.trace(coarse), pixels - np.trace(refined)
        rows.append({"region": region, "pixels_pct": 100 * pixels / all_c.sum(),
                     "coarse_error_pct": 100 * wrong_c / pixels,
                     "refined_error_pct": 100 * wrong_r / pixels,
                     "share_of_all_fixed_errors_pct": 100 * (wrong_c - wrong_r)
                     / ((all_c.sum() - np.trace(all_c)) - (all_r.sum() - np.trace(all_r)))})
    distance = pd.DataFrame(rows)
    with atomic_write(OUT / "e12_boundary_regions_inria_val.csv") as tmp:
        distance.to_csv(tmp, index=False)

    show = frame[frame.selector == "gain oracle"]
    print(show[["factor", "level", "tiles", "mean_gain", "share_selected"]].round(4)
          .to_string(index=False))
    for factor in ["residual energy decile", "has a building of size", "city (diagnostic)"]:
        print(f"\ncapture by {factor}")
        print(frame[frame.factor == factor].pivot(index="selector", columns="level",
                                                  values="capture").round(2).to_string())
    print()
    print(distance.round(2).to_string(index=False))
    print("correlation of gain with residual energy, coherence, boundary share, entropy:",
          [round(float(pd.Series(v).corr(pd.Series(gain), method="spearman")), 3)
           for v in (energy, coherence, boundary, scalars["entropy_mean"].to_numpy())])
    log_run(run_id="inria_e12_val", phase="E12", dataset=cfg["dataset"], git_commit=commit,
            config_path="configs/selector.yaml", seed="0,1,2", start_time=started,
            end_time=datetime.now().isoformat(timespec="seconds"), status="complete",
            notes="val")


if __name__ == "__main__":
    main()
