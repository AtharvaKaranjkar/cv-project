"""Apply the stop rule of the final selector round: freeze in-image ranking to the best
simple signal at matched cost, and record the negative result in docs/gates.md.

    python scripts/freeze_signal.py
Matched cost (Eq. 4): budget = coarse + rho x tiles x refine; a signal with extra cost
refines floor((budget - coarse - signal) / refine) tiles per image.
"""
import json
import math
from datetime import datetime

import numpy as np
import pandas as pd

from gainnet.evaluation.gates import append_gate
from gainnet.evaluation.selection import Evaluator
from gainnet.selector.train import load_splits
from gainnet.sim.simulator import gain_capture, select_top_k
from gainnet.utils import ROOT, atomic_write, git_commit, load_config, log_run

# signal -> (table column, cost components in results/costs.csv)
SIGNALS = {
    "entropy (raw)": ("entropy_mean", []),
    "entropy (calibrated)": ("entropy_mean_calibrated", []),
    "entropy q90": ("entropy_q90", []),
    "margin": ("margin_mean", []),
    "cross-scale": ("cross_scale", ["second coarse pass at 2x (cross-scale)"]),
    "RUE-style": ("rue_style", ["RUE-style high-frequency term (analytic)"]),
    "residual energy": ("residual_energy_mean", ["residual cue (analytic)"]),
}


def main():
    started, commit = datetime.now().isoformat(timespec="seconds"), git_commit()
    cfg = load_config(ROOT / "configs" / "selector.yaml")
    round_dir = ROOT / "results" / "selector" / "round2"
    decision = json.loads((round_dir / "decision.json").read_text(encoding="utf-8"))
    if decision["passing"]:
        raise SystemExit("a variant passed: the stop rule does not apply")
    costs = pd.read_csv(ROOT / "results" / "costs.csv")
    costs = costs[costs.dataset == cfg["dataset"]].set_index("component")["gflops"]
    refine = costs["refiner, one tile"]

    rows = []
    for split in ("fold2", "val"):
        evaluator = Evaluator(*load_splits(ROOT / cfg["table_dir"], cfg["dataset"], [split]))
        for name, (column, parts) in SIGNALS.items():
            extra = float(sum(costs[p] for p in parts))
            for rho in cfg["selection_budgets"]:
                k = max(math.floor(rho * evaluator.tiles - extra / refine + 1e-9), 0)
                selected = select_top_k(evaluator.ids,
                                        evaluator.scalars[column].to_numpy(float), k)
                iou = evaluator.score(selected)["building_iou"]
                rows.append({"split": split, "signal": name, "rho": rho, "extra_gflops": extra,
                             "tiles_per_image": k, "building_iou": iou,
                             "gain_capture": gain_capture(iou, evaluator.coarse,
                                                          evaluator.oracle(rho))})
    frame = pd.DataFrame(rows)
    with atomic_write(ROOT / "results" / "tables" / "matched_cost_signals_inria.csv") as tmp:
        frame.to_csv(tmp, index=False)
    mean = frame.groupby(["signal", "split"], sort=False)["gain_capture"].mean().unstack()
    best = mean["fold2"].idxmax()
    with atomic_write(round_dir / "frozen_signal.json") as tmp:
        tmp.write_text(json.dumps({"signal": best, "column": SIGNALS[best][0]}), encoding="utf-8")

    variants = pd.read_csv(round_dir / "variants.csv")
    reference = decision["reference_raw_entropy"]
    lines = [
        "**Negative result: learned in-image ranking (GainNet C2 / C3 and the pairwise "
        "ranker) does not beat raw entropy.** Pre-set stop rule of the final selector round "
        "(docs/deviations.md). Training pool and val only; no test data.", "",
        f"Pass mark: CV capture on fold-2 images >= raw entropy "
        f"({reference['cv_capture_fold2']:.3f}) + {decision['margin']}.", "",
        "| variant | CV capture mean +/- sd | val capture | passes |", "|---|---|---|---|"]
    lines += [f"| {r.variant} | {r.cv_capture_fold2:.3f} +/- {r.cv_sd:.3f} | "
              f"{r.val_capture:.3f} | {'yes' if r.passes else 'no'} |"
              for r in variants.itertuples()]
    lines += ["", f"Raw entropy: CV images {reference['cv_capture_fold2']:.3f}, "
              f"val {reference['val_capture']:.3f}.", "",
              "No further selector variants are run. In-image ranking is frozen to the best "
              "simple signal at matched cost (capture, mean over rho 0.1, 0.2, 0.3):", "",
              "| signal | fold-2 images | val |", "|---|---|---|"]
    lines += [f"| {name} | {row.fold2:.3f} | {row.val:.3f} |" for name, row in mean.iterrows()]
    lines += ["", f"**Frozen ranking signal: {best}.** The differences among the cost-free "
              "signals are small; this is a choice for definiteness, not a shown advantage."]
    append_gate(ROOT / "docs" / "gates.md", "Selector ranking: final round", lines)
    print("\n".join(lines))
    log_run(run_id="inria_freeze_signal", phase="round2", dataset=cfg["dataset"],
            git_commit=commit, config_path="configs/selector.yaml", seed=0, start_time=started,
            end_time=datetime.now().isoformat(timespec="seconds"), status="complete")


if __name__ == "__main__":
    main()
