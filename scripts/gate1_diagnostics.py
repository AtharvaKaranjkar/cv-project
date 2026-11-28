"""Extra val-only diagnostics requested at Gate 1. They do not change the Gate 1 decision.

    python scripts/gate1_diagnostics.py
"""
from datetime import datetime

import pandas as pd

from gainnet.budget.controller import fixed, global_top_k, oracle_allocation
from gainnet.evaluation.gates import append_gate
from gainnet.evaluation.oracles import iou_greedy
from gainnet.sim.simulator import simulate
from gainnet.tables.gain import EPSILON
from gainnet.tables.schema import load_table
from gainnet.utils import ROOT, atomic_write, git_commit, log_run

BUDGETS = [0.1, 0.2, 0.5]


def main():
    started, commit = datetime.now().isoformat(timespec="seconds"), git_commit()
    tables = {split: load_table(ROOT / "gain_tables" / "inria", "inria", split)
              for split in ("fold1", "fold2", "val")}
    scalars, arrays = tables["val"]
    ids = scalars["image_id"].to_numpy()
    gain = scalars["gain"].to_numpy()
    entropy = scalars["entropy_mean_calibrated"].to_numpy()
    coarse, refined = arrays["confusion_coarse"], arrays["confusion_refined"]

    rows = []

    def add(rho, method, selected):
        out = simulate(scalars, arrays, selected, building_class=1)
        rows.append({"rho": rho, "method": method, "building_iou": 100 * out["building_iou"],
                     "rho_realised": out["rho_realised"]})

    for rho in BUDGETS:
        add(rho, "gain oracle, A1 per image", fixed(ids, gain, rho))
        add(rho, "IoU-greedy oracle, per image",
            iou_greedy(ids, coarse, refined, rho, per_image=True))
        add(rho, "IoU-greedy oracle, global",
            iou_greedy(ids, coarse, refined, rho, per_image=False))
        add(rho, "entropy, A1 per image", fixed(ids, entropy, rho))
        add(rho, "entropy, A5 global top-K", global_top_k(entropy, rho))
        add(rho, "entropy, A6 oracle allocation", oracle_allocation(ids, entropy, gain, rho))
        add(rho, "gain oracle, A5 global top-K", global_top_k(gain, rho))
        add(rho, "gain oracle, A6 oracle allocation", oracle_allocation(ids, gain, gain, rho))
    frame = pd.DataFrame(rows)
    path = ROOT / "results" / "tables" / "gate1_diagnostics_inria_val.csv"
    with atomic_write(path) as tmp:
        frame.to_csv(tmp, index=False)

    methods = list(frame["method"].unique())
    table = frame.pivot(index="method", columns="rho", values="building_iou").loc[methods]
    lines = ["**Diagnostics only. They do not change Gate 1.** Val split, building IoU.", "",
             "| selection | " + " | ".join(f"{int(100 * r)}%" for r in table.columns) + " |",
             "|---|" + "---|" * len(table.columns)]
    lines += [f"| {m} | " + " | ".join(f"{v:.2f}" for v in table.loc[m]) + " |"
              for m in methods]
    short = frame[frame["rho_realised"] < frame["rho"] - 1e-9]
    lines += ["", "Selections that used less than the budget: " + (
        "; ".join(f"{r.method} at {int(100 * r.rho)}% used {100 * r.rho_realised:.1f}%"
                  for r in short.itertuples()) or "none") + ".",
        "A1, A5 and A6 skip utilities <= 0. A6 maximises the sum of g_t, not IoU.",
        "The IoU-greedy oracle is a greedy search, not a proven optimum.",
        "", "### Finding: refinement rarely damages a tile", "",
        f"Damage is g < -{EPSILON} (the plan's threshold). The last column counts any g < 0.",
        "", "| split | tiles | damage | neutral | help | any g < 0 |", "|---|---|---|---|---|---|"]
    pool = pd.concat([tables["fold1"][0], tables["fold2"][0]])["gain"].to_numpy()
    for name, g in [("val", gain), ("fold1", tables["fold1"][0]["gain"].to_numpy()),
                    ("fold2", tables["fold2"][0]["gain"].to_numpy()), ("training pool", pool)]:
        damaged = g < -EPSILON
        lines.append(f"| {name} | {len(g)} | {100 * damaged.mean():.2f}% ({damaged.sum()}) | "
                     f"{100 * (abs(g) <= EPSILON).mean():.2f}% | "
                     f"{100 * (g > EPSILON).mean():.2f}% | {100 * (g < 0).mean():.2f}% |")
    append_gate(ROOT / "docs" / "gates.md", "Gate 1 diagnostics", lines)
    print("\n".join(lines))
    log_run(run_id="inria_gate1_diagnostics", phase="gate1", dataset="inria", git_commit=commit,
            config_path="scripts/gate1_diagnostics.py", seed=0, start_time=started,
            end_time=datetime.now().isoformat(timespec="seconds"), status="complete",
            notes="val only; diagnostics, no effect on Gate 1")


if __name__ == "__main__":
    main()
