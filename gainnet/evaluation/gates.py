"""Pre-registered Gate 0 and Gate 1 rules (PLAN.md Sections 7.2 and 9). Do not change."""
from datetime import datetime
from pathlib import Path

import numpy as np

from gainnet.evaluation.statistics import iou_metric
from gainnet.sim.simulator import mix, select_top_k


def gate0_decision(gaps: dict) -> dict:
    """gaps: {thumbnail size: G(s) in IoU points}."""
    qualifying = [s for s in sorted(gaps) if gaps[s] <= 20]
    chosen = qualifying[0] if qualifying else 1280
    return {"chosen": chosen, "report_to_team": gaps[1280] < 5}


def gate1_decision(headroom: float) -> str:
    if headroom >= 1.0:
        return "Full plan"
    if headroom >= 0.3:
        return "Full plan, emphasis on C3, C4, E12 and transfer"
    return "Re-frame as an analysis study; report to the team before continuing"


def headroom_table(scalars, arrays, budgets, draws: int, seed: int, class_index=1) -> list:
    """E0 rows: IoU points of each method at each budget, fixed per-image budget."""
    ids = scalars["image_id"].to_numpy()
    tiles = int(scalars.groupby("image_id").size().iloc[0])
    rng = np.random.default_rng(seed)

    def metric(selected):
        return float(iou_metric(mix(arrays["confusion_coarse"], arrays["confusion_refined"],
                                    selected), class_index))

    gain = scalars["gain"].to_numpy()
    rows = []
    for rho in budgets:
        k = int(np.floor(rho * tiles + 0.5))
        top = lambda score, positive=False: metric(select_top_k(ids, score, k, positive))
        random = [top(rng.random(len(ids))) for _ in range(draws)]
        rows.append({
            "rho": rho,
            "coarse_only": metric(np.zeros(len(ids), bool)),
            "refine_all": metric(np.ones(len(ids), bool)),
            "random_mean": float(np.mean(random)), "random_sd": float(np.std(random)),
            "entropy_calibrated": top(scalars["entropy_mean_calibrated"].to_numpy()),
            "error_oracle": top(scalars["coarse_error"].to_numpy()),
            "gain_oracle": top(gain),
            "gain_oracle_positive_only": top(gain, True),
        })
    return rows


def append_gate(path, title: str, lines: list) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().isoformat(timespec="minutes")
    with open(path, "a", encoding="utf-8") as f:
        f.write(f"\n## {title} ({stamp})\n\n" + "\n".join(lines) + "\n")
