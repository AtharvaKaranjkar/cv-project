"""E6 on val: budget allocation A1, A2, A3, A5, A6 with raw entropy, the best learned
score and the frozen ranking signal, five random image orders. A4 is left out (docs/deviations.md).

    python scripts/run_e6.py
The running mean and the A2 threshold start from fold-2 tiles, never from val.
"""
import json
from datetime import datetime

import numpy as np
import pandas as pd

from gainnet.budget import controller as c4
from gainnet.budget.signals import ScoreAdapter, image_estimates
from gainnet.evaluation.statistics import holm, paired_bootstrap
from gainnet.sim.simulator import simulate
from gainnet.selector.train import load_splits
from gainnet.utils import ROOT, atomic_write, git_commit, load_config, log_run

OUT = ROOT / "results" / "tables"
ROUND = ROOT / "results" / "selector" / "round2"
ORDERS = 5


def reorder(ids, order_seed):
    """Tile indices with the images in a random order (tiles stay together)."""
    images = list(dict.fromkeys(ids.tolist()))
    np.random.default_rng(order_seed).shuffle(images)
    return np.concatenate([np.flatnonzero(ids == i) for i in images])


def allocate(val, init, scores_val, scores_init, is_utility, rho, budget_cfg):
    """{method: [selections]}; only A3 depends on the image order."""
    ids, gain = val["image_id"].to_numpy(), val["gain"].to_numpy()
    init_ids = init["image_id"].to_numpy()
    adapter = ScoreAdapter(scores_init, init["gain"].to_numpy(), is_utility)
    key, estimate = adapter(scores_val)
    init_key, init_estimate = adapter(scores_init)
    estimates = image_estimates(ids, estimate)
    start = float(np.mean(list(image_estimates(init_ids, init_estimate).values())))
    out = {"A1 fixed": [c4.fixed(ids, key, rho)],
           "A2 threshold": [c4.threshold(key, c4.threshold_from_validation(init_key, rho))],
           "A3 controller": [],
           "A5 global top-K": [c4.global_top_k(key, rho)],
           "A6 oracle allocation": [c4.oracle_allocation(ids, key, gain, rho)]}
    for order_seed in range(ORDERS):
        order = reorder(ids, order_seed)
        controller = c4.BudgetController(rho, start, budget_cfg["controller"]["eta"],
                                         budget_cfg["controller"]["k_max_fraction"])
        chosen = c4.stream(ids[order], key[order], controller, estimates)
        selected = np.zeros(len(ids), dtype=bool)
        selected[order] = chosen
        out["A3 controller"].append(selected)
    return out


def per_image(val, arrays, selected):
    """(images, C, C) confusion matrices of one selection."""
    ids = val["image_id"].to_numpy()
    mixed = np.where(selected[:, None, None], arrays["confusion_refined"],
                     arrays["confusion_coarse"])
    return np.stack([mixed[ids == i].sum(0) for i in dict.fromkeys(ids.tolist())])


def controller_vs_fixed(val, arrays, init, signals, budget_cfg):
    """Paired bootstrap over images of A3 (first order, first seed) minus A1."""
    rows = []
    for name, seeds in signals.items():
        for rho in budget_cfg["targets"]:
            chosen = allocate(val, init, *seeds[0], rho, budget_cfg)
            result = paired_bootstrap(per_image(val, arrays, chosen["A3 controller"][0]),
                                      per_image(val, arrays, chosen["A1 fixed"][0]), 1)
            rows.append({"signal": name, "rho": rho, **result})
    frame = pd.DataFrame(rows)
    frame["p_holm"] = holm(frame["p_value"])
    return frame


def main():
    started, commit = datetime.now().isoformat(timespec="seconds"), git_commit()
    cfg = load_config(ROOT / "configs" / "selector.yaml")
    budget_cfg = load_config(ROOT / "configs" / "budget.yaml")
    directory = ROOT / cfg["table_dir"]
    val_s, val_a = load_splits(directory, cfg["dataset"], ["val"])
    init_s, _ = load_splits(directory, cfg["dataset"], ["fold2"])
    decision = json.loads((ROUND / "decision.json").read_text(encoding="utf-8"))
    variant, step = decision["best_design"]
    designs = {"(i)": "r2_d0", "(ii)": "r2_d1", "R+ (with C1)": "r2_rank0",
               "R- (without C1)": "r2_rank1"}
    run_id = designs[variant] + ("" if step == "-" else f"_{step}")
    learned_name = f"best learned: {variant} {step}".strip(" -")

    signals = {"raw entropy": [(val_s["entropy_mean"].to_numpy(float),
                                init_s["entropy_mean"].to_numpy(float), False)],
               learned_name: []}
    for seed in cfg["seeds"]:
        record = json.loads((ROUND / "runs" / f"{run_id}_s{seed}.json").read_text("utf-8"))
        with np.load(ROUND / "scores" / f"{run_id}_s{seed}.npz") as data:
            signals[learned_name].append((data["val"], data["fold2"], record["is_utility"]))

    frozen_path = ROUND / "frozen_signal.json"
    if frozen_path.exists():
        frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
        if frozen["column"] != "entropy_mean":
            signals[f"frozen: {frozen['signal']}"] = [
                (val_s[frozen["column"]].to_numpy(float),
                 init_s[frozen["column"]].to_numpy(float), False)]

    rows = []
    for name, seeds in signals.items():
        for rho in budget_cfg["targets"]:
            for seed, (scores_val, scores_init, is_utility) in enumerate(seeds):
                selections = allocate(val_s, init_s, scores_val, scores_init, is_utility, rho,
                                      budget_cfg)
                for method, chosen in selections.items():
                    for order, selected in enumerate(chosen):
                        out = simulate(val_s, val_a, selected, building_class=1)
                        rows.append({
                            "signal": name, "rho": rho, "method": method, "seed": seed,
                            "order": order, "building_iou": 100 * out["building_iou"],
                            "rho_realised": out["rho_realised"],
                            "abs_budget_error": abs(out["rho_realised"] - rho),
                            "p95_tiles": out["tiles_per_image_p95"],
                            "damage_rate": out["damage_rate"]})
    frame = pd.DataFrame(rows)
    with atomic_write(OUT / "e6_inria_val_runs.csv") as tmp:
        frame.to_csv(tmp, index=False)
    table = frame.groupby(["signal", "rho", "method"], sort=False)[
        ["building_iou", "rho_realised", "abs_budget_error", "p95_tiles", "damage_rate"]].mean()
    with atomic_write(OUT / "e6_inria_val.csv") as tmp:
        table.reset_index().to_csv(tmp, index=False)
    print(table.round(3).to_string())
    bootstrap = controller_vs_fixed(val_s, val_a, init_s, signals, budget_cfg)
    with atomic_write(OUT / "e6_a3_vs_a1_bootstrap_inria_val.csv") as tmp:
        bootstrap.to_csv(tmp, index=False)
    print("\nA3 minus A1, building IoU points, bootstrap over 15 val images")
    print(bootstrap.round(4).to_string(index=False))
    log_run(run_id="inria_e6_val", phase="E6", dataset=cfg["dataset"], git_commit=commit,
            config_path="configs/budget.yaml", seed="0,1,2", start_time=started,
            end_time=datetime.now().isoformat(timespec="seconds"), status="complete",
            notes="val; controller started from fold 2")


if __name__ == "__main__":
    main()
