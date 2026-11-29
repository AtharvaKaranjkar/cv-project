"""Write results/final_configs/<dataset>.yaml from the val / CV decisions.

    python scripts/make_final_configs.py
The test run reads these files and checks every checkpoint hash against them.
"""
import json

import yaml

from gainnet.tables.builder import file_hash
from gainnet.utils import ROOT, atomic_write, load_config

SELECTOR = ROOT / "checkpoints" / "selector"
ALLOCATION = {
    "A1 fixed": "k = round(rho x tiles) per image",
    "A2 threshold": "one threshold on the chosen signal, set on val (baseline)",
    "A2 threshold on raw entropy": "one threshold on mean entropy, set on val (baseline)",
    "A3 controller": "streaming, G_hat from the isotonic estimate; running mean starts at val",
    "A4 controller, image head": "streaming, G_hat from a ridge head fitted on fold-2",
    "A5 global top-K": "offline reference",
    "A6 oracle allocation": "true gains (upper bound)",
    "A7 self-adjusting threshold": "tau = tau0 + K x e; tau0 = A2 threshold on val",
}


def read(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def checkpoint(path):
    return {"path": path, "sha256": file_hash(ROOT / path)}


def mlp(dataset, target, seed, learning_rates):
    if dataset == "deepglobe":
        return checkpoint(f"checkpoints/selector/deepglobe_mlp_{target}_s{seed}.pt")
    # Inria kept one model per learning rate; the better val capture is used
    best = max(learning_rates, key=lambda lr: read(
        f"results/selector/runs/mlp_{target}_lr{lr}_s{seed}.json")["capture"])
    return checkpoint(f"checkpoints/selector/mlp_{target}_lr{best}_s{seed}.pt")


def main():
    cfg = load_config(ROOT / "configs" / "selector.yaml")
    budget = load_config(ROOT / "configs" / "budget.yaml")
    proposed = read("results/chosen_signal/proposed.json")["method"]
    for dataset in ("inria", "deepglobe"):
        chosen = read(f"results/chosen_signal/{dataset}.json")
        a7 = read(f"results/chosen_signal/{dataset}_a7.json")
        segmenters = read(f"results/tables/{dataset}_segmenters.json")
        models = {f"predicted {name} MLP": {
            seed: mlp(dataset, target, seed, cfg["search"]["learning_rate"])
            for seed in cfg["seeds"]}
            for target, name in (("coarse_error", "error"), ("gain", "gain"))}
        out = {
            "dataset": dataset,
            "test_splits": ["test-unseen", "test-seen"] if dataset == "inria" else ["test"],
            "metric": "building_iou" if dataset == "inria" else "miou",
            "segmenters": segmenters,
            "test_tables": "pair A (coarse A, refiner A, temperature A)",
            "proposed_method": {"allocation": proposed, "ranking_signal": chosen["signal"],
                                "column": chosen["column"]},
            "ranking_budgets": cfg["budgets"],
            "matched_cost_budgets": cfg["selection_budgets"],
            "allocation_targets": budget["targets"],
            "controller": budget["controller"],
            "image_orders": 5,
            "a7": {"multiplier": a7["multiplier"], "signal_sd": a7["signal_sd"], "K": a7["K"]},
            "allocation_methods": ALLOCATION,
            "fitted_on": "fold-2 pair A tables (isotonic estimate, A4 image head)",
            "calibrated_on": "val (thresholds, tau0, running-mean start)",
            "signals": ["entropy (raw)", "entropy (calibrated)", "entropy q90", "margin",
                        "cross-scale", "RUE-style", "residual energy"],
            "references": ["random (mean of 100)", "error oracle", "gain oracle",
                           "coarse only", "refine all"],
            "mlp_statistics": "detail statistics of the fold1 + fold2 tables",
            "learned_models": models,
            "seeds": cfg["seeds"],
        }
        if dataset == "inria":
            out["learned_models"]["best learned: (i) S1"] = {
                seed: checkpoint(f"checkpoints/selector/final_S1_s{seed}.pt")
                for seed in cfg["seeds"]}
            out["dense_full_resolution"] = {
                "run_id": "inria_gate0_refiner_nocontext",
                **checkpoint("checkpoints/inria_gate0_refiner_nocontext/best.pt")}
            dense = ROOT / "checkpoints" / "inria_dense2x_coarse"
            if (dense / "DONE").exists():
                out["dense_baseline_2x"] = {"run_id": "inria_dense2x_coarse",
                                            "thumbnail_long_side": 2048,
                                            **checkpoint("checkpoints/inria_dense2x_coarse/best.pt")}
        path = ROOT / "results" / "final_configs" / f"{dataset}.yaml"
        with atomic_write(path) as tmp:
            tmp.write_text(yaml.safe_dump(out, sort_keys=False), encoding="utf-8")
        print("wrote", path.relative_to(ROOT).as_posix(),
              "(with dense baseline)" if "dense_baseline_2x" in out else "")


if __name__ == "__main__":
    main()
