"""How do the parts of the utility loss affect ranking? Val only; changes nothing.

    python scripts/diagnose_loss.py
Compares the plan's loss with a variant whose two Huber terms are divided by the
training variance of g_t, so the magnitude heads are not drowned by the two
cross-entropy terms. Also scores the same models without the damage term (lambda = 0).
"""
from datetime import datetime

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from gainnet.selector.heads import utility
from gainnet.selector.train import Selector, SelectorData, load_splits, predict_heads, _batches
from gainnet.tables.gain import EPSILON
from gainnet.utils import ROOT, atomic_write, git_commit, load_config, log_run, set_seed

EPOCHS = [1, 5, 20, 60]


def loss_parts(out, gain, pos_weight, delta):
    helps, damages = gain > EPSILON, gain < -EPSILON
    parts = {"bce_help": F.binary_cross_entropy_with_logits(out["help_logit"], helps.float()),
             "bce_damage": F.binary_cross_entropy_with_logits(
                 out["damage_logit"], damages.float(), pos_weight=gain.new_tensor(pos_weight))}
    zero = out["mu_plus"].sum() * 0
    parts["huber_plus"] = (F.huber_loss(out["mu_plus"][helps], gain[helps], delta=delta)
                           if helps.any() else zero)
    parts["huber_minus"] = (F.huber_loss(out["mu_minus"][damages], -gain[damages], delta=delta)
                            if damages.any() else zero)
    return parts


def main():
    started, commit = datetime.now().isoformat(timespec="seconds"), git_commit()
    cfg = load_config(ROOT / "configs" / "selector.yaml")
    torch.backends.cudnn.deterministic = True
    device = "cuda" if torch.cuda.is_available() else "cpu"
    directory = ROOT / cfg["table_dir"]
    data = SelectorData(load_splits(directory, cfg["dataset"], cfg["train_splits"]),
                        load_splits(directory, cfg["dataset"], ["val"]), device)
    delta = cfg["training"]["huber_delta"]
    scale = 1.0 / float(data.gain.var())
    rows, sizes = [], {}
    for kind in ("scalar", "semantic"):
        for variant in ("plan", "scaled magnitude loss"):
            for seed in cfg["seeds"]:
                set_seed(seed)
                model = Selector(kind, data.n_classes).to(device)
                optimiser = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
                steps, sampler = _batches(data, cfg["training"]["batch_size"], seed)
                for epoch in range(1, max(EPOCHS) + 1):
                    model.train()
                    for _ in range(steps):
                        index = torch.from_numpy(next(sampler)).to(device)
                        out = model({k: v[index] for k, v in data.train.items()})["heads"]
                        parts = loss_parts(out, data.gain[index], data.pos_weight, delta)
                        weight = 1.0 if variant == "plan" else scale
                        loss = (parts["bce_help"] + parts["bce_damage"]
                                + weight * (parts["huber_plus"] + parts["huber_minus"]))
                        optimiser.zero_grad(set_to_none=True)
                        loss.backward()
                        optimiser.step()
                        if epoch == 1:
                            sizes = {k: float(v) for k, v in parts.items()}
                    if epoch in EPOCHS:
                        heads = predict_heads(model, data.val)
                        for risk in (0.0, 1.0):
                            scores = utility(heads, risk).cpu().numpy().astype(float)
                            rows.append({
                                "kind": kind, "loss": variant, "seed": seed, "epoch": epoch,
                                "lambda": risk, "val_capture": data.evaluator.capture(
                                    scores, cfg["selection_budgets"], True)})
                if seed == 0 and variant == "plan":
                    print(kind, "loss terms after one epoch:",
                          {k: round(v, 5) for k, v in sizes.items()})
    frame = pd.DataFrame(rows)
    path = ROOT / "results" / "selector" / "diagnose_loss_by_seed.csv"
    with atomic_write(path) as tmp:
        frame.to_csv(tmp, index=False)
    print(frame.groupby(["kind", "loss", "lambda", "epoch"], sort=False)["val_capture"]
          .mean().unstack("epoch").round(3).to_string())
    entropy = data.val_table[0]["entropy_mean_calibrated"].to_numpy(float)
    print("calibrated entropy capture:",
          round(data.evaluator.capture(entropy, cfg["selection_budgets"], False), 3))
    log_run(run_id="inria_diagnose_loss", phase="diagnostic", dataset=cfg["dataset"],
            git_commit=commit, config_path="scripts/diagnose_loss.py", seed="0,1,2",
            start_time=started, end_time=datetime.now().isoformat(timespec="seconds"),
            status="complete", notes="val only; lambda 0 is outside the plan's set")
    assert np.isfinite(frame["val_capture"]).all()


if __name__ == "__main__":
    main()
