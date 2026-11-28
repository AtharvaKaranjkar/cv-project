"""Training of GainNet selectors and learned baselines from gain tables.

Everything is chosen on the val table. No function here reads a test split.
"""
import copy

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from gainnet.evaluation.selection import Evaluator
from gainnet.selector.contrastive import (contrastive_loss, entropy_stratified_batches,
                                          gain_bin_edges, gain_bins)
from gainnet.selector.encoder import TileEncoder, map_loss, scalar_dim
from gainnet.selector.heads import UtilityHeads, damage_pos_weight, utility, utility_loss
from gainnet.selector.inputs import detail_statistics, prepare
from gainnet.signals.baselines import PredictorMLP
from gainnet.tables.schema import load_table
from gainnet.utils import set_seed

# stream used by each kind of selector
ENCODERS = ("scalar", "semantic", "full")


def load_splits(directory, dataset, splits):
    """Concatenate several gain tables (test splits are refused)."""
    import pandas as pd

    if any("test" in s for s in splits):
        raise PermissionError("test splits are only read by the final test run")
    parts = [load_table(directory, dataset, s) for s in splits]
    scalars = pd.concat([p[0] for p in parts], ignore_index=True)
    arrays = {k: np.concatenate([p[1][k] for p in parts]) for k in parts[0][1]}
    return scalars, arrays


def image_folds(scalars, k: int) -> np.ndarray:
    """Cross-validation fold of every tile: whole images, spread evenly over cities."""
    images = scalars[["image_id", "city"]].drop_duplicates()
    order = images.sort_values(["city", "image_id"], kind="stable")["image_id"].to_numpy()
    fold = {image_id: number % k for number, image_id in enumerate(order)}
    return scalars["image_id"].map(fold).to_numpy()


def subset(table, mask):
    scalars, arrays = table
    return (scalars[mask].reset_index(drop=True), {n: a[mask] for n, a in arrays.items()})


class SelectorData:
    """Training-pool and val tensors, normalised with training-pool statistics."""

    def __init__(self, train_table, val_table, device, building_class=1):
        (train_s, train_a), (val_s, val_a) = train_table, val_table
        self.device = device
        self.n_classes = train_a["class_histogram"].shape[1]
        self.stats = detail_statistics(train_a, train_s)
        self.train = self.tensors(train_s, train_a)
        self.val = self.tensors(val_s, val_a)
        self.val_table = val_table
        self.gain = torch.from_numpy(train_s["gain"].to_numpy(np.float32)).to(device)
        self.coarse_error = torch.from_numpy(
            train_s["coarse_error"].to_numpy(np.float32)).to(device)
        self.fix = torch.from_numpy(train_a["fix_map"].astype(np.float32)).to(device)
        self.broken = torch.from_numpy(train_a["break_map"].astype(np.float32)).to(device)
        self.entropy = train_s["entropy_mean"].to_numpy(np.float32).copy()
        self.bin_edges = gain_bin_edges(train_s["gain"])
        self.bins = torch.from_numpy(gain_bins(train_s["gain"], self.bin_edges)).to(device)
        self.pos_weight = damage_pos_weight(self.gain)
        self.magnitude_weight = 1.0 / float(self.gain.var())     # team decision 2026-11-28
        self.evaluator = Evaluator(val_s, val_a, building_class)

    def tensors(self, scalars, arrays):
        """Selector inputs of any table, normalised like the training pool."""
        return {k: v.to(self.device) for k, v in prepare(scalars, arrays, self.stats).items()}


class Selector(nn.Module):
    """Tile encoder plus the four utility heads.

    kind: "scalar" (statistics only), "semantic" (C2 without detail), "full" (with C1).
    """

    def __init__(self, kind: str, n_classes: int, use_features: bool = True):
        super().__init__()
        if kind not in ENCODERS:
            raise ValueError(f"unknown selector kind {kind!r}")
        self.kind = kind
        if kind == "scalar":
            self.encoder = nn.Sequential(nn.Linear(scalar_dim(n_classes), 128),
                                         nn.ReLU(inplace=True), nn.Linear(128, 128))
        else:
            self.encoder = TileEncoder(n_classes, use_detail=kind == "full",
                                       use_features=use_features)
        self.heads = UtilityHeads()

    def forward(self, inputs: dict):
        if self.kind == "scalar":
            out = {"embedding": self.encoder(inputs["scalars"])}
        else:
            names = ["features", "probs_entropy", "scalars"]
            if self.kind == "full":
                names += ["detail_maps", "histogram"]
            out = self.encoder(**{n: inputs[n] for n in names})
        out["heads"] = self.heads(out["embedding"])
        return out


def _batches(data, batch_size, seed):
    n = len(data.entropy)
    steps = int(np.ceil(n / batch_size))
    sampler = entropy_stratified_batches(data.entropy, batch_size, 10**9, seed)
    return steps, sampler


@torch.no_grad()
def predict_heads(model, inputs, batch: int = 2048) -> dict:
    model.eval()
    n = len(inputs["scalars"])
    parts = [model({k: v[i:i + batch] for k, v in inputs.items()})["heads"]
             for i in range(0, n, batch)]
    return {k: torch.cat([p[k] for p in parts]) for k in parts[0]}


def _fit(model, data, params, cfg, seed, step_loss, score_val):
    """Shared loop: AdamW, early stopping on mean val oracle-gain capture."""
    optimiser = torch.optim.AdamW(model.parameters(), lr=params["learning_rate"],
                                  weight_decay=cfg["weight_decay"])
    steps, sampler = _batches(data, cfg["batch_size"], seed)
    best = {"capture": -np.inf}
    for epoch in range(1, cfg["max_epochs"] + 1):
        model.train()
        for _ in range(steps):
            index = torch.from_numpy(next(sampler)).to(data.device)
            loss = step_loss(index)
            if not torch.isfinite(loss):
                raise FloatingPointError("selector loss is not finite")
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            optimiser.step()
        capture, extra = score_val()
        if capture > best["capture"]:
            best = {"capture": capture, "epoch": epoch, **extra,
                    "state": copy.deepcopy(model.state_dict())}
        elif epoch - best["epoch"] >= cfg["patience"]:
            break
    model.load_state_dict(best.pop("state"))
    best["epochs_run"] = epoch
    return best


def train_selector(data, kind: str, params: dict, cfg: dict, seed: int):
    """Returns (model, info, val utility scores). lambda is chosen on val each epoch."""
    set_seed(seed)
    model = Selector(kind, data.n_classes, params.get("use_features", True)).to(data.device)
    model.heads.start_sizes_at(float(data.gain.mean()))     # team decision 2026-11-28
    use_map = kind != "scalar" and params.get("alpha_map", 0) > 0
    use_contrast = kind != "scalar" and params.get("alpha_contrast", 0) > 0
    entropy = torch.from_numpy(data.entropy).to(data.device)
    training = cfg["training"]

    def step_loss(index):
        out = model({k: v[index] for k, v in data.train.items()})
        loss = utility_loss(out["heads"], data.gain[index], data.pos_weight,
                            training["huber_delta"], data.magnitude_weight)
        if use_map:
            loss = loss + params["alpha_map"] * map_loss(out["map_logits"], data.fix[index],
                                                         data.broken[index])
        if use_contrast:
            loss = loss + params["alpha_contrast"] * contrastive_loss(
                out["projection"], data.bins[index], entropy[index], params["temperature"],
                params["gamma"])
        return loss

    def score_val():
        heads = predict_heads(model, data.val)
        results = []
        for risk in cfg["risk_values"]:
            scores = utility(heads, risk).cpu().numpy().astype(float)
            results.append((data.evaluator.capture(scores, cfg["selection_budgets"], True),
                            -risk, risk))
        capture, _, risk = max(results)          # ties go to the smaller lambda
        return capture, {"risk": risk}

    info = _fit(model, data, params, training, seed, step_loss, score_val)
    heads = predict_heads(model, data.val)
    scores = utility(heads, info["risk"]).cpu().numpy().astype(float)
    # a run whose size outputs collapsed to zero refines (almost) nothing: record it
    info["mu_plus_mean"] = float(heads["mu_plus"].mean())
    info["share_positive"] = float((scores > 0).mean())
    return model, info, scores


def train_predictor(data, target: str, params: dict, cfg: dict, seed: int):
    """Predicted-error / predicted-gain baseline on the scalar statistics."""
    if target not in ("gain", "coarse_error"):
        raise ValueError("target must be gain or coarse_error")
    set_seed(seed)
    model = PredictorMLP(data.train["scalars"].shape[1]).to(data.device)
    values = data.gain if target == "gain" else data.coarse_error
    training = cfg["training"]
    is_utility = target == "gain"            # predicted gain <= 0 is never refined

    def step_loss(index):
        return F.huber_loss(model(data.train["scalars"][index]), values[index],
                            delta=training["huber_delta"])

    def predict():
        model.eval()
        with torch.no_grad():
            return model(data.val["scalars"]).cpu().numpy().astype(float)

    def score_val():
        return data.evaluator.capture(predict(), cfg["selection_budgets"], is_utility), {}

    info = _fit(model, data, params, training, seed, step_loss, score_val)
    return model, info, predict()
