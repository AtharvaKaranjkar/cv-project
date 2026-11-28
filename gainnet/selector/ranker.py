"""Low-capacity within-image ranker (final selector round, docs/deviations.md).

One hidden layer of 32 units on a few statistics per tile, trained with a pairwise
logistic loss over tiles of the same image, pairs weighted by their gain difference.
"""
import copy

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from gainnet.evaluation.selection import Evaluator
from gainnet.utils import set_seed


def rank_features(scalars, arrays, residual: bool) -> np.ndarray:
    """(tiles, columns). residual=False leaves out everything computed from C1."""
    columns = [scalars[c].to_numpy(float) for c in
               ("entropy_mean", "entropy_q90", "margin_mean", "edge_density")]
    if residual:
        energy = arrays["residual_energy"].reshape(len(scalars), -1).astype(float)
        columns += [np.log(energy.mean(1) + 1e-8), np.log(energy.max(1) + 1e-8),
                    arrays["residual_coherence"].reshape(len(scalars), -1).mean(1)]
    return np.column_stack(columns + [arrays["class_histogram"].astype(float)])


def pairwise_loss(scores: torch.Tensor, gain: torch.Tensor) -> torch.Tensor:
    """scores, gain: (images, tiles). Only tiles of the same image are compared."""
    better_by = (gain[:, :, None] - gain[:, None, :]).clamp(min=0)
    margin = scores[:, :, None] - scores[:, None, :]
    return (better_by * F.softplus(-margin)).sum() / better_by.sum().clamp(min=1e-12)


class Ranker:
    """Trained network plus the training-pool normalisation it needs."""

    def __init__(self, model, mean, std, residual, device):
        self.model, self.mean, self.std = model, mean, std
        self.residual, self.device = residual, device

    @torch.no_grad()
    def score(self, table) -> np.ndarray:
        x = (rank_features(*table, self.residual) - self.mean) / self.std
        self.model.eval()
        x = torch.from_numpy(x.astype(np.float32)).to(self.device)
        return self.model(x).squeeze(-1).cpu().numpy().astype(float)


def train_ranker(train_table, val_table, residual: bool, cfg: dict, seed: int, device,
                 learning_rate: float = 1e-3, weight_decay: float = 1e-4,
                 hidden: int = 32, images_per_batch: int = 8):
    """Returns (ranker, info, val scores). The epoch is chosen on val capture."""
    set_seed(seed)
    scalars = train_table[0]
    x = rank_features(*train_table, residual)
    mean, std = x.mean(0), x.std(0) + 1e-6
    rows = [np.flatnonzero(scalars["image_id"].to_numpy() == i)
            for i in dict.fromkeys(scalars["image_id"])]
    if len({len(r) for r in rows}) != 1:
        raise ValueError("every image needs the same number of tiles")
    x = torch.from_numpy(((x - mean) / std).astype(np.float32)).to(device)
    gain = torch.from_numpy(scalars["gain"].to_numpy(np.float32)).to(device)
    rows = torch.from_numpy(np.stack(rows)).to(device)
    model = nn.Sequential(nn.Linear(x.shape[1], hidden), nn.ReLU(), nn.Linear(hidden, 1)).to(device)
    optimiser = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    ranker = Ranker(model, mean, std, residual, device)
    evaluator = Evaluator(*val_table)
    rng = np.random.default_rng(seed)
    training = cfg["training"]
    best = {"capture": -np.inf}
    for epoch in range(1, training["max_epochs"] + 1):
        model.train()
        order = torch.from_numpy(rng.permutation(len(rows))).to(device)
        for start in range(0, len(rows), images_per_batch):
            index = rows[order[start:start + images_per_batch]]
            loss = pairwise_loss(model(x[index]).squeeze(-1), gain[index])
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            optimiser.step()
        capture = evaluator.capture(ranker.score(val_table), cfg["selection_budgets"], False)
        if capture > best["capture"]:
            best = {"capture": capture, "epoch": epoch,
                    "state": copy.deepcopy(model.state_dict())}
        elif epoch - best["epoch"] >= training["patience"]:
            break
    model.load_state_dict(best.pop("state"))
    return ranker, best, ranker.score(val_table)
