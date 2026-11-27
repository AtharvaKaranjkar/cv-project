"""Baseline selection signals and tile scalar statistics (PLAN.md Sections 3.7, 10).

Probabilities are (C, H, W) for one tile core. Entropy is divided by log C, so it
lies in [0, 1].
"""
import math

import torch
import torch.nn.functional as F
from torch import nn


def entropy_map(probs):
    return -(probs * probs.clamp(min=1e-12).log()).sum(0) / math.log(probs.shape[0])


def margin_map(probs):
    top = probs.topk(2, dim=0).values
    return 1 - (top[0] - top[1])


def edge_density(prediction):
    """Fraction of pixels with a 4-neighbour of a different predicted class."""
    edge = torch.zeros_like(prediction, dtype=torch.bool)
    down = prediction[1:] != prediction[:-1]
    right = prediction[:, 1:] != prediction[:, :-1]
    edge[1:] |= down
    edge[:-1] |= down
    edge[:, 1:] |= right
    edge[:, :-1] |= right
    return edge.float().mean()


def tile_statistics(probs) -> dict:
    h = entropy_map(probs)
    prediction = probs.argmax(0)
    histogram = torch.bincount(prediction.flatten(), minlength=probs.shape[0]).float()
    return {"entropy_mean": h.mean(), "entropy_max": h.max(),
            "entropy_q90": torch.quantile(h.flatten().float(), 0.9),
            "margin_mean": margin_map(probs).mean(),
            "class_histogram": histogram / histogram.sum(),
            "edge_density": edge_density(prediction)}


def cross_scale_disagreement(prediction, prediction_2x):
    """Fraction of pixels whose class differs; both already on the same grid."""
    return (prediction != prediction_2x).float().mean()


def high_frequency_energy(luminance):
    """Mean squared Laplacian response of a tile (H, W)."""
    kernel = luminance.new_tensor([[0, 1, 0], [1, -4, 1], [0, 1, 0]]) / 4
    x = F.pad(luminance[None, None], (1, 1, 1, 1), mode="replicate")
    return F.conv2d(x, kernel[None, None]).square().mean()


def rue_style(probs, luminance):
    """Entropy weighted by high-frequency energy: an adaptation, not a reproduction of RUE."""
    return entropy_map(probs).mean() * high_frequency_energy(luminance)


def fit_temperature(logits, labels, ignore_index: int = 255) -> float:
    """Temperature minimising NLL on validation. logits (N, C), labels (N,)."""
    keep = labels != ignore_index
    logits, labels = logits[keep].detach(), labels[keep].long()
    log_t = torch.zeros(1, requires_grad=True, device=logits.device)
    optimiser = torch.optim.LBFGS([log_t], lr=0.5, max_iter=100, line_search_fn="strong_wolfe")

    def closure():
        optimiser.zero_grad()
        loss = F.cross_entropy(logits / log_t.exp(), labels)
        loss.backward()
        return loss

    optimiser.step(closure)
    return float(log_t.detach().exp())


class PredictorMLP(nn.Module):
    """Predicted-error / predicted-gain baseline: 2 layers, 128 wide, dropout 0.1."""

    def __init__(self, n_inputs: int, hidden: int = 128, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_inputs, hidden), nn.ReLU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)
