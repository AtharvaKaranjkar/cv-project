"""C3: risk-aware utility heads and losses (PLAN.md Section 3.8)."""
import math

import torch
import torch.nn.functional as F
from torch import nn

from gainnet.tables.gain import EPSILON


class UtilityHeads(nn.Module):
    """Four heads on the tile embedding e_t."""

    def __init__(self, embedding_dim: int = 128):
        super().__init__()
        self.p_help = nn.Linear(embedding_dim, 1)
        self.mu_plus = nn.Linear(embedding_dim, 1)
        self.p_damage = nn.Linear(embedding_dim, 1)
        self.mu_minus = nn.Linear(embedding_dim, 1)

    def start_sizes_at(self, mean_gain: float) -> None:
        """Make mu+ and mu- output the mean training gain before the first step."""
        if mean_gain <= 0:
            raise ValueError("mean gain must be positive for a softplus output")
        for head in (self.mu_plus, self.mu_minus):
            nn.init.zeros_(head.weight)
            nn.init.constant_(head.bias, math.log(math.expm1(mean_gain)))

    def forward(self, e: torch.Tensor) -> dict:
        return {"help_logit": self.p_help(e).squeeze(-1),
                "mu_plus": F.softplus(self.mu_plus(e)).squeeze(-1),     # magnitudes >= 0
                "damage_logit": self.p_damage(e).squeeze(-1),
                "mu_minus": F.softplus(self.mu_minus(e)).squeeze(-1)}


def utility(out: dict, risk: float) -> torch.Tensor:
    """Eq. 3: U = p_help * mu+ - lambda * p_dmg * mu-."""
    return (torch.sigmoid(out["help_logit"]) * out["mu_plus"]
            - risk * torch.sigmoid(out["damage_logit"]) * out["mu_minus"])


def damage_pos_weight(gain: torch.Tensor) -> float:
    """Inverse damage rate over the training pool."""
    rate = (gain < -EPSILON).float().mean().item()
    return 1.0 / rate if rate > 0 else 1.0


def utility_loss(out: dict, gain: torch.Tensor, pos_weight: float, huber_delta: float = 0.05,
                 magnitude_weight: float = 1.0):
    """magnitude_weight scales the two Huber (size) terms; training uses 1 / var(g_t)."""
    helps, damages = gain > EPSILON, gain < -EPSILON
    loss = F.binary_cross_entropy_with_logits(out["help_logit"], helps.float())
    loss = loss + F.binary_cross_entropy_with_logits(
        out["damage_logit"], damages.float(), pos_weight=gain.new_tensor(pos_weight))
    if helps.any():
        loss = loss + magnitude_weight * F.huber_loss(out["mu_plus"][helps], gain[helps],
                                                      delta=huber_delta)
    if damages.any():
        loss = loss + magnitude_weight * F.huber_loss(out["mu_minus"][damages], -gain[damages],
                                                      delta=huber_delta)
    return loss
