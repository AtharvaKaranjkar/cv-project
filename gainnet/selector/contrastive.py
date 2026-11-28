"""Gain-contrastive loss with entropy-matched hard negatives, and its sampler (3.7)."""
import numpy as np
import torch

from gainnet.tables.gain import EPSILON


def gain_bin_edges(train_gain) -> np.ndarray:
    """Terciles of the positive gains (g > epsilon) on the training pool.

    Team decision of 2026-11-28, replacing five quantile bins (docs/deviations.md).
    """
    gain = np.asarray(train_gain, dtype=float)
    positive = gain[gain > EPSILON]
    if not len(positive):
        raise ValueError("the training pool has no tile with positive gain")
    return np.quantile(positive, [1 / 3, 2 / 3])


def gain_bins(gain, edges) -> np.ndarray:
    """0 damage (g < -eps), 1 neutral (|g| <= eps), 2-4 help split at `edges`."""
    gain = np.asarray(gain, dtype=float)
    helps = 2 + np.searchsorted(edges, gain, side="right")
    return np.where(gain < -EPSILON, 0, np.where(gain > EPSILON, helps, 1))


def contrastive_loss(projection, bins, entropy, temperature: float = 0.1,
                     gamma: float = 1.0, tau: float = 0.05):
    """Supervised contrastive loss; negatives with similar entropy are weighted by gamma.

    projection: (N, D) L2-normalised. entropy: (N,) mean coarse entropy in [0, 1].
    """
    n = len(bins)
    similarity = projection @ projection.t() / temperature
    other = ~torch.eye(n, dtype=torch.bool, device=projection.device)
    positive = (bins[:, None] == bins[None, :]) & other
    hard = ((entropy[:, None] - entropy[None, :]).abs() <= tau) & ~positive & other
    weight = torch.ones_like(similarity)
    weight[hard] = gamma
    log_denominator = torch.logsumexp(
        (similarity + weight.log()).masked_fill(~other, float("-inf")), dim=1)
    log_prob = similarity - log_denominator[:, None]
    count = positive.sum(1)
    has = count > 0
    if not has.any():
        return projection.sum() * 0
    return -(log_prob * positive).sum(1)[has].div(count[has]).mean()


def entropy_stratified_batches(entropy, batch_size: int, n_batches: int, seed: int,
                               n_strata: int = 10):
    """Yield index batches with equal draws from each entropy decile."""
    if batch_size % n_strata:
        raise ValueError("batch size must be a multiple of the number of strata")
    rng = np.random.default_rng(seed)
    order = np.argsort(np.asarray(entropy), kind="stable")
    strata = np.array_split(order, n_strata)
    each = batch_size // n_strata
    for _ in range(n_batches):
        yield np.concatenate([rng.choice(s, each, replace=len(s) < each) for s in strata])
