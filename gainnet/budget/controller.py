"""C4 streaming budget controller and allocation methods A1-A6 (PLAN.md Section 3.9).

Every function returns a boolean selection over all tiles. Choices where the plan
is silent are listed in docs/deviations.md.
"""
import math

import numpy as np

from gainnet.sim.simulator import select_top_k


def _round(x: float) -> int:
    return int(math.floor(x + 0.5))


def _images(image_ids):
    """(id, tile indices) in order of first appearance (the stream order)."""
    image_ids = np.asarray(image_ids)
    for image_id in dict.fromkeys(image_ids.tolist()):
        yield image_id, np.flatnonzero(image_ids == image_id)


def _top_positive(index, utility, k):
    order = index[np.argsort(-utility[index], kind="stable")]
    return order[utility[order] > 0][:max(k, 0)]


def image_gain_estimate(utility) -> float:
    """Default G_hat: mean over tiles of max(U, 0)."""
    return float(np.maximum(utility, 0).mean())


def fixed(image_ids, utility, rho: float) -> np.ndarray:
    """A1: k = round(rho * |T_i|), skipping U <= 0."""
    k = {i: _round(rho * len(idx)) for i, idx in _images(image_ids)}
    return select_top_k(image_ids, utility, k, require_positive=True)


def threshold_from_validation(val_utility, rho: float) -> float:
    """Threshold that refines a fraction rho of validation tiles (never below 0)."""
    values = np.sort(np.asarray(val_utility, dtype=float))[::-1]
    k = _round(rho * len(values))
    if k >= len(values):
        return 0.0
    return max(float(values[k]), 0.0)


def threshold(utility, tau: float) -> np.ndarray:
    """A2: refine tiles above the validation threshold."""
    return np.asarray(utility) > tau


class BudgetController:
    """A3 / A4: converts per-image estimated gain into a per-image tile count."""

    def __init__(self, rho: float, initial_mean_gain: float, eta: float = 0.1,
                 k_max_fraction: float = 0.6):
        self.rho, self.eta, self.k_max_fraction = rho, eta, k_max_fraction
        self.mean_gain = float(initial_mean_gain)
        self.count = 1          # the validation value counts as one observation
        self.balance = 0.0      # allowance minus tiles spent, from earlier images

    def step(self, utility, estimate=None) -> np.ndarray:
        """Process one image; returns the indices of the tiles to refine."""
        utility = np.asarray(utility, dtype=float)
        n = len(utility)
        estimate = image_gain_estimate(utility) if estimate is None else float(estimate)
        ratio = estimate / self.mean_gain if self.mean_gain > 0 else 1.0
        k = _round(self.rho * n * ratio + self.eta * self.balance)
        k = min(max(k, 0), math.ceil(self.k_max_fraction * n))
        chosen = _top_positive(np.arange(n), utility, k)
        self.balance += self.rho * n - len(chosen)
        self.count += 1
        self.mean_gain += (estimate - self.mean_gain) / self.count
        return chosen


def stream(image_ids, utility, controller: BudgetController, estimates=None) -> np.ndarray:
    """Run the controller over images in order. estimates: {image_id: G_hat} for A4."""
    utility = np.asarray(utility, dtype=float)
    selected = np.zeros(len(utility), dtype=bool)
    for image_id, index in _images(image_ids):
        estimate = None if estimates is None else estimates[image_id]
        selected[index[controller.step(utility[index], estimate)]] = True
    return selected


def adaptive_threshold(image_ids, values, tau0: float, step: float, rho: float,
                       k_max_fraction: float = 0.6) -> np.ndarray:
    """A7: a threshold that corrects itself after every image of the stream.

    Refine tiles with value > tau (at most k_max, highest first), then set
    tau = tau0 + step * e, e = (tiles spent - rho * tiles seen) / tiles seen so far.
    """
    values = np.asarray(values, dtype=float)
    selected = np.zeros(len(values), dtype=bool)
    tau, spent, seen = float(tau0), 0, 0
    for _, index in _images(image_ids):
        order = index[np.argsort(-values[index], kind="stable")]
        chosen = order[values[order] > tau][:math.ceil(k_max_fraction * len(index))]
        selected[chosen] = True
        spent, seen = spent + len(chosen), seen + len(index)
        tau = tau0 + step * (spent - rho * seen) / seen
    return selected


def global_top_k(utility, rho: float) -> np.ndarray:
    """A5: offline top-K over the whole split."""
    utility = np.asarray(utility, dtype=float)
    chosen = _top_positive(np.arange(len(utility)), utility, _round(rho * len(utility)))
    selected = np.zeros(len(utility), dtype=bool)
    selected[chosen] = True
    return selected


def oracle_allocation(image_ids, utility, gain, rho: float) -> np.ndarray:
    """A6: best per-image counts using true gains, keeping the U ranking per image.

    Exact dynamic programme over at most round(rho * N) tiles in total.
    """
    utility, gain = np.asarray(utility, dtype=float), np.asarray(gain, dtype=float)
    budget = _round(rho * len(utility))
    ranked = [_top_positive(index, utility, len(index)) for _, index in _images(image_ids)]
    best = np.zeros(budget + 1)               # best total gain using at most b tiles
    choices = []
    for order in ranked:
        value = np.concatenate([[0.0], np.cumsum(gain[order])])
        top = best.copy()
        arg = np.zeros(budget + 1, dtype=np.int64)
        for k in range(1, min(len(order), budget) + 1):
            candidate = best[:budget + 1 - k] + value[k]
            better = candidate > top[k:]
            top[k:][better] = candidate[better]
            arg[k:][better] = k
        best = top
        choices.append(arg)
    selected = np.zeros(len(utility), dtype=bool)
    remaining = budget
    for order, arg in zip(reversed(ranked), reversed(choices)):
        k = int(arg[remaining])
        selected[order[:k]] = True
        remaining -= k
    return selected
