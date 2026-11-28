"""Let C4 and A1-A6 run on any selection score (docs/deviations.md, final round).

A utility (GainNet heads) keeps the plan's rule: G_hat = mean max(U, 0), skip U <= 0.
Any other score keeps its ranking; an isotonic regression of max(g, 0) on the score
gives the per-tile gain estimate behind G_hat.
"""
import numpy as np


class Isotonic:
    """Non-decreasing least-squares fit of y on x (pool adjacent violators)."""

    def __init__(self, x, y):
        x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
        xs, start = np.unique(x, return_inverse=True)       # tied x share one value
        weight = np.bincount(start).astype(float)
        value = np.bincount(start, weights=y) / weight
        blocks = []                                          # [value, weight, x sum]
        for v, w, centre in zip(value, weight, xs):
            blocks.append([v, w, centre * w])
            while len(blocks) > 1 and blocks[-2][0] >= blocks[-1][0]:
                v2, w2, c2 = blocks.pop()
                v1, w1, c1 = blocks[-1]
                blocks[-1] = [(v1 * w1 + v2 * w2) / (w1 + w2), w1 + w2, c1 + c2]
        self.x = np.array([c / w for _, w, c in blocks])
        self.y = np.array([v for v, _, _ in blocks])

    def __call__(self, x) -> np.ndarray:
        return np.interp(np.asarray(x, dtype=float), self.x, self.y)


class ScoreAdapter:
    """Turns a score into (ranking utility, per-tile gain estimate).

    init_scores, init_gain: tiles used to start the controller (never the split scored).
    """

    def __init__(self, init_scores, init_gain, is_utility: bool):
        init_scores = np.asarray(init_scores, dtype=float)
        self.is_utility = is_utility
        if not is_utility:
            self.fit = Isotonic(init_scores, np.maximum(init_gain, 0))
            self.mean, self.std = init_scores.mean(), init_scores.std() + 1e-12

    def __call__(self, scores):
        scores = np.asarray(scores, dtype=float)
        if self.is_utility:
            return scores, np.maximum(scores, 0)
        estimate = self.fit(scores)
        # strictly increasing in the score and positive, so the ranking is unchanged
        z = np.clip((scores - self.mean) / self.std, -30, 30)
        key = 1 / (1 + np.exp(-z))
        return np.where(estimate > 0, key, 0.0), estimate


def image_estimates(image_ids, estimate) -> dict:
    """G_hat of each image: the mean per-tile estimate."""
    image_ids, estimate = np.asarray(image_ids), np.asarray(estimate, dtype=float)
    return {i: float(estimate[image_ids == i].mean()) for i in dict.fromkeys(image_ids.tolist())}
