"""A4: estimate an image's available gain with a linear image head (docs/deviations.md).

Inputs: pooled coarse features and a 10-bin histogram of the ranking score. There is no
e_t, because no learned encoder is used. Target: G_i = mean over tiles of max(g_t, 0).
"""
import numpy as np

PENALTIES = (0.1, 1.0, 10.0, 100.0, 1000.0)


def image_inputs(pooled: np.ndarray, image_ids, scores, edges) -> np.ndarray:
    """(images, F + 10). pooled rows follow the order of first appearance of the ids."""
    image_ids, scores = np.asarray(image_ids), np.asarray(scores, dtype=float)
    rows = []
    for feature, image_id in zip(pooled, dict.fromkeys(image_ids.tolist())):
        values = np.clip(scores[image_ids == image_id], edges[0], edges[-1])
        histogram = np.histogram(values, bins=edges)[0] / len(values)
        rows.append(np.concatenate([feature.astype(float), histogram]))
    return np.stack(rows)


class Ridge:
    """Ridge regression with the penalty chosen by leave-one-out error."""

    def __init__(self, x, y, penalties=PENALTIES):
        self.mean, self.std = x.mean(0), x.std(0) + 1e-9
        z = (x - self.mean) / self.std
        self.y_mean = y.mean()
        target = y - self.y_mean
        best = None
        for penalty in penalties:
            inverse = np.linalg.inv(z @ z.T + penalty * np.eye(len(z)))
            hat = z @ z.T @ inverse                     # dual form: few rows, many columns
            # the intercept is the mean, so it adds 1/n to every leverage
            leverage = np.diag(hat) + 1 / len(z)
            residual = (target - hat @ target) / np.maximum(1 - leverage, 1e-9)
            error = float((residual ** 2).mean())
            if best is None or error < best[0]:
                best = (error, penalty, z.T @ inverse @ target, y - residual)
        _, self.penalty, self.weights, self.leave_one_out = best

    def __call__(self, x) -> np.ndarray:
        return (x - self.mean) / self.std @ self.weights + self.y_mean
