"""Compare allocation methods at exactly the same realised budget."""
import numpy as np

from gainnet.evaluation.statistics import iou_metric


def interpolate(realised, values, at) -> np.ndarray:
    """Value at realised budgets `at`, linear on the (realised, value) curve.

    Points with equal realised budget are averaged; NaN outside the curve.
    """
    x, inverse = np.unique(np.round(np.asarray(realised, dtype=float), 12), return_inverse=True)
    y = np.bincount(inverse, weights=values) / np.bincount(inverse)
    return np.interp(at, x, y, left=np.nan, right=np.nan)


def bootstrap_curves(matrices, spent, tiles_per_image: int, at, class_index=None,
                     n_resamples: int = 10_000, seed: int = 0) -> np.ndarray:
    """IoU at matched budgets for resampled images.

    matrices: (targets, images, C, C); spent: (targets, images) tiles refined.
    Returns (resamples, len(at)). The same seed gives the same resamples, so two
    methods can be differenced pairwise.
    """
    targets, images = spent.shape
    counts = np.random.default_rng(seed).multinomial(images, np.full(images, 1 / images),
                                                     size=n_resamples)
    shape = matrices.shape[2:]
    flat = matrices.reshape(targets, images, -1)
    summed = np.einsum("ri,tic->rtc", counts, flat, optimize=True)
    values = iou_metric(summed.reshape(n_resamples, targets, *shape), class_index)
    realised = counts @ spent.T / (images * tiles_per_image)
    return np.stack([interpolate(realised[r], values[r], at) for r in range(n_resamples)])
