"""Paired bootstrap over images and Holm correction (PLAN.md Section 13)."""
import numpy as np


def iou_metric(matrices: np.ndarray, class_index=None) -> np.ndarray:
    """Percent IoU from (..., C, C) summed matrices: one class, or the mean."""
    tp = np.diagonal(matrices, axis1=-2, axis2=-1).astype(float)
    union = matrices.sum(-2) + matrices.sum(-1) - tp
    iou = np.where(union > 0, tp / np.maximum(union, 1), np.nan) * 100
    return np.nanmean(iou, axis=-1) if class_index is None else iou[..., class_index]


def paired_bootstrap(method: np.ndarray, baseline: np.ndarray, class_index=None,
                     n_resamples: int = 10_000, seed: int = 0, level: float = 0.95) -> dict:
    """method, baseline: per-image confusion matrices (N, C, C), same image order.

    Split-level IoU is recomputed from the resampled images each time.
    """
    if method.shape != baseline.shape:
        raise ValueError("method and baseline must cover the same images")
    n = len(method)
    counts = np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), size=n_resamples)
    shape = (n_resamples, *method.shape[1:])
    a = iou_metric((counts @ method.reshape(n, -1)).reshape(shape), class_index)
    b = iou_metric((counts @ baseline.reshape(n, -1)).reshape(shape), class_index)
    diff = a - b
    tail = (1 - level) / 2
    low, high = np.quantile(diff, [tail, 1 - tail])
    p = 2 * min((np.sum(diff <= 0) + 1), (np.sum(diff >= 0) + 1)) / (n_resamples + 1)
    observed = iou_metric(method.sum(0), class_index) - iou_metric(baseline.sum(0), class_index)
    return {"mean_difference": float(observed), "ci_low": float(low), "ci_high": float(high),
            "p_value": float(min(p, 1.0))}


def holm(p_values) -> np.ndarray:
    """Holm step-down adjusted p-values, in the input order."""
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p, kind="stable")
    adjusted = np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order])
    out = np.empty_like(p)
    out[order] = np.minimum(adjusted, 1.0)
    return out


def practically_significant(result: dict, minimum: float = 0.5) -> bool:
    """At least `minimum` IoU points with the interval excluding zero."""
    excludes_zero = result["ci_low"] > 0 or result["ci_high"] < 0
    return excludes_zero and abs(result["mean_difference"]) >= minimum
