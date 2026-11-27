"""Confusion-matrix selection simulator used by every experiment (PLAN.md Section 8.2)."""
import numpy as np
from scipy.stats import spearmanr

from gainnet.tables.gain import EPSILON

SMALL_BINS = [0, 1]  # buildings under 400 px


def iou_per_class(matrix: np.ndarray) -> np.ndarray:
    """IoU per class; NaN for a class absent from both truth and prediction."""
    tp = np.diag(matrix).astype(float)
    union = matrix.sum(0) + matrix.sum(1) - tp
    return np.where(union > 0, tp / np.maximum(union, 1), np.nan)


def mix(coarse: np.ndarray, refined: np.ndarray, selected: np.ndarray) -> np.ndarray:
    """Refined matrices for selected tiles, coarse for the rest, summed."""
    return refined[selected].sum(0) + coarse[~selected].sum(0)


def simulate(scalars, arrays: dict, selected, building_class=None, costs=None) -> dict:
    """Score one selection over a split. IoU values are fractions in [0, 1].

    building_class: index of the building class (Inria: 1) or None.
    costs: {"coarse", "signal", "refine"} GFLOPs, or None.
    """
    selected = np.asarray(selected, dtype=bool)
    if selected.shape != (len(scalars),):
        raise ValueError("selected must have one flag per tile")
    full = mix(arrays["confusion_coarse"], arrays["confusion_refined"], selected)
    edge = mix(arrays["confusion_coarse_boundary"], arrays["confusion_refined_boundary"], selected)
    iou = iou_per_class(full)

    gain = scalars["gain"].to_numpy()
    valid = scalars["valid_pixels"].to_numpy()
    n_selected = int(selected.sum())
    damaged = selected & (gain < -EPSILON)
    damaged_pixels = float((-gain[damaged] * valid[damaged]).sum())
    n_images = scalars["image_id"].nunique()

    out = {
        "iou_per_class": iou,
        "miou": float(np.nanmean(iou)),
        "boundary_iou": float(np.nanmean(iou_per_class(edge))),
        "rho_realised": n_selected / len(scalars),
        "damage_rate": float(damaged.sum() / n_selected) if n_selected else 0.0,
        "damaged_weighted_pixels": damaged_pixels,
        "net_damaged_pct": 100.0 * damaged_pixels / float(valid.sum()),
        "tiles_per_image_p95": float(np.percentile(
            scalars.assign(_s=selected).groupby("image_id")["_s"].sum(), 95)),
    }
    if building_class is not None:
        out["building_iou"] = float(iou[building_class])
        total = arrays["buildings_total"][:, SMALL_BINS].sum()
        found = np.where(selected[:, None], arrays["buildings_refined"],
                         arrays["buildings_coarse"])[:, SMALL_BINS].sum()
        out["small_building_recall"] = float(found / total) if total else float("nan")
    if costs is not None:
        out["gflops_per_image"] = (costs["coarse"] + costs["signal"]
                                   + costs["refine"] * n_selected / n_images)
    return out


def select_top_k(image_ids, scores, k_per_image, require_positive: bool = False) -> np.ndarray:
    """Top-k tiles of each image by score. k_per_image: int or {image_id: int}."""
    image_ids = np.asarray(image_ids)
    scores = np.asarray(scores, dtype=float)
    selected = np.zeros(len(scores), dtype=bool)
    for image_id in dict.fromkeys(image_ids.tolist()):
        index = np.flatnonzero(image_ids == image_id)
        k = k_per_image[image_id] if isinstance(k_per_image, dict) else k_per_image
        order = index[np.argsort(-scores[index], kind="stable")]
        if require_positive:
            order = order[scores[order] > 0]
        selected[order[:max(int(k), 0)]] = True
    return selected


def gain_capture(method: float, coarse_only: float, oracle: float) -> float:
    span = oracle - coarse_only
    return float((method - coarse_only) / span) if abs(span) > 1e-12 else float("nan")


def within_image_spearman(image_ids, scores, gain) -> float:
    """Rank correlation of scores with gain inside each image, averaged."""
    image_ids, scores, gain = map(np.asarray, (image_ids, scores, gain))
    values = []
    for image_id in np.unique(image_ids):
        m = image_ids == image_id
        if np.ptp(scores[m]) > 0 and np.ptp(gain[m]) > 0:
            values.append(spearmanr(scores[m], gain[m]).statistic)
    return float(np.mean(values)) if values else float("nan")
