"""Gain targets, confusion matrices and dense gain maps (PLAN.md Sections 3.5, 8.1)."""
import numpy as np
from scipy import ndimage

EPSILON = 0.001  # help / damage threshold, fixed by the plan


def class_weights(pixel_counts) -> np.ndarray:
    """Inverse square root of class frequency in the training pool, mean 1."""
    freq = np.asarray(pixel_counts, dtype=float)
    if (freq <= 0).any():
        raise ValueError("every class needs at least one pixel in the training pool")
    w = 1.0 / np.sqrt(freq / freq.sum())
    return w / w.mean()


def confusion(label: np.ndarray, pred: np.ndarray, n_classes: int, mask=None,
              ignore_index: int = 255) -> np.ndarray:
    """C x C counts, rows = truth, columns = prediction."""
    keep = label != ignore_index
    if mask is not None:
        keep &= mask
    idx = n_classes * label[keep].astype(np.int64) + pred[keep].astype(np.int64)
    return np.bincount(idx, minlength=n_classes ** 2).reshape(n_classes, n_classes)


def boundary_mask(label: np.ndarray, radius: int = 3, ignore_index: int = 255) -> np.ndarray:
    """Pixels within `radius` px of a ground-truth class boundary.

    Compute on the full image label, then crop to tiles. Edges against ignored
    pixels are not boundaries.
    """
    edge = np.zeros(label.shape, dtype=bool)
    valid = label != ignore_index
    for axis in (0, 1):
        a = [slice(None)] * 2
        b = [slice(None)] * 2
        a[axis], b[axis] = slice(None, -1), slice(1, None)
        a, b = tuple(a), tuple(b)
        change = (label[a] != label[b]) & valid[a] & valid[b]
        edge[a] |= change
        edge[b] |= change
    if not edge.any():
        return edge
    return ndimage.distance_transform_edt(~edge) <= radius


def _pixel_weights(label, weights, ignore_index):
    valid = label != ignore_index
    w = np.zeros(label.shape, dtype=float)
    w[valid] = np.asarray(weights)[label[valid]]
    return valid, w


def tile_targets(label, coarse_pred, refined_pred, weights, ignore_index: int = 255,
                 cell_grid: int = 16) -> dict:
    """Eq. 1 gain, flags and fix / break maps for one tile core."""
    valid, w = _pixel_weights(label, weights, ignore_index)
    coarse_wrong = (coarse_pred != label) & valid
    refined_wrong = (refined_pred != label) & valid
    n = int(valid.sum())
    denom = max(n, 1)
    coarse_error = float(w[coarse_wrong].sum() / denom)
    refined_error = float(w[refined_wrong].sum() / denom)
    gain = coarse_error - refined_error

    # unweighted pixel flags: cell fractions stay in [0, 1]; class weights enter g_t only
    fixed = coarse_wrong & ~refined_wrong
    broken = ~coarse_wrong & refined_wrong & valid
    ys = np.linspace(0, label.shape[0], cell_grid + 1).round().astype(int)
    xs = np.linspace(0, label.shape[1], cell_grid + 1).round().astype(int)
    fix_map = np.zeros((cell_grid, cell_grid), dtype=np.float32)
    break_map = np.zeros_like(fix_map)
    for i in range(cell_grid):
        for j in range(cell_grid):
            cell = (slice(ys[i], ys[i + 1]), slice(xs[j], xs[j + 1]))
            count = max(int(valid[cell].sum()), 1)
            fix_map[i, j] = fixed[cell].sum() / count
            break_map[i, j] = broken[cell].sum() / count
    return {"valid_pixels": n, "coarse_error": coarse_error, "refined_error": refined_error,
            "gain": gain, "help": gain > EPSILON, "damage": gain < -EPSILON,
            "fix_map": fix_map, "break_map": break_map}
