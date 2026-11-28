"""Diagnostic selections that are not part of any Gate rule."""
import numpy as np

from gainnet.sim.simulator import mix


def iou_greedy(image_ids, coarse, refined, rho: float, per_image: bool,
               class_index: int = 1) -> np.ndarray:
    """Greedily add the tile that most raises split-level IoU of one class.

    coarse, refined: (tiles, C, C) confusion matrices. The budget is round(rho * tiles),
    per image or over the whole split. It is an upper limit: selection stops when no
    remaining tile raises the IoU. Greedy search, so not a proven optimum.
    """
    image_ids = np.asarray(image_ids)
    n = len(image_ids)
    _, image = np.unique(image_ids, return_inverse=True)
    sizes = np.bincount(image)
    if per_image:
        quota = np.floor(rho * sizes + 0.5).astype(int)
        total = int(quota.sum())
    else:
        quota = sizes.copy()
        total = int(np.floor(rho * n + 0.5))
    c = class_index

    def parts(m):       # true positives and union of one class
        tp = m[..., c, c]
        return tp, m[..., c, :].sum(-1) + m[..., :, c].sum(-1) - tp

    delta_tp, delta_union = (r - k for r, k in zip(parts(refined), parts(coarse)))
    selected = np.zeros(n, dtype=bool)
    tp, union = parts(mix(coarse, refined, selected))
    for _ in range(total):
        open_ = np.flatnonzero(~selected & (quota[image] > 0))
        if not len(open_):
            break
        value = (tp + delta_tp[open_]) / np.maximum(union + delta_union[open_], 1)
        best = int(value.argmax())
        if not value[best] > tp / max(union, 1):
            break
        tile = open_[best]
        selected[tile] = True
        quota[image[tile]] -= 1
        tp, union = tp + delta_tp[tile], union + delta_union[tile]
    return selected
