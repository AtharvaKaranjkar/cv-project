"""Tile grids and crops (PLAN.md Section 3.2)."""
import numpy as np


def tile_boxes(image_size: int, core: int):
    """Non-overlapping core boxes (row, col, y0, x0, y1, x1) in row-major order."""
    if image_size % core:
        raise ValueError(f"tile core {core} does not divide image size {image_size}")
    n = image_size // core
    return [(r, c, r * core, c * core, (r + 1) * core, (c + 1) * core)
            for r in range(n) for c in range(n)]


def crop_with_border(array: np.ndarray, box, border: int, fill=None) -> np.ndarray:
    """Crop core plus context border from an (H, W[, C]) array.

    Pixels outside the image use edge replication (images, probabilities) when
    fill is None, otherwise the constant `fill` (ignore index for labels).
    """
    _, _, y0, x0, y1, x1 = box
    h, w = array.shape[:2]
    ya, xa, yb, xb = y0 - border, x0 - border, y1 + border, x1 + border
    inner = array[max(ya, 0):min(yb, h), max(xa, 0):min(xb, w)]
    pad = [(max(-ya, 0), max(yb - h, 0)), (max(-xa, 0), max(xb - w, 0))]
    pad += [(0, 0)] * (array.ndim - 2)
    if fill is None:
        return np.pad(inner, pad, mode="edge")
    return np.pad(inner, pad, mode="constant", constant_values=fill)
