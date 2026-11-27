"""Mask decoding for both datasets (PLAN.md Sections 4.1 and 4.2)."""
import numpy as np


def decode_inria(mask: np.ndarray):
    """0/255 mask -> 0/1. Returns (labels, number of pixels that were neither)."""
    corrected = int(((mask != 0) & (mask != 255)).sum())
    return (mask >= 128).astype(np.uint8), corrected


def decode_deepglobe(rgb: np.ndarray, colours, unknown_colour, ignore_index: int = 255):
    """Map each RGB pixel to the nearest valid colour.

    Unknown (black) becomes ignore_index. Returns (labels, corrected pixel count),
    where corrected pixels are those that did not match any listed colour exactly.
    """
    palette = np.array(list(colours) + [unknown_colour], dtype=np.int32)
    flat = rgb.reshape(-1, 3).astype(np.int32)
    best = np.full(len(flat), np.iinfo(np.int32).max, dtype=np.int32)
    index = np.zeros(len(flat), dtype=np.uint8)
    for i, colour in enumerate(palette):
        dist = ((flat - colour) ** 2).sum(axis=1, dtype=np.int32)
        closer = dist < best
        best[closer], index[closer] = dist[closer], i
    corrected = int((best != 0).sum())
    index[index == len(colours)] = ignore_index
    return index.reshape(rgb.shape[:2]), corrected
