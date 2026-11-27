"""Gain-table storage: Parquet for scalars, compressed NumPy for arrays (Section 8.1).

One table per (dataset, split). Row i of the scalar frame is row i of every array.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from gainnet.utils import atomic_write

ID_COLUMNS = ["dataset", "split", "fold", "image_id", "city", "row", "col",
              "y0", "x0", "y1", "x1", "valid_pixels"]
STAT_COLUMNS = ["entropy_mean", "entropy_max", "entropy_q90", "margin_mean", "edge_density"]
TARGET_COLUMNS = ["coarse_error", "refined_error", "gain", "help", "damage"]
BASELINE_COLUMNS = ["entropy_mean_calibrated", "cross_scale", "rue_style", "residual_energy_mean"]
SCALAR_COLUMNS = ID_COLUMNS + STAT_COLUMNS + TARGET_COLUMNS + BASELINE_COLUMNS

# shape per tile; "C" is the number of classes, "K" = C + 1, "H" = 8, "B" = 4 size bins
ARRAY_SHAPES = {
    "features": (256, 4, 4),
    "probs_entropy": ("K", 16, 16),
    "class_histogram": ("C",),
    "residual_energy": (16, 16),
    "residual_coherence": (16, 16),
    "orientation_hist": (8,),
    "confusion_coarse": ("C", "C"),
    "confusion_refined": ("C", "C"),
    "confusion_coarse_boundary": ("C", "C"),
    "confusion_refined_boundary": ("C", "C"),
    "fix_map": (16, 16),
    "break_map": (16, 16),
    "buildings_total": (4,),
    "buildings_coarse": (4,),
    "buildings_refined": (4,),
}


def expected_shape(name: str, n_tiles: int, n_classes: int):
    sizes = {"C": n_classes, "K": n_classes + 1}
    return (n_tiles, *(sizes.get(d, d) for d in ARRAY_SHAPES[name]))


def validate(scalars: pd.DataFrame, arrays: dict, n_classes: int) -> None:
    missing = [c for c in SCALAR_COLUMNS if c not in scalars.columns]
    missing += [a for a in ARRAY_SHAPES if a not in arrays]
    if missing:
        raise ValueError(f"missing fields: {missing}")
    for name in ARRAY_SHAPES:
        want = expected_shape(name, len(scalars), n_classes)
        if arrays[name].shape != want:
            raise ValueError(f"{name}: shape {arrays[name].shape}, expected {want}")


def table_paths(directory, dataset: str, split: str):
    stem = Path(directory) / f"{dataset}_{split}"
    return stem.with_suffix(".parquet"), stem.with_suffix(".npz")


def save_table(directory, dataset, split, scalars, arrays, n_classes) -> None:
    validate(scalars, arrays, n_classes)
    parquet, npz = table_paths(directory, dataset, split)
    with atomic_write(npz) as tmp, open(tmp, "wb") as f:
        np.savez_compressed(f, **arrays)
    with atomic_write(parquet) as tmp:      # written last: marks the table complete
        scalars.to_parquet(tmp, index=False)


def load_table(directory, dataset, split):
    parquet, npz = table_paths(directory, dataset, split)
    with np.load(npz) as data:
        arrays = {k: data[k] for k in data.files}
    return pd.read_parquet(parquet), arrays
