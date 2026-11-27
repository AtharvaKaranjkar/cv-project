"""Selector inputs from a gain table (PLAN.md Section 3.7)."""
import numpy as np
import torch


def detail_statistics(arrays) -> dict:
    """Normalisation of the log-scaled detail maps, from training-pool tables only."""
    energy = np.log(arrays["residual_energy"] + 1e-8)
    coherence = np.log(arrays["residual_coherence"] + 1e-3)
    return {"mean": [float(energy.mean()), float(coherence.mean())],
            "std": [float(energy.std() + 1e-6), float(coherence.std() + 1e-6)]}


def prepare(scalars, arrays, stats: dict) -> dict:
    detail = np.stack([np.log(arrays["residual_energy"] + 1e-8),
                       np.log(arrays["residual_coherence"] + 1e-3)], axis=1)
    mean = np.array(stats["mean"])[None, :, None, None]
    std = np.array(stats["std"])[None, :, None, None]
    numbers = np.concatenate([
        scalars[["entropy_mean", "entropy_max", "entropy_q90", "margin_mean"]].to_numpy(),
        arrays["class_histogram"], scalars[["edge_density"]].to_numpy()], axis=1)

    def tensor(x):
        return torch.from_numpy(np.asarray(x, dtype=np.float32).copy())

    return {"features": tensor(arrays["features"]),
            "probs_entropy": tensor(arrays["probs_entropy"]),
            "scalars": tensor(numbers),
            "detail_maps": tensor((detail - mean) / std),
            "histogram": tensor(arrays["orientation_hist"])}
