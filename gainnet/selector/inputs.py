"""Selector inputs from a gain table (PLAN.md Section 3.7)."""
import numpy as np
import torch


def scalar_matrix(scalars, arrays) -> np.ndarray:
    """Entropy mean / max / q90, margin, class histogram, edge density per tile."""
    return np.concatenate([
        scalars[["entropy_mean", "entropy_max", "entropy_q90", "margin_mean"]].to_numpy(),
        arrays["class_histogram"], scalars[["edge_density"]].to_numpy()], axis=1)


def detail_statistics(arrays, scalars=None) -> dict:
    """Normalisation of detail maps and scalar statistics, from training-pool tables only."""
    energy = np.log(arrays["residual_energy"] + 1e-8)
    coherence = np.log(arrays["residual_coherence"] + 1e-3)
    stats = {"mean": [float(energy.mean()), float(coherence.mean())],
             "std": [float(energy.std() + 1e-6), float(coherence.std() + 1e-6)]}
    if scalars is not None:
        numbers = scalar_matrix(scalars, arrays)
        stats["scalar_mean"] = numbers.mean(0).tolist()
        stats["scalar_std"] = (numbers.std(0) + 1e-6).tolist()
    return stats


def prepare(scalars, arrays, stats: dict) -> dict:
    detail = np.stack([np.log(arrays["residual_energy"] + 1e-8),
                       np.log(arrays["residual_coherence"] + 1e-3)], axis=1)
    mean = np.array(stats["mean"])[None, :, None, None]
    std = np.array(stats["std"])[None, :, None, None]
    numbers = scalar_matrix(scalars, arrays)
    if "scalar_mean" in stats:
        numbers = (numbers - np.array(stats["scalar_mean"])) / np.array(stats["scalar_std"])

    def tensor(x):
        return torch.from_numpy(np.asarray(x, dtype=np.float32).copy())

    return {"features": tensor(arrays["features"]),
            "probs_entropy": tensor(arrays["probs_entropy"]),
            "scalars": tensor(numbers),
            "detail_maps": tensor((detail - mean) / std),
            "histogram": tensor(arrays["orientation_hist"])}
