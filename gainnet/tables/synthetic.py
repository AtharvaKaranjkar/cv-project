"""Synthetic gain table with the real schema, for developing selector code only.

Gain depends partly on entropy and partly on residual energy; a fixed fraction of
tiles has negative gain. Confusion matrices, gain and fix / break maps agree.
"""
import numpy as np
import pandas as pd


def _field(rng, level, noise=0.25):
    """(N,) levels -> (N, 16, 16) non-negative maps whose mean tracks the level."""
    x = level[:, None, None] * rng.lognormal(0.0, noise, size=(len(level), 16, 16))
    return x.astype(np.float32)


def make_synthetic(cfg: dict):
    rng = np.random.default_rng(cfg["seed"])
    side, core, c = cfg["tiles_per_side"], cfg["tile_core"], cfg["n_classes"]
    per_image = side * side
    n = cfg["n_images"] * per_image
    pixels = core * core
    weights = np.asarray(cfg["class_weights"], dtype=float)
    if c != 2 or len(weights) != 2:
        raise ValueError("the synthetic table models the binary (building) case")

    image = np.repeat(np.arange(cfg["n_images"]), per_image)
    difficulty = rng.beta(2.0, 4.0, cfg["n_images"])[image]      # images differ in content
    entropy = np.clip(difficulty * rng.lognormal(0.0, 0.5, n), 0.0, 1.0)
    residual = np.clip(difficulty * rng.lognormal(0.0, 0.5, n), 0.0, 1.0)

    def standardise(x):
        return (x - x.mean()) / x.std()

    latent = (cfg["entropy_weight"] * standardise(entropy)
              + cfg["residual_weight"] * standardise(residual)
              + cfg["noise_weight"] * rng.standard_normal(n))
    rank = latent.argsort().argsort() / n                        # uniform in [0, 1)
    neg, neu = cfg["damage_fraction"], cfg["neutral_fraction"]

    # target change in error rate per tile: damage, neutral, help
    change = np.zeros(n)
    hurt, good = rank < neg, rank >= neg + neu
    change[hurt] = -(0.002 + 0.03 * (neg - rank[hurt]) / neg)
    change[good] = 0.002 + 0.08 * ((rank[good] - neg - neu) / (1 - neg - neu)) ** 2

    # binary confusion counts: building pixels, coarse errors, then refined errors
    building = np.round(pixels * np.clip(rng.beta(1.5, 8.0, n), 0.02, 0.6)).astype(np.int64)
    background = pixels - building
    base = 0.05 + 0.15 * entropy
    err_bg = np.round(background * base * 0.5).astype(np.int64)
    err_fg = np.round(building * np.clip(base * 2.0, 0, 0.9)).astype(np.int64)
    delta = np.round(change * pixels / weights.mean()).astype(np.int64)
    delta_fg = np.clip(np.round(delta * 0.6).astype(np.int64), err_fg - building, err_fg)
    delta_bg = np.clip(delta - delta_fg, err_bg - background, err_bg)
    ref_bg, ref_fg = err_bg - delta_bg, err_fg - delta_fg

    def matrix(e_bg, e_fg, total_bg, total_fg):
        return np.stack([np.stack([total_bg - e_bg, e_bg], 1),
                         np.stack([e_fg, total_fg - e_fg], 1)], 1)

    coarse = matrix(err_bg, err_fg, background, building)
    refined = matrix(ref_bg, ref_fg, background, building)
    share = rng.uniform(0.1, 0.3, n)[:, None, None]              # part near boundaries
    coarse_error = (err_bg * weights[0] + err_fg * weights[1]) / pixels
    refined_error = (ref_bg * weights[0] + ref_fg * weights[1]) / pixels
    gain = coarse_error - refined_error

    # fix minus break equals the gain in every cell on average
    churn = rng.uniform(0.0, 0.01, n)
    fix = np.maximum(gain, 0) + churn
    brk = np.maximum(-gain, 0) + churn
    pattern = rng.dirichlet(np.ones(256), size=n).reshape(n, 16, 16) * 256
    fix_map = np.clip(fix[:, None, None] * pattern, 0, 1).astype(np.float32)
    break_map = np.clip(brk[:, None, None] * pattern, 0, 1).astype(np.float32)

    entropy_map = np.clip(_field(rng, entropy), 0, 1)
    p_building = np.clip(_field(rng, building / pixels), 0, 1)
    probs_entropy = np.stack([1 - p_building, p_building, entropy_map], axis=1)
    features = rng.standard_normal((n, cfg["feature_channels"], 4, 4)).astype(np.float16) * 0.5
    features[:, 0] += entropy[:, None, None].astype(np.float16) * 4

    counts = rng.poisson((building / pixels * 40)[:, None] * [0.2, 0.3, 0.3, 0.2])
    found_coarse = rng.binomial(counts, [0.1, 0.3, 0.6, 0.85])
    found_refined = rng.binomial(counts, [0.4, 0.65, 0.8, 0.9])

    rows, cols = np.divmod(np.tile(np.arange(per_image), cfg["n_images"]), side)
    entropy_mean = entropy_map.mean((1, 2))
    residual_energy = _field(rng, residual * 0.01)
    scalars = pd.DataFrame({
        "dataset": cfg["dataset"], "split": cfg["split"], "fold": 1 + image % 2,
        "image_id": [f"syn{i:03d}" for i in image], "city": "synthetic",
        "row": rows, "col": cols, "y0": rows * core, "x0": cols * core,
        "y1": (rows + 1) * core, "x1": (cols + 1) * core, "valid_pixels": pixels,
        "entropy_mean": entropy_mean,
        "entropy_max": entropy_map.max((1, 2)),
        "entropy_q90": np.quantile(entropy_map, 0.9, axis=(1, 2)),
        "margin_mean": (1 - np.abs(1 - 2 * p_building)).mean((1, 2)),
        "edge_density": np.clip(residual * rng.lognormal(0, 0.3, n) * 0.2, 0, 1),
        "coarse_error": coarse_error, "refined_error": refined_error, "gain": gain,
        "help": gain > 0.001, "damage": gain < -0.001,
        "entropy_mean_calibrated": entropy_mean ** 0.9,
        "cross_scale": np.clip(entropy * rng.lognormal(0, 0.4, n) * 0.3, 0, 1),
        "rue_style": entropy_mean * residual,
        "residual_energy_mean": residual_energy.mean((1, 2)),
    })
    arrays = {
        "features": features,
        "probs_entropy": probs_entropy.astype(np.float16),
        "class_histogram": np.stack([1 - building / pixels, building / pixels], 1).astype(np.float32),
        "residual_energy": residual_energy,
        "residual_coherence": rng.uniform(0, 1, (n, 16, 16)).astype(np.float32),
        "orientation_hist": rng.dirichlet(np.ones(8), size=n).astype(np.float32),
        "confusion_coarse": coarse,
        "confusion_refined": refined,
        "confusion_coarse_boundary": np.floor(coarse * share).astype(np.int64),
        "confusion_refined_boundary": np.floor(refined * share).astype(np.int64),
        "fix_map": fix_map,
        "break_map": break_map,
        "buildings_total": counts,
        "buildings_coarse": found_coarse,
        "buildings_refined": found_refined,
    }
    return scalars, arrays
