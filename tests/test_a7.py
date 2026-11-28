"""A7 and the matched-budget comparison."""
import numpy as np
import pytest

from gainnet.budget.controller import adaptive_threshold
from gainnet.budget.matched import bootstrap_curves, interpolate


def test_a7_corrects_a_shifted_threshold():
    rng = np.random.default_rng(0)
    ids = np.repeat(np.arange(300), 100)
    values = rng.random(len(ids)) * 0.5             # the shift: calibrated on [0, 1]
    tau0 = 0.8                                      # would refine nothing here
    fixed = adaptive_threshold(ids, values, tau0, step=0.0, rho=0.2)
    adjusted = adaptive_threshold(ids, values, tau0, step=2.0, rho=0.2)
    assert fixed.sum() == 0
    # proportional correction of the average error leaves a gap: here the spend settles
    # where f = (0.5 - tau) / 0.5 and tau = tau0 + step * (f - rho), so f = 0.04
    assert adjusted.mean() == pytest.approx(0.04, abs=0.005)
    stronger = adaptive_threshold(ids, values, tau0, step=20.0, rho=0.2)
    assert adjusted.mean() < stronger.mean() <= 0.2
    assert adjusted.reshape(300, 100).sum(1).max() <= 60


def test_a7_without_correction_is_a_capped_threshold():
    ids = np.repeat([0, 1], 10)
    values = np.linspace(0, 1, 20)
    selected = adaptive_threshold(ids, values, 0.0, 0.0, 0.2)
    assert selected.reshape(2, 10).sum(1).tolist() == [6, 6]    # k_max = ceil(0.6 x 10)


def test_interpolation_at_matched_budget():
    assert interpolate([0.3, 0.1, 0.1], [30.0, 8.0, 12.0], [0.1, 0.2]).tolist() == [10.0, 20.0]
    assert np.isnan(interpolate([0.1, 0.3], [1.0, 2.0], [0.5]))[0]


def test_bootstrap_of_identical_images_is_constant():
    one = np.array([[5, 1], [1, 3]])
    matrices = np.stack([np.stack([one] * 4), np.stack([one * 2] * 4)])
    spent = np.array([[1] * 4, [3] * 4])
    out = bootstrap_curves(matrices, spent, 10, [0.2], class_index=1, n_resamples=20)
    assert np.allclose(out, 60.0)
