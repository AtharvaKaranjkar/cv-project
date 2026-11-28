"""A4's image head: ridge with leave-one-out predictions."""
import numpy as np

from gainnet.budget.image_head import Ridge, image_inputs


def test_leave_one_out_matches_refitting():
    rng = np.random.default_rng(0)
    x, y = rng.random((12, 5)), rng.random(12)
    model = Ridge(x, y, penalties=(1.0,))
    z = (x - model.mean) / model.std             # fixed normalisation, as in the shortcut
    for i in range(12):
        keep = np.arange(12) != i
        a = np.column_stack([np.ones(11), z[keep]])
        penalty = np.diag([0.0] + [1.0] * 5)
        w = np.linalg.solve(a.T @ a + penalty, a.T @ y[keep])
        # close to a refit (the intercept is handled by centring)
        assert abs(model.leave_one_out[i] - (w[0] + z[i] @ w[1:])) < 0.05


def test_ridge_learns_and_histogram_sums_to_one():
    rng = np.random.default_rng(1)
    x = rng.random((60, 8))
    y = x @ np.arange(8) / 10
    assert np.corrcoef(Ridge(x, y)(x), y)[0, 1] > 0.99
    ids = np.repeat(["a", "b"], 5)
    inputs = image_inputs(np.ones((2, 3)), ids, rng.random(10) * 2, np.linspace(0, 1, 11))
    assert inputs.shape == (2, 13) and np.allclose(inputs[:, 3:].sum(1), 1)
