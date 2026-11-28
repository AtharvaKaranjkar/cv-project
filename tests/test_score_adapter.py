"""C4 with any score: isotonic gain estimate and an unchanged ranking."""
import numpy as np

from gainnet.budget import controller as c4
from gainnet.budget.signals import Isotonic, ScoreAdapter, image_estimates


def test_isotonic_pools_violators():
    fit = Isotonic([1, 2, 3, 4], [1.0, 3.0, 2.0, 4.0])
    assert np.allclose(fit([1, 2.5, 4]), [1.0, 2.5, 4.0])
    x = np.random.default_rng(0).random(500)
    y = x + np.random.default_rng(1).normal(0, 0.3, 500)
    predicted = Isotonic(x, y)(np.sort(x))
    assert (np.diff(predicted) >= -1e-12).all() and abs(predicted.mean() - y.mean()) < 0.02


def test_adapter_keeps_the_ranking_and_c4_spends_more_on_rich_images():
    rng = np.random.default_rng(0)
    ids = np.repeat(np.arange(100), 100)
    level = np.repeat(rng.uniform(0.1, 1.0, 100), 100)
    score = level * rng.random(len(ids)) - 5            # all negative, like a ranker
    gain = (score + 5) * 0.1
    adapter = ScoreAdapter(score, gain, is_utility=False)
    key, estimate = adapter(score)
    assert (np.argsort(key, kind="stable") == np.argsort(score, kind="stable")).mean() > 0.99
    estimates = image_estimates(ids, estimate)
    controller = c4.BudgetController(0.2, float(np.mean(list(estimates.values()))))
    selected = c4.stream(ids, key, controller, estimates)
    per_image = selected.reshape(100, 100).sum(1)
    assert abs(selected.mean() - 0.2) < 0.02
    assert np.corrcoef(per_image, level[::100])[0, 1] > 0.8


def test_utility_keeps_the_plan_rule():
    u = np.array([-1.0, 0.5, 0.0, 2.0])
    key, estimate = ScoreAdapter(u, u, is_utility=True)(u)
    assert np.array_equal(key, u) and estimate.tolist() == [0, 0.5, 0, 2.0]
