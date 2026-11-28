"""Selector and baseline training on a small synthetic gain table (CPU)."""
import numpy as np
import pytest
import torch

from gainnet.selector.train import SelectorData, load_splits, train_predictor, train_selector
from gainnet.tables.synthetic import make_synthetic
from gainnet.utils import ROOT, load_config


@pytest.fixture(scope="module")
def setup():
    synthetic = load_config(ROOT / "configs" / "synthetic.yaml")
    train = make_synthetic({**synthetic, "n_images": 8})
    val = make_synthetic({**synthetic, "n_images": 4, "seed": 1})
    cfg = load_config(ROOT / "configs" / "selector.yaml")
    cfg["training"].update(batch_size=100, max_epochs=4, patience=4)
    return SelectorData(train, val, "cpu"), cfg


def random_capture(data, cfg):
    rng = np.random.default_rng(0)
    return np.mean([data.evaluator.capture(rng.random(len(data.evaluator.ids)),
                                           cfg["selection_budgets"], False) for _ in range(20)])


@pytest.mark.parametrize("kind", ["scalar", "semantic", "full"])
def test_selectors_train_and_beat_random(setup, kind):
    data, cfg = setup
    params = cfg["default"] if kind == "full" else {**cfg["default"], "alpha_contrast": 0}
    _, info, scores = train_selector(data, kind, params, cfg, seed=0)
    assert info["risk"] in cfg["risk_values"] and np.isfinite(scores).all()
    assert info["capture"] > random_capture(data, cfg)
    # the reported scores are those of the kept epoch
    assert data.evaluator.capture(scores, cfg["selection_budgets"], True) == pytest.approx(
        info["capture"])


def test_same_seed_gives_same_result(setup):
    data, cfg = setup
    a = train_selector(data, "full", cfg["default"], cfg, seed=1)[2]
    b = train_selector(data, "full", cfg["default"], cfg, seed=1)[2]
    assert np.allclose(a, b)


@pytest.mark.parametrize("target", ["gain", "coarse_error"])
def test_predictor_baselines(setup, target):
    data, cfg = setup
    torch.manual_seed(0)
    _, info, scores = train_predictor(data, target, {"learning_rate": 1e-3}, cfg, seed=0)
    assert info["capture"] > random_capture(data, cfg) and len(scores) == 400


def test_training_refuses_test_splits():
    with pytest.raises(PermissionError):
        load_splits("anywhere", "inria", ["test-seen"])
