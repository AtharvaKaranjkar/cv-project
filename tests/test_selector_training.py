"""Selector and baseline training on a small synthetic gain table (CPU)."""
import numpy as np
import pytest
import torch

from gainnet.selector.heads import UtilityHeads, utility_loss
from gainnet.selector.ranker import pairwise_loss, rank_features, train_ranker
from gainnet.selector.train import (Selector, SelectorData, image_folds, load_splits, subset,
                                    train_predictor, train_selector)
from gainnet.tables.synthetic import make_synthetic
from gainnet.utils import ROOT, load_config


@pytest.fixture(scope="module")
def setup():
    synthetic = load_config(ROOT / "configs" / "synthetic.yaml")
    train = make_synthetic({**synthetic, "n_images": 8})
    val = make_synthetic({**synthetic, "n_images": 4, "seed": 1})
    cfg = load_config(ROOT / "configs" / "selector.yaml")
    cfg["training"].update(batch_size=100, max_epochs=4, patience=4)
    data = SelectorData(train, val, "cpu")
    assert data.magnitude_weight == pytest.approx(1 / np.var(train[0]["gain"], ddof=1), rel=1e-3)
    # These tests check the training loop, with the unscaled loss: with 1 / var(g) the
    # synthetic networks collapse their size outputs to zero (docs/deviations.md).
    data.magnitude_weight = 1.0
    return data, cfg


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


def test_model_agnostic_selector_ignores_decoder_features(setup):
    data, _ = setup
    torch.manual_seed(0)
    model = Selector("full", data.n_classes, use_features=False).eval()
    inputs = {k: v[:8] for k, v in data.val.items()}
    changed = {**inputs, "features": torch.randn_like(inputs["features"])}
    with torch.no_grad():
        a, b = model(inputs)["embedding"], model(changed)["embedding"]
    assert torch.equal(a, b)


def test_cross_validation_folds_keep_images_together():
    synthetic = load_config(ROOT / "configs" / "synthetic.yaml")
    scalars, arrays = make_synthetic({**synthetic, "n_images": 7})
    folds = image_folds(scalars, 3)
    per_image = scalars.assign(f=folds).groupby("image_id")["f"].nunique()
    assert (per_image == 1).all() and sorted(set(folds)) == [0, 1, 2]
    kept, kept_arrays = subset((scalars, arrays), folds != 0)
    assert len(kept) == len(kept_arrays["fix_map"]) == int((folds != 0).sum())


def test_magnitude_weight_scales_only_the_size_terms():
    torch.manual_seed(0)
    out = {k: torch.rand(20) for k in ("help_logit", "mu_plus", "damage_logit", "mu_minus")}
    gain = torch.linspace(-0.1, 0.1, 20)
    values = [utility_loss(out, gain, 2.0, magnitude_weight=w) for w in (0.0, 1.0, 11.0)]
    assert values[2] - values[0] == pytest.approx(11 * float(values[1] - values[0]), rel=1e-4)


def test_size_heads_start_at_the_mean_gain():
    heads = UtilityHeads()
    heads.start_sizes_at(0.03)
    out = heads(torch.randn(5, 128))
    assert torch.allclose(out["mu_plus"], torch.full((5,), 0.03), atol=1e-6)
    assert torch.allclose(out["mu_minus"], torch.full((5,), 0.03), atol=1e-6)


def test_pairwise_loss_prefers_the_right_order_within_an_image():
    gain = torch.tensor([[0.0, 0.1, 0.5], [0.5, 0.1, 0.0]])
    right = pairwise_loss(gain * 10, gain)
    assert right < pairwise_loss(-gain * 10, gain)
    # adding a constant per image changes nothing: images are never compared
    assert pairwise_loss(gain * 10 + torch.tensor([[7.0], [-3.0]]), gain) == pytest.approx(
        float(right), rel=1e-5)


@pytest.mark.parametrize("residual", [True, False])
def test_ranker_trains_and_beats_random(setup, residual):
    data, cfg = setup
    synthetic = load_config(ROOT / "configs" / "synthetic.yaml")
    train = make_synthetic({**synthetic, "n_images": 8})
    val = make_synthetic({**synthetic, "n_images": 4, "seed": 1})
    cfg = {**cfg, "training": {**cfg["training"], "max_epochs": 30, "patience": 30}}
    ranker, info, scores = train_ranker(train, val, residual, cfg, 0, "cpu")
    assert rank_features(*val, residual).shape[1] == (9 if residual else 6)
    assert info["capture"] > random_capture(data, cfg) and len(scores) == 400
    assert np.allclose(ranker.score(val), scores)
