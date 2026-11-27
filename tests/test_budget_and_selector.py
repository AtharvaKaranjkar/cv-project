import itertools

import numpy as np
import pytest
import torch

from gainnet.budget import controller as c4
from gainnet.selector.heads import UtilityHeads, damage_pos_weight, utility, utility_loss
from gainnet.sim.simulator import select_top_k, simulate
from gainnet.tables.schema import load_table, save_table
from gainnet.tables.synthetic import make_synthetic
from gainnet.utils import ROOT, load_config

IDS = np.repeat(np.arange(200), 100)


def test_controller_stays_on_budget():
    rng = np.random.default_rng(0)
    u = rng.random(len(IDS)) * np.repeat(rng.uniform(0.2, 2.0, 200), 100)
    ctl = c4.BudgetController(0.2, initial_mean_gain=0.5)
    selected = c4.stream(IDS, u, ctl)
    per_image = selected.reshape(200, 100).sum(1)
    assert abs(selected.mean() - 0.2) < 0.02
    assert per_image.max() <= 60 and per_image.std() > 1


def test_never_refines_non_positive_utility():
    u = -np.ones(len(IDS))
    assert not c4.stream(IDS, u, c4.BudgetController(0.2, 0.1)).any()
    assert not c4.fixed(IDS, u, 0.2).any()
    assert not c4.global_top_k(u, 0.2).any()
    assert not c4.oracle_allocation(IDS[:300], u[:300], u[:300], 0.2).any()


def test_fixed_global_and_threshold():
    u = np.random.default_rng(1).random(len(IDS))
    assert c4.fixed(IDS, u, 0.1).sum() == 2000
    assert c4.global_top_k(u, 0.1).sum() == 2000
    assert c4.threshold(u, c4.threshold_from_validation(u, 0.1)).mean() == pytest.approx(0.1, abs=1e-3)


def test_oracle_allocation_is_optimal_against_brute_force():
    rng = np.random.default_rng(2)
    ids = np.repeat(np.arange(3), 4)
    for _ in range(50):
        u, gain = rng.random(12), rng.normal(size=12)
        best = 0.0
        for counts in itertools.product(range(5), repeat=3):
            if sum(counts) <= 6:
                chosen = select_top_k(ids, u, dict(enumerate(counts)))
                best = max(best, gain[chosen].sum())
        chosen = c4.oracle_allocation(ids, u, gain, 0.5)
        assert chosen.sum() <= 6 and gain[chosen].sum() == pytest.approx(best)


def test_utility_formula_and_learning():
    out = {"help_logit": torch.zeros(1), "mu_plus": torch.tensor([0.4]),
           "damage_logit": torch.zeros(1), "mu_minus": torch.tensor([0.2])}
    assert utility(out, 2.0).item() == pytest.approx(0.5 * 0.4 - 2 * 0.5 * 0.2)

    torch.manual_seed(0)
    x = torch.randn(512, 8)
    gain = 0.05 * x[:, 0]
    heads = UtilityHeads(8)
    optimiser = torch.optim.Adam(heads.parameters(), lr=0.05)
    weight = damage_pos_weight(gain)
    for _ in range(1000):      # mu starts near 0.7, far above the gain scale
        optimiser.zero_grad()
        utility_loss(heads(x), gain, weight).backward()
        optimiser.step()
    ranked = utility(heads(x), 1.0).argsort(descending=True)
    assert gain[ranked[:50]].mean() > 0.03


def test_synthetic_table(tmp_path):
    cfg = load_config(ROOT / "configs" / "synthetic.yaml")
    cfg["n_images"] = 5
    scalars, arrays = make_synthetic(cfg)
    save_table(tmp_path, "synthetic", "train", scalars, arrays, 2)
    loaded, _ = load_table(tmp_path, "synthetic", "train")
    assert len(loaded) == 500
    assert 0.07 < loaded["damage"].mean() < 0.13

    pixels = cfg["tile_core"] ** 2
    weights = np.array(cfg["class_weights"])
    errors = {}
    for key in ("coarse", "refined"):
        m = arrays[f"confusion_{key}"]
        assert (m >= 0).all() and (m.sum((1, 2)) == pixels).all()
        errors[key] = (m[:, 0, 1] * weights[0] + m[:, 1, 0] * weights[1]) / pixels
    assert np.allclose(errors["coarse"] - errors["refined"], scalars["gain"])

    nothing = simulate(scalars, arrays, np.zeros(500, bool), building_class=1)
    oracle = simulate(scalars, arrays, select_top_k(scalars["image_id"], scalars["gain"], 20,
                                                    require_positive=True), building_class=1)
    assert oracle["building_iou"] > nothing["building_iou"]
