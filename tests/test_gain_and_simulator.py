import numpy as np
import pandas as pd
import pytest

from gainnet.data.tiling import tile_boxes
from gainnet.sim.simulator import (gain_capture, iou_per_class, select_top_k, simulate,
                                   within_image_spearman)
from gainnet.tables.gain import boundary_mask, class_weights, confusion, tile_targets


def random_split(n_images=3, size=64, core=16, n_classes=3, seed=0):
    rng = np.random.default_rng(seed)
    weights = np.ones(n_classes)
    rows, matrices, full = [], {k: [] for k in "c r cb rb".split()}, []
    for i in range(n_images):
        label = rng.integers(0, n_classes, (size, size)).astype(np.uint8)
        label[:4, :4] = 255
        coarse = rng.integers(0, n_classes, (size, size))
        refined = np.where(rng.random((size, size)) < 0.5, np.where(label == 255, 0, label), coarse)
        edge = boundary_mask(label)
        full.append((label, coarse, refined))
        for _, _, y0, x0, y1, x1 in tile_boxes(size, core):
            s = (slice(y0, y1), slice(x0, x1))
            matrices["c"].append(confusion(label[s], coarse[s], n_classes))
            matrices["r"].append(confusion(label[s], refined[s], n_classes))
            matrices["cb"].append(confusion(label[s], coarse[s], n_classes, edge[s]))
            matrices["rb"].append(confusion(label[s], refined[s], n_classes, edge[s]))
            t = tile_targets(label[s], coarse[s], refined[s], weights)
            rows.append({"image_id": f"i{i}", "gain": t["gain"], "valid_pixels": t["valid_pixels"]})
    arrays = {"confusion_coarse": np.stack(matrices["c"]),
              "confusion_refined": np.stack(matrices["r"]),
              "confusion_coarse_boundary": np.stack(matrices["cb"]),
              "confusion_refined_boundary": np.stack(matrices["rb"])}
    return pd.DataFrame(rows), arrays, full


@pytest.mark.parametrize("refine_all", [False, True])
def test_simulator_matches_full_image_results(refine_all):
    """PLAN.md Section 8.2: none / all tiles must equal full-image evaluation."""
    scalars, arrays, full = random_split()
    result = simulate(scalars, arrays, np.full(len(scalars), refine_all))
    expected = sum(confusion(l, r if refine_all else c, 3) for l, c, r in full)
    assert np.allclose(100 * result["iou_per_class"], 100 * iou_per_class(expected), atol=0.01)
    edge = sum(confusion(l, r if refine_all else c, 3, boundary_mask(l)) for l, c, r in full)
    assert result["boundary_iou"] == pytest.approx(np.nanmean(iou_per_class(edge)))
    assert result["rho_realised"] == float(refine_all)


def test_gain_matches_hand_computation():
    label = np.array([[0, 0], [1, 255]], dtype=np.uint8)
    coarse = np.array([[1, 0], [0, 0]])
    refined = np.array([[0, 1], [1, 1]])
    t = tile_targets(label, coarse, refined, weights=[0.5, 1.5], cell_grid=1)
    assert t["valid_pixels"] == 3
    assert t["gain"] == pytest.approx((0.5 + 1.5 - 0.5) / 3)
    assert t["help"] and not t["damage"]
    assert t["fix_map"][0, 0] - t["break_map"][0, 0] == pytest.approx(t["gain"])


def test_class_weights():
    w = class_weights([900, 100])
    assert w.mean() == pytest.approx(1.0) and w[1] / w[0] == pytest.approx(3.0)


def test_boundary_mask_width():
    label = np.zeros((1, 20), dtype=np.uint8)
    label[0, 10:] = 1
    assert np.flatnonzero(boundary_mask(label)[0]).tolist() == list(range(6, 14))
    assert not boundary_mask(np.zeros((5, 5), dtype=np.uint8)).any()


def test_selection_and_metrics():
    ids = ["a"] * 4 + ["b"] * 4
    scores = np.array([4, 3, 2, 1, -1, -2, 5, -3.0])
    assert np.flatnonzero(select_top_k(ids, scores, 2)).tolist() == [0, 1, 4, 6]
    assert np.flatnonzero(select_top_k(ids, scores, 2, require_positive=True)).tolist() == [0, 1, 6]
    assert gain_capture(0.6, 0.5, 0.7) == pytest.approx(0.5)
    assert within_image_spearman(ids, scores, scores) == pytest.approx(1.0)


def test_damage_costs_and_small_buildings():
    scalars = pd.DataFrame({"image_id": ["a", "a"], "gain": [0.1, -0.2], "valid_pixels": [100, 100]})
    m = np.tile(np.eye(2, dtype=int), (2, 1, 1))
    arrays = {k: m for k in ["confusion_coarse", "confusion_refined",
                             "confusion_coarse_boundary", "confusion_refined_boundary"]}
    arrays["buildings_total"] = np.array([[2, 2, 0, 0], [0, 0, 5, 0]])
    arrays["buildings_coarse"] = np.array([[0, 1, 0, 0], [0, 0, 1, 0]])
    arrays["buildings_refined"] = np.array([[2, 1, 0, 0], [0, 0, 5, 0]])
    r = simulate(scalars, arrays, [True, True], building_class=1,
                 costs={"coarse": 10, "signal": 1, "refine": 3})
    assert r["damage_rate"] == 0.5 and r["damaged_weighted_pixels"] == pytest.approx(20)
    assert r["small_building_recall"] == 0.75 and r["gflops_per_image"] == 17
