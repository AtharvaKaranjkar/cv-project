import numpy as np
import pytest
import torch

from gainnet.cues.residual import residual, tile_descriptors
from gainnet.data.labels import decode_deepglobe, decode_inria
from gainnet.data.splits import assert_disjoint, deepglobe_splits, inria_splits
from gainnet.data.thumbnail import downsample
from gainnet.data.tiling import crop_with_border, tile_boxes
from gainnet.utils import ROOT, load_config, log_run

CFG = load_config(ROOT / "configs" / "datasets.yaml")


@pytest.mark.parametrize("name,count,crop", [("inria", 100, 640), ("deepglobe", 81, 384)])
def test_tile_grid_matches_plan(name, count, crop):
    d = CFG[name]
    boxes = tile_boxes(d["image_size"], d["tile_core"])
    assert len(boxes) == count
    assert d["tile_core"] + 2 * d["border"] == crop
    assert sum((b[4] - b[2]) * (b[5] - b[3]) for b in boxes) == d["image_size"] ** 2


def test_crop_padding():
    a = np.arange(16).reshape(4, 4)
    box = (0, 0, 0, 0, 2, 2)
    edge = crop_with_border(a, box, 1)
    assert edge.shape == (4, 4) and edge[0, 0] == a[0, 0]
    assert np.array_equal(edge[1:, 1:], a[:3, :3])
    filled = crop_with_border(a, box, 1, fill=255)
    assert (filled[0] == 255).all() and (filled[:, 0] == 255).all()


def test_split_sizes_and_no_overlap():
    inria = inria_splits(CFG["inria"])
    assert {k: len(v) for k, v in inria.items()} == {
        "val": 15, "test-seen": 15, "fold1": 39, "fold2": 39, "test-unseen": 72}
    assert_disjoint(inria)
    assert sum(map(len, inria.values())) == 180

    d = CFG["deepglobe"]
    a = deepglobe_splits(range(803), d["split_sizes"], 0)
    assert a == deepglobe_splits(reversed(range(803)), d["split_sizes"], 0)
    assert {k: len(v) for k, v in a.items()} == d["split_sizes"]
    assert_disjoint(a)
    with pytest.raises(AssertionError):
        assert_disjoint({"a": ["x"], "b": ["x"]})


def test_label_decoding():
    labels, corrected = decode_inria(np.array([[0, 255], [254, 1]], dtype=np.uint8))
    assert labels.tolist() == [[0, 1], [1, 0]] and corrected == 2
    d = CFG["deepglobe"]
    rgb = np.array([[[0, 255, 255], [0, 0, 0], [250, 250, 4]]], dtype=np.uint8)
    labels, corrected = decode_deepglobe(rgb, d["colours"], d["unknown_colour"])
    assert labels.tolist() == [[0, 255, 1]] and corrected == 1


def test_residual_is_zero_without_lost_detail():
    flat = torch.full((3, 64, 64), 0.4)
    assert residual(flat, downsample(flat, 16)).abs().max() < 1e-5


def test_coherence_separates_edges_from_texture():
    torch.manual_seed(0)
    boxes = [(0, 0, 0, 0, 64, 64)]
    stripes = torch.zeros(64, 64)
    stripes[:, ::4] = 1.0
    noise = torch.rand(64, 64) - 0.5
    e_s, c_s, h_s = tile_descriptors(stripes - stripes.mean(), boxes)
    _, c_n, h_n = tile_descriptors(noise, boxes)
    assert e_s.shape == (1, 16, 16) and h_s.shape == (1, 8)
    assert c_s.mean() > 0.9 and c_n.mean() < 0.6
    assert h_s[0].argmax() == 0          # vertical lines: horizontal gradient
    assert h_s[0, 0] > 0.9 and h_n[0].max() < 0.25


def test_adaptive_cells_for_inria_tile():
    e, c, _ = tile_descriptors(torch.rand(500, 500) - 0.5, [(0, 0, 0, 0, 500, 500)])
    assert e.shape == c.shape == (1, 16, 16)
    assert torch.isfinite(e).all() and torch.isfinite(c).all()


def test_run_log(tmp_path):
    path = tmp_path / "runs.csv"
    log_run(path, run_id="a", status="ok", git_commit="x")
    log_run(path, run_id="b", status="ok", git_commit="x")
    assert len(path.read_text().splitlines()) == 3
    with pytest.raises(KeyError):
        log_run(path, typo="x")
