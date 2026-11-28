"""The whole stage chain on tiny made-up images with tiny untrained SegFormers (CPU)."""
import json

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image
from transformers import SegformerConfig

from gainnet.data.images import resolve_ids, sample_region
from gainnet.evaluation.gates import gate0_decision, gate1_decision
from gainnet.evaluation.segment import validate_coarse, validate_refiner
from gainnet.models.segmenter import Segmenter
from gainnet.pipeline import Pipeline
from gainnet.tables.builder import building_counts
from gainnet.train.segmentation import context_dropout, lr_factor
from gainnet.utils import ROOT, load_config


def tiny():
    return {"pretrained": None, "config": SegformerConfig(
        hidden_sizes=[8, 16, 24, 32], decoder_hidden_size=256, depths=[1, 1, 1, 1],
        num_attention_heads=[1, 2, 3, 4])}


def test_gate_rules():
    assert gate0_decision({640: 25, 1024: 19, 1280: 10}) == {"chosen": 1024, "report_to_team": False}
    assert gate0_decision({640: 40, 1024: 30, 1280: 21})["chosen"] == 1280
    assert gate0_decision({640: 6, 1024: 5, 1280: 4}) == {"chosen": 640, "report_to_team": True}
    assert gate1_decision(1.0) == "Full plan"
    assert "emphasis" in gate1_decision(0.3) and "Re-frame" in gate1_decision(0.29)


def test_test_images_are_refused():
    splits = ROOT / "splits" / "inria.json"
    assert len(resolve_ids(["fold1", "fold2"], splits)) == 78
    for spec in ["test-seen", "test-unseen", {"ids": ["vienna1"]}]:
        with pytest.raises(PermissionError):
            resolve_ids(spec, splits)


def test_sample_region_matches_interpolation():
    maps = torch.rand(2, 8, 8)
    full = torch.nn.functional.interpolate(maps[None], size=(64, 64), mode="bilinear",
                                           align_corners=False)[0]
    assert torch.allclose(sample_region(maps, (16, 32, 48, 64), 64, 32),
                          full[:, 16:48, 32:64], atol=1e-5)


def test_context_starts_with_no_effect():
    torch.manual_seed(0)
    model = Segmenter(2, True, **tiny()).eval()
    x = torch.rand(1, 3, 96, 96)
    with torch.no_grad():
        a, features = model(x, torch.rand(1, 2, 24, 24))
        b, _ = model(x)
    assert torch.equal(a, b) and features.shape == (1, 256, 24, 24)


def test_schedule_and_context_dropout():
    assert lr_factor(0, 100, 10) == pytest.approx(0.1)
    assert lr_factor(10, 100, 10) == 1 and lr_factor(100, 100, 10) == 0
    context = torch.tensor([0.9, 0.1])[:, None, None].expand(2, 4, 4)
    assert torch.allclose(context_dropout(np.random.default_rng(0), context, 1.0, 0.05),
                          torch.full((2, 4, 4), 0.5))
    noisy = context_dropout(np.random.default_rng(0), context, 0.0, 0.05)
    assert torch.allclose(noisy.sum(0), torch.ones(4, 4))


def test_building_counts():
    label = np.zeros((40, 40), np.uint8)
    label[2:7, 2:7] = 1          # 25 px, inside tile 0
    label[18:23, 5:10] = 1       # crosses two tiles: not counted
    label[22:34, 22:34] = 1      # 144 px, inside tile 3
    boxes = [(r, c, r * 20, c * 20, (r + 1) * 20, (c + 1) * 20) for r in range(2) for c in range(2)]
    perfect = [label[b[2]:b[4], b[3]:b[5]] for b in boxes]
    nothing = [np.zeros((20, 20), np.uint8)] * 4
    total, found = building_counts(label, boxes, {"a": perfect, "b": nothing})
    assert total.tolist() == [[1, 0, 0, 0], [0] * 4, [0] * 4, [0, 1, 0, 0]]
    assert np.array_equal(found["a"], total) and not found["b"].any()


def test_pipeline_end_to_end(tmp_path):
    rng = np.random.default_rng(0)
    splits = {"fold1": ["austin11", "austin12"], "fold2": ["austin13", "austin14"],
              "val": ["austin1", "austin2"], "test-seen": ["austin6"]}
    (tmp_path / "splits").mkdir()
    (tmp_path / "splits" / "inria.json").write_text(json.dumps(splits))
    for folder in ("images", "gt"):
        (tmp_path / "data" / folder).mkdir(parents=True)
    for image_id in splits["fold1"] + splits["fold2"] + splits["val"]:
        mask = np.zeros((256, 256), np.uint8)
        for y, x in rng.integers(0, 230, (25, 2)):
            mask[y:y + 12, x:x + 12] = 255
        rgb = np.clip(rng.normal(80, 20, (256, 256, 3)) + mask[..., None] * 0.5, 0, 255)
        Image.fromarray(rgb.astype(np.uint8)).save(tmp_path / "data" / "images" / f"{image_id}.tif")
        Image.fromarray(mask).save(tmp_path / "data" / "gt" / f"{image_id}.tif")

    cfg = load_config(ROOT / "configs" / "pipeline_inria.yaml")
    cfg["data_dir"] = "data"
    cfg["geometry"] = {"image_size": 256, "tile_core": 64, "border": 16,
                       "thumbnail_long_side": 128}
    cfg["training"].update(batch_size=2, checkpoint_every=2, warmup_iterations=1)
    cfg["iterations"] = {"coarse": 3, "refiner": 3}
    cfg["gate0"] = {"sizes": [128, 160, 1280], "coarse_iterations": 2, "refiner_iterations": 2}
    cfg["pilot"] = {"thumbnail_long_side": 128, "iterations": 3, "checkpoint_every": 2,
                    "train": {"ids": ["austin11", "austin12"]},
                    "val": {"ids": ["austin1", "austin2"]}, "selector_steps": 3}
    cfg["tables"] = {"batch_size": 4, "temperature_pixels_per_image": 320}
    cfg["gate1"].update(random_draws=3)
    pipeline = Pipeline(cfg, root=tmp_path, model_args=tiny())

    pipeline.pilot()                 # includes the simulator test on real predictions
    pipeline.pilot()                 # rerun: finished work is skipped
    pipeline.gate0()
    assert "Gate 0" in (tmp_path / "docs" / "gates.md").read_text(encoding="utf-8")
    pipeline.segmenters()
    pipeline.gate1()
    assert "H(0.2)" in (tmp_path / "docs" / "gates.md").read_text(encoding="utf-8")
    runs = pd.read_csv(tmp_path / "results" / "runs.csv")
    assert (runs["status"] == "complete").all() and runs["run_id"].is_unique
    cfg["gate0"]["sizes"] = [128]
    assert len(pipeline.throughput(iterations=1)) == 2


def test_validation_keeps_model_modes_and_ignores_coarse_mode():
    """Regression: a coarse model left in train mode gave different refine-all results."""
    torch.manual_seed(0)
    coarse, refiner = Segmenter(2, False, **tiny()), Segmenter(2, True, **tiny())
    rng = np.random.default_rng(0)

    class Store:
        images = {"a": rng.integers(0, 256, (128, 128, 3), dtype=np.uint8)}
        labels = {"a": rng.integers(0, 2, (128, 128), dtype=np.uint8)}

        def thumbnail(self, image_id, long_side, device):
            x = torch.from_numpy(self.images[image_id]).permute(2, 0, 1).float() / 255
            return torch.nn.functional.interpolate(x[None], size=(64, 64), mode="bilinear")[0]

    geometry = {"image_size": 128, "tile_core": 64, "border": 16}
    seen = []
    handle = coarse.register_forward_pre_hook(lambda module, _: seen.append(module.training))
    coarse.train()
    refiner.eval()
    validate_refiner(refiner, Store(), ["a"], geometry, "cpu", coarse, 64)
    validate_coarse(coarse, Store(), ["a"], geometry, 64, "cpu")
    handle.remove()
    assert seen == [False, False]
    assert coarse.training and not refiner.training


def test_deepglobe_store_and_crops_without_a_building_class(tmp_path):
    from gainnet.data.images import STORES
    from gainnet.train.segmentation import RefinerData

    rgb = np.zeros((64, 64, 3), np.uint8)
    mask = np.zeros((64, 64, 3), np.uint8)
    mask[:32] = (0, 255, 255)        # urban
    mask[32:48] = (0, 0, 255)        # water
    Image.fromarray(rgb).save(tmp_path / "7_sat.jpg")
    Image.fromarray(mask).save(tmp_path / "7_mask.png")
    store = STORES["deepglobe"](tmp_path, ["7"])
    assert np.unique(store.labels["7"]).tolist() == [0, 4, 255]
    geometry = load_config(ROOT / "configs" / "datasets.yaml")["deepglobe"]
    geometry = {**geometry, "image_size": 64, "tile_core": 16, "border": 4}
    data = RefinerData(store, ["7"], geometry)
    assert not len(data.positives[0])
    cfg = {"batch_size": 2, "positive_fraction": 0.0, "colour_jitter": 0.0}
    images, labels, context = data.batch(np.random.default_rng(0), cfg)
    assert images.shape == (2, 3, 24, 24) and labels.shape == (2, 24, 24) and context is None
