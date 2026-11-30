"""RnP unit tests (tiny untrained SegFormer on CPU; the real 2x model if present)."""
import hashlib
import sys

import numpy as np
import pytest
import torch
from transformers import SegformerConfig

from gainnet.models.segmenter import Segmenter
from gainnet.utils import ROOT

sys.path.insert(0, str(ROOT / "src"))
import rnp  # noqa: E402

GEOMETRY = {"image_size": 256, "tile_core": 64, "border": 8, "classes": ["a", "b"]}
CONFIG = {"S": 3, "lr": 1e-2, "tau": 0.0, "beta": 0.1, "params": "decoder"}
SELECTED = [1, 6, 11]


def tiny(seed):
    torch.manual_seed(seed)
    config = SegformerConfig(hidden_sizes=[8, 16, 24, 32], decoder_hidden_size=32,
                             depths=[1, 1, 1, 1], num_attention_heads=[1, 2, 3, 4])
    return Segmenter(2, False, pretrained=None, config=config).eval()


@pytest.fixture(scope="module")
def scene():
    model, refiner = tiny(0), tiny(1)
    rng = np.random.default_rng(0)
    image = rng.integers(0, 255, (256, 256, 3), dtype=np.uint8)
    thumbnail = torch.from_numpy(image).permute(2, 0, 1).float() / 255
    hidden = rnp.encode(model, thumbnail)
    boxes = rnp.boxes_of(GEOMETRY)
    logits = rnp.decode(model, hidden).detach()
    base = rnp.tile_predictions(logits, boxes, GEOMETRY)
    refined = rnp.refine(refiner, image, boxes, range(len(boxes)), GEOMETRY, "cpu")
    return model, hidden, logits, base, refined, boxes


def checksum(model):
    h = hashlib.sha256()
    for key, value in sorted(model.state_dict().items()):
        h.update(key.encode())
        h.update(value.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def run(scene, mode="rnp", **changes):
    model, hidden, logits, base, refined, boxes = scene
    return rnp.propagate(model, hidden, logits, base, refined, SELECTED, boxes, GEOMETRY,
                         {**CONFIG, **changes}, seed=0, mode=mode)


def sbcf(scene):
    return rnp.compose(scene[3], scene[4], SELECTED)


def test_zero_steps_equals_sbcf(scene):
    assert torch.equal(run(scene, S=0), sbcf(scene))
    assert torch.equal(run(scene, mode="tent", S=0), sbcf(scene))


def test_frozen_decoder_path_is_exact(scene):
    """The adaptation machinery itself changes nothing: lr 0 and a 0-step snapshot."""
    model, hidden, logits = scene[:3]
    out = rnp.adapt(model, hidden, rnp.entropy_objective, "decoder", 0.0, [0, 2], seed=0)
    assert torch.equal(out[0], logits) and torch.equal(out[2], logits)
    assert torch.equal(run(scene, lr=0.0), sbcf(scene))


@pytest.mark.parametrize("params", ["classifier", "decoder"])
@pytest.mark.parametrize("mode", ["rnp", "tent"])
def test_decoder_restored_after_each_image(scene, params, mode):
    model = scene[0]
    before = checksum(model)
    run(scene, mode=mode, params=params)
    assert checksum(model) == before
    assert torch.equal(rnp.decode(model, scene[1]).detach(), scene[2])


def test_adaptation_really_changes_the_logits_and_restores_after_error(scene):
    model, hidden, logits = scene[:3]
    before = checksum(model)
    out = rnp.adapt(model, hidden, rnp.entropy_objective, "classifier", 1e-1, [3], seed=0)
    assert not torch.equal(out[3], logits)
    assert checksum(model) == before

    def broken(*_):
        broken.calls += 1
        if broken.calls > 1:
            raise RuntimeError("stop")
        return rnp.entropy_objective(*_)

    broken.calls = 0
    with pytest.raises(RuntimeError):
        rnp.adapt(model, hidden, broken, "decoder", 1e-1, [3], seed=0)
    assert checksum(model) == before


def test_refined_cores_are_never_overwritten(scene):
    refined = scene[4]
    for mode in ("rnp", "tent"):
        final = run(scene, mode=mode, S=20, lr=0.1)
        for i in SELECTED:
            assert torch.equal(final[i], refined[i].argmax(0).to(torch.uint8))
    # even when the adapted map is the opposite class everywhere
    flipped = 1 - sbcf(scene)
    final = rnp.compose(flipped, refined, SELECTED)
    for i in range(len(final)):
        want = refined[i].argmax(0).to(torch.uint8) if i in SELECTED else flipped[i]
        assert torch.equal(final[i], want)


def test_adapted_parameter_sets(scene):
    model = scene[0]
    assert len(rnp.adapted_parameters(model, "classifier")) == 2
    assert len(rnp.adapted_parameters(model, "decoder")) > 2


def test_target_grid_covers_only_refined_cells(scene):
    refined, boxes = scene[4], scene[5]
    target, coverage = rnp.grid_target(refined, [0], boxes, 256, (32, 32))
    assert torch.all(coverage[:8, :8] == 1) and coverage.sum() == 64
    assert torch.allclose(target[:, :8, :8].sum(0), torch.ones(8, 8), atol=1e-5)


def test_cost_rule():
    assert rnp.adaptation_gflops(10.0, 0) == 0
    assert rnp.adaptation_gflops(10.0, 5) == 160.0


@pytest.mark.skipif(not (torch.cuda.is_available()
                         and (ROOT / "checkpoints" / "inria_dense2x_coarse" / "best.pt").exists()),
                    reason="needs the GPU and the 2x checkpoint")
def test_real_model_zero_lr_and_restore():
    from gainnet.train.runs import checkpoint_dir, dataset_config, load_segmenter

    geometry = dataset_config({"dataset": "inria"})
    model = load_segmenter(checkpoint_dir("inria_dense2x_coarse"), geometry, False, "cuda")
    torch.manual_seed(0)
    hidden = rnp.encode(model, torch.rand(3, 2048, 2048, device="cuda"))
    logits = rnp.decode(model, hidden).detach()
    before = checksum(model)
    for params in ("classifier", "decoder"):
        out = rnp.adapt(model, hidden, rnp.entropy_objective, params, 0.0, [2], seed=0)
        assert torch.equal(out[2], logits)
        rnp.adapt(model, hidden, rnp.entropy_objective, params, 1e-3, [2], seed=0)
        assert checksum(model) == before
        assert torch.equal(rnp.decode(model, hidden).detach(), logits)
