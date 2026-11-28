import io
import math
import zipfile

import numpy as np
import pytest
import torch

from gainnet.data.stream_zip import extract_stream, inria_train_target
from gainnet.evaluation.statistics import holm, paired_bootstrap, practically_significant
from gainnet.selector.contrastive import (contrastive_loss, entropy_stratified_batches,
                                          gain_bin_edges, gain_bins)
from gainnet.selector.encoder import TileEncoder, map_loss, scalar_dim
from gainnet.signals.baselines import (cross_scale_disagreement, edge_density, fit_temperature,
                                       high_frequency_energy, tile_statistics)


@pytest.mark.parametrize("classes", [2, 6])
@pytest.mark.parametrize("use_detail", [True, False])
def test_encoder_shapes_and_size(classes, use_detail):
    torch.manual_seed(0)
    model = TileEncoder(classes, use_detail=use_detail)
    assert sum(p.numel() for p in model.parameters()) < 500_000
    out = model(torch.randn(4, 256, 4, 4), torch.rand(4, classes + 1, 16, 16),
                torch.rand(4, scalar_dim(classes)), torch.rand(4, 2, 16, 16), torch.rand(4, 8))
    assert out["embedding"].shape == (4, 128) and out["map_logits"].shape == (4, 2, 16, 16)
    assert torch.allclose(out["projection"].norm(dim=1), torch.ones(4))
    loss = map_loss(out["map_logits"], torch.full((4, 16, 16), 0.7), torch.zeros(4, 16, 16))
    loss.backward()
    assert torch.isfinite(loss)


def test_contrastive_loss():
    bins = torch.tensor([0, 0, 1, 1])
    entropy = torch.tensor([0.1, 0.1, 0.11, 0.9])
    good = torch.tensor([[1.0, 0], [1, 0], [0, 1], [0, 1]])
    bad = torch.tensor([[1.0, 0], [0, 1], [1, 0], [0, 1]])
    assert contrastive_loss(good, bins, entropy) < contrastive_loss(bad, bins, entropy)
    # weighting the near-entropy negative more raises the loss
    assert contrastive_loss(bad, bins, entropy, gamma=4) > contrastive_loss(bad, bins, entropy)
    assert contrastive_loss(good, torch.arange(4), entropy) == 0


def test_bins_and_stratified_batches():
    gain = np.concatenate([np.full(7, -0.2), [-0.001, 0.0, 0.001],
                           np.linspace(0.01, 1, 300)])
    edges = gain_bin_edges(gain)
    assert np.bincount(gain_bins(gain, edges)).tolist() == [7, 3, 100, 100, 100]
    gain = np.linspace(0, 1, 1000)
    entropy = np.random.default_rng(0).random(1000)
    batch = next(entropy_stratified_batches(entropy, 50, 1, seed=1))
    deciles = np.searchsorted(np.quantile(entropy, np.arange(1, 10) / 10), entropy[batch])
    assert np.bincount(deciles, minlength=10).tolist() == [5] * 10


def test_baseline_signals():
    uniform = torch.full((2, 8, 8), 0.5)
    s = tile_statistics(uniform)
    assert s["entropy_mean"] == pytest.approx(1.0) and s["margin_mean"] == pytest.approx(1.0)
    halves = torch.zeros(4, 4, dtype=torch.long)
    halves[:, 2:] = 1
    assert edge_density(halves) == 0.5
    assert cross_scale_disagreement(halves, torch.zeros_like(halves)) == 0.5
    assert high_frequency_energy(torch.full((8, 8), 0.3)) == pytest.approx(0, abs=1e-12)

    torch.manual_seed(0)
    logits = torch.randn(20000, 3)
    labels = torch.distributions.Categorical(logits=logits).sample()
    assert fit_temperature(logits * 3, labels) == pytest.approx(3.0, rel=0.1)
    assert math.isfinite(fit_temperature(logits, labels))


def test_bootstrap_and_holm():
    rng = np.random.default_rng(0)
    tp = rng.integers(50, 80, 30)
    base = np.stack([[[900, 20], [100 - t, t]] for t in tp])
    better = base + np.array([[0, 0], [-10, 10]])
    r = paired_bootstrap(better, base, class_index=1, n_resamples=2000)
    assert r["ci_low"] > 0 and r["p_value"] < 0.01 and practically_significant(r)
    same = paired_bootstrap(base, base, class_index=1, n_resamples=200)
    assert same["mean_difference"] == 0 and same["p_value"] == 1
    assert holm([0.01, 0.04, 0.03]).tolist() == pytest.approx([0.03, 0.06, 0.06])


class _Unseekable(io.RawIOBase):
    def __init__(self):
        self.data = bytearray()

    def writable(self):
        return True

    def write(self, b):
        self.data += bytes(b)
        return len(b)


def _archive(streamed, method, zip64=False):
    rng = np.random.default_rng(0)
    members = {"NEWDATA/AerialImageDataset/train/images/austin1.tif": rng.bytes(3_000_000),
               "NEWDATA/AerialImageDataset/train/gt/austin1.tif": b"\x00" * 100_000,
               "NEWDATA/AerialImageDataset/test/images/bellingham1.tif": rng.bytes(1000),
               "../../train/images/.tif": b"bad"}
    sink = _Unseekable() if streamed else io.BytesIO()
    with zipfile.ZipFile(sink, "w", method) as z:
        for name, data in members.items():
            with z.open(name, "w", force_zip64=zip64) as f:
                f.write(data)
    return bytes(sink.data) if streamed else sink.getvalue(), members


@pytest.mark.parametrize("streamed,method,zip64", [
    (False, zipfile.ZIP_STORED, False), (False, zipfile.ZIP_DEFLATED, False),
    (True, zipfile.ZIP_DEFLATED, False), (False, zipfile.ZIP_DEFLATED, True),
    (True, zipfile.ZIP_DEFLATED, True)])
def test_stream_zip_extracts_only_training_files(tmp_path, streamed, method, zip64):
    data, members = _archive(streamed, method, zip64)
    written = extract_stream(io.BytesIO(data), inria_train_target(tmp_path))
    assert sorted(p.relative_to(tmp_path).as_posix() for p in written) == [
        "gt/austin1.tif", "images/austin1.tif"]
    assert (tmp_path / "images" / "austin1.tif").read_bytes() == members[
        "NEWDATA/AerialImageDataset/train/images/austin1.tif"]


def test_stream_zip_rejects_damage(tmp_path):
    data, _ = _archive(False, zipfile.ZIP_STORED)
    broken = bytearray(data)
    broken[1000] ^= 1
    with pytest.raises(ValueError):
        extract_stream(io.BytesIO(bytes(broken)), inria_train_target(tmp_path))
    assert not (tmp_path / "images" / "austin1.tif").exists()
    with pytest.raises(EOFError):
        extract_stream(io.BytesIO(data[:5000]), inria_train_target(tmp_path))
