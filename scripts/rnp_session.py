"""The loaded models and per-image state shared by the Gate 4 runs and timing."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import rnp
import second_freeze as sf
from gainnet.data.images import STORES
from gainnet.pipeline import _LazyStore
from gainnet.train.runs import checkpoint_dir, load_segmenter
from gainnet.utils import ROOT


class Session:
    def __init__(self):
        _, self.geometry, _ = sf.settings()
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.base = load_segmenter(checkpoint_dir(sf.BASE_RUN), self.geometry, False, self.device)
        self.refiner = load_segmenter(checkpoint_dir(sf.REFINER_RUN), self.geometry, False,
                                      self.device)
        self.boxes = rnp.boxes_of(self.geometry)
        self.store = _LazyStore(ROOT / "data" / "inria", STORES["inria"])
        self.decoder_gflops = None

    def load(self, image_id):
        """Base map, cached encoder maps and the refiner output of every tile of one image."""
        image, label = self.store.images[image_id], self.store.labels[image_id]
        hidden = rnp.encode(self.base, self.store.thumbnail(image_id, sf.BASE_SIDE, self.device))
        with torch.no_grad():
            logits = rnp.decode(self.base, hidden)
        if self.decoder_gflops is None:
            self.decoder_gflops = rnp.decoder_gflops(self.base, hidden)
        refined = rnp.refine(self.refiner, image, self.boxes, range(len(self.boxes)),
                             self.geometry, self.device)
        return SimpleNamespace(
            image_id=image_id, hidden=hidden, logits=logits, refined=refined,
            base_pred=rnp.tile_predictions(logits, self.boxes, self.geometry),
            label=rnp.label_tiles(label, self.boxes, self.device))

    def verify_refiner(self, item, table, number):
        """Base and refiner maps must reproduce the per-tile records used for selection."""
        arrays = table[1]
        rows = slice(number * len(self.boxes), (number + 1) * len(self.boxes))
        every = rnp.compose(item.base_pred, item.refined, range(len(self.boxes)))
        for key, pred in (("confusion_coarse", item.base_pred), ("confusion_refined", every)):
            got = rnp.confusion_tiles(pred, item.label, 2).cpu().numpy()
            wrong = np.abs(got - arrays[key][rows]).sum()
            if wrong > 1e-5 * got.sum():
                raise AssertionError(f"{item.image_id} {key}: {wrong} pixels differ")

    def score(self, item, final, selected) -> dict:
        matrix = rnp.confusion_tiles(final, item.label, 2).sum(0).cpu().numpy().reshape(-1)
        return {**dict(zip(["c00", "c01", "c10", "c11"], (int(v) for v in matrix))),
                **rnp.damage_counts(item.base_pred, final, item.label, selected)}
