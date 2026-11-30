"""The fitted A4 controller of SB-CF for a stream of images (no gain tables needed)."""
import numpy as np

from gainnet.budget.controller import BudgetController
from gainnet.budget.image_head import image_inputs


class Allocator:
    """state: the file written by scripts/export_demo_state.py; rho: tile budget."""

    def __init__(self, state, rho: float):
        with np.load(state) as data:
            self.s = {k: data[k] for k in data.files}
        self.controller = BudgetController(rho, float(self.s["head_start"]),
                                           float(self.s["eta"]), float(self.s["k_max_fraction"]))

    def utilities(self, q90, pooled):
        """(ranking key per tile, estimated gain of the image)."""
        s, q90 = self.s, np.asarray(q90, dtype=float)
        estimate = np.interp(q90, s["iso_x"], s["iso_y"])
        z = np.clip((q90 - s["score_mean"]) / s["score_std"], -30, 30)
        key = np.where(estimate > 0, 1 / (1 + np.exp(-z)), 0.0)
        x = image_inputs(np.asarray(pooled)[None], np.zeros(len(q90)), q90, s["edges"])
        head = (x - s["head_mean"]) / s["head_std"] @ s["head_weights"] + s["head_y_mean"]
        return key, float(max(head[0], 0))

    def choose(self, q90, pooled) -> list:
        """Tile indices to refine for the next image of the stream."""
        key, estimate = self.utilities(q90, pooled)
        return [int(i) for i in self.controller.step(key, estimate)]
