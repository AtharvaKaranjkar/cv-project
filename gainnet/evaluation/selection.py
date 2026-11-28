"""Score a selection signal on a gain table at fixed per-image budgets (A1)."""
import numpy as np

from gainnet.budget.controller import fixed
from gainnet.sim.simulator import (gain_capture, select_top_k, simulate,
                                   within_image_spearman)


class Evaluator:
    """Caches the coarse-only and gain-oracle scores of one split (%).

    The metric ("building_iou" below) is building IoU, or mIoU when building_class is None.
    """

    def __init__(self, scalars, arrays, building_class: int = 1):
        self.scalars, self.arrays, self.building = scalars, arrays, building_class
        self.ids = scalars["image_id"].to_numpy()
        self.gain = scalars["gain"].to_numpy()
        self.tiles = int(scalars.groupby("image_id").size().iloc[0])
        self.coarse = self.score(np.zeros(len(scalars), dtype=bool))["building_iou"]
        self._oracle = {}

    def score(self, selected) -> dict:
        out = simulate(self.scalars, self.arrays, selected, building_class=self.building)
        out["building_iou"] = 100 * (out["miou"] if self.building is None
                                     else out["building_iou"])
        return out

    def select(self, scores, rho: float, utility: bool) -> np.ndarray:
        """Top round(rho * tiles) per image. A utility also skips values <= 0."""
        if utility:
            return fixed(self.ids, scores, rho)
        return select_top_k(self.ids, scores, int(np.floor(rho * self.tiles + 0.5)))

    def oracle(self, rho: float) -> float:
        if rho not in self._oracle:
            self._oracle[rho] = self.score(self.select(self.gain, rho, True))["building_iou"]
        return self._oracle[rho]

    def capture(self, scores, budgets, utility: bool) -> float:
        """Mean oracle-gain capture over the budgets (the selection criterion)."""
        return float(np.mean([gain_capture(
            self.score(self.select(scores, rho, utility))["building_iou"],
            self.coarse, self.oracle(rho)) for rho in budgets]))

    def rows(self, scores, budgets, utility: bool) -> list:
        spearman = within_image_spearman(self.ids, scores, self.gain)
        rows = []
        for rho in budgets:
            out = self.score(self.select(scores, rho, utility))
            rows.append({
                "rho": rho, "rho_realised": out["rho_realised"],
                "building_iou": out["building_iou"],
                "gain_capture": gain_capture(out["building_iou"], self.coarse, self.oracle(rho)),
                "spearman": spearman, "damage_rate": out["damage_rate"],
                "net_damaged_pct": out["net_damaged_pct"],
                "boundary_iou": 100 * out["boundary_iou"],
                "small_building_recall": out.get("small_building_recall", float("nan"))})
        return rows
