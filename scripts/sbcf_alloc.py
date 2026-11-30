"""SB-CF tile scores, allocation and cost curves (docs/gates.md, Gate 3).

Second freeze, designed after the first test run. Reading a test table needs
`allow_test=True`; nothing here does that on its own.
"""
from types import SimpleNamespace

import numpy as np
import pandas as pd

import prefreeze as pf
from gainnet.budget.matched import interpolate
from gainnet.data.images import resolve_ids
from gainnet.evaluation.selection import Evaluator
from gainnet.evaluation.statistics import iou_metric
from gainnet.selector.train import image_folds, subset
from gainnet.tables.schema import load_table
from gainnet.utils import ROOT, load_config

TABLES = ROOT / "gain_tables" / "sbcf"
OUT = ROOT / "results" / "second_freeze"
BASE, THUMB, TILE = 375.624, 43.977, 13.2171776
TILES = 100
SCORES = {"a": "cross-scale disagreement", "b": "2x entropy q90", "c": "mean rank of a and b"}
EXTRA = {"a": THUMB, "b": 0.0, "c": THUMB}
ALLOCATIONS = ["A2 threshold", "A4 controller, image head", "A7 self-adjusting threshold"]
TARGETS = np.round(np.arange(0, 1.0001, 0.02), 2)
A7_MULTIPLIER = 0.5
DENSE = {"coarse1024": 43.977, "dense2x": 375.624, "full": 1321.71776, "dense3x": 1594.1}
COST_GRID = BASE + THUMB + 0.02 * TILES * TILE * np.arange(0, 51)
COST_GRID = COST_GRID[(COST_GRID >= 450) & (COST_GRID <= 1300)]
CHOICE_COSTS = BASE + THUMB + np.array([10, 20, 30]) * TILE


def ids_of(split, allow_test=False):
    return resolve_ids(split, ROOT / "splits" / "inria.json", allow_test=allow_test)


def table_of(split, allow_test=False):
    if split.startswith("test") and not allow_test:
        raise PermissionError("test tables are read only after the second freeze")
    scalars, arrays = load_table(TABLES, "inria", split)
    ids = ids_of(split, allow_test)
    if list(dict.fromkeys(scalars.image_id)) != ids:
        raise AssertionError(f"{split}: unexpected image order")
    folder = TABLES / "shards" / f"inria_{split}"
    pooled = np.stack([np.load(folder / f"image_{i}.npy") for i in ids])
    return (scalars, arrays), pooled


def cdf(fit, x):
    """Empirical CDF over the fitting tiles; ties share the average rank."""
    fit = np.sort(np.asarray(fit, dtype=float))
    x = np.asarray(x, dtype=float)
    return (np.searchsorted(fit, x, "left") + np.searchsorted(fit, x, "right")) / (2 * len(fit))


def score_values(score, table, fit):
    """The tile score of `table`; rank normalisation uses the fitting tiles `fit`."""
    scalars, fitting = table[0], fit[0]
    if score == "a":
        return scalars["cross_scale"].to_numpy(float)
    if score == "b":
        return scalars["entropy_q90"].to_numpy(float)
    return 0.5 * (cdf(fitting.cross_scale, scalars.cross_scale)
                  + cdf(fitting.entropy_q90, scalars.entropy_q90))


def with_score(table, values):
    return table[0].assign(sbcf_score=values), table[1]


def allocator(score, table, pooled, fit, fit_pooled, calibration=None, calibration_pooled=None):
    """pf.Allocator on the SB-CF score. fit: isotonic, A4 head, CDFs (and A7's sd).
    calibration: thresholds, tau0 and running-mean start (default: the fitting tiles)."""
    ctx = SimpleNamespace(budget=load_config(ROOT / "configs" / "budget.yaml"),
                          chosen=lambda: {"column": "sbcf_score"})
    scored = with_score(table, score_values(score, table, fit))
    fitted = with_score(fit, score_values(score, fit, fit))
    cal = None
    if calibration is not None:
        cal = (with_score(calibration, score_values(score, calibration, fit)), calibration_pooled)
    sd = float(fitted[0]["sbcf_score"].std())
    return pf.Allocator(ctx, scored, fitted, pooled, fit_pooled, sd, A7_MULTIPLIER, cal)


class Splits:
    """Tables and, per scored split, [(tile mask, allocator)] for a score.

    "val": fitted on fold-2. "cv": 3 folds of fold-2 images. Test splits (only with
    allow_test): fitted on fold-2, calibrated on val.
    """

    def __init__(self, allow_test=False):
        self.allow_test = allow_test
        self.val, self.val_pooled = table_of("val")
        self.fold2, self.fold2_pooled = table_of("fold2")
        self._test = {}

    def table(self, split):
        if split == "val":
            return self.val
        if split == "cv":
            return self.fold2
        if split not in self._test:
            self._test[split] = table_of(split, self.allow_test)
        return self._test[split][0]

    def parts(self, split, score):
        table = self.table(split)
        every = np.ones(len(table[0]), dtype=bool)
        if split == "val":
            return [(every, allocator(score, self.val, self.val_pooled, self.fold2,
                                      self.fold2_pooled))]
        if split == "cv":
            folds = image_folds(self.fold2[0], load_config(ROOT / "configs"
                                                           / "selector.yaml")["cv_folds"])
            per_image = self.fold2[0].assign(f=folds).groupby("image_id", sort=False)["f"]
            per_image = per_image.first().to_numpy()
            out = []
            for k in range(folds.max() + 1):
                held = folds == k
                out.append((held, allocator(
                    score, subset(self.fold2, held), self.fold2_pooled[per_image == k],
                    subset(self.fold2, ~held), self.fold2_pooled[per_image != k])))
            return out
        pooled = self._test[split][1]
        return [(every, allocator(score, table, pooled, self.fold2, self.fold2_pooled,
                                  self.val, self.val_pooled))]


def select(parts, method, rho) -> list:
    """Selections of one method at one target, one boolean array per image order."""
    made = [(mask, a(method, float(rho))) for mask, a in parts]
    out = []
    for order in range(len(made[0][1])):
        selected = np.zeros(len(made[0][0]), dtype=bool)
        for mask, selections in made:
            selected[np.flatnonzero(mask)] = selections[order]
        out.append(selected)
    return out


def sweep(parts, method):
    out = []
    for rho in TARGETS:
        out.append(select(parts, method, rho))
    return out


def evaluator(table):
    return Evaluator(*table, building_class=1)


def cost_of(rho, score):
    return BASE + EXTRA[score] + np.asarray(rho) * TILES * TILE


def curve_points(ev, swept, score):
    """[(costs, ious)] per image order, over the targets."""
    out = []
    for order in range(len(swept[0])):
        selections = [target[order] for target in swept]
        out.append((cost_of([s.mean() for s in selections], score),
                    np.array([ev.score(s)["building_iou"] for s in selections])))
    return out


def at_costs(points, costs):
    """IoU at matched costs, per order interpolated then averaged; NaN beyond a curve."""
    return np.mean([interpolate(c, v, costs) for c, v in points], axis=0)


def per_image(table, selected):
    """(images, 2, 2) confusion and tiles refined per image."""
    scalars, arrays = table
    mixed = np.where(selected[:, None, None], arrays["confusion_refined"],
                     arrays["confusion_coarse"])
    return (mixed.reshape(-1, TILES, 2, 2).sum(1),
            selected.reshape(-1, TILES).sum(1))


# ------------------------------------------------------------------ dense frontier

def dense_confusions(split, table):
    """{name: (images, 2, 2)} of the dense models, in the image order of the table."""
    ids = list(dict.fromkeys(table[0].image_id))
    out = {}
    for name in DENSE:
        if split in ("val", "cv"):
            path = (ROOT / "results" / "strong_base"
                    / f"dense_{name}_{'val' if split == 'val' else 'fold2'}_confusion.csv")
        elif name == "coarse1024":
            path = None
        else:
            stem = {"dense2x": "dense2x", "full": "densefull", "dense3x": "dense3x"}[name]
            path = ROOT / "results" / "test" / f"inria_{split}_{stem}_confusion.csv"
        if path is None:        # test: the 1024 coarse model is in the first-freeze tables
            scalars, arrays = load_table(ROOT / "gain_tables" / "inria", "inria", split)
            if list(dict.fromkeys(scalars.image_id)) != ids:
                raise AssertionError(f"{split}: first-freeze table has another image order")
            out[name] = arrays["confusion_coarse"].reshape(-1, TILES, 2, 2).sum(1)
            continue
        frame = pd.read_csv(path)
        if list(frame.image_id) != ids:
            raise AssertionError(f"{split} {name}: image order differs")
        out[name] = frame[["c00", "c01", "c10", "c11"]].to_numpy().reshape(-1, 2, 2)
    return out


def hull(points):
    """Upper concave hull of [(cost, iou, name)] sorted by cost."""
    out = []
    for p in sorted(points):
        while len(out) > 1:
            (x1, y1, _), (x2, y2, _) = out[-2], out[-1]
            if (y2 - y1) * (p[0] - x1) <= (p[1] - y1) * (x2 - x1):
                out.pop()
            else:
                break
        out.append(p)
    return out


class Frontier:
    def __init__(self, split, table):
        self.matrices = dense_confusions(split, table)
        self.iou = {n: float(iou_metric(m.sum(0), 1)) for n, m in self.matrices.items()}
        self.vertices = hull([(DENSE[n], self.iou[n], n) for n in DENSE])

    def __call__(self, costs):
        return np.interp(costs, [v[0] for v in self.vertices], [v[1] for v in self.vertices])

    def resampled(self, costs, n_resamples=10_000, seed=0):
        """(resamples, costs), hull vertices fixed; same images as bootstrap_curves."""
        n = len(next(iter(self.matrices.values())))
        counts = np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), size=n_resamples)
        x = np.array([v[0] for v in self.vertices])
        y = np.stack([iou_metric((counts @ self.matrices[v[2]].reshape(n, -1))
                                 .reshape(-1, 2, 2), 1) for v in self.vertices], axis=1)
        return np.stack([np.interp(costs, x, row) for row in y])
