"""SB-CF tables: no tile = full-image 2x, every tile = full-resolution context-free.

Uses val and fold-2 only (test splits are never scored here). Skipped without the tables.
"""
import numpy as np
import pandas as pd
import pytest

from gainnet.evaluation.statistics import iou_metric
from gainnet.sim.simulator import simulate
from gainnet.tables.schema import load_table
from gainnet.utils import ROOT

TABLES = ROOT / "gain_tables" / "sbcf"


@pytest.mark.parametrize("split", ["val", "fold2"])
@pytest.mark.parametrize("everything, reference", [(False, "dense2x"), (True, "full")])
def test_selection_extremes(split, everything, reference):
    if not (TABLES / f"inria_{split}.parquet").exists():
        pytest.skip("SB-CF tables not built")
    scalars, arrays = load_table(TABLES, "inria", split)
    out = simulate(scalars, arrays, np.full(len(scalars), everything), building_class=1)
    frame = pd.read_csv(ROOT / "results" / "strong_base"
                        / f"dense_{reference}_{split}_confusion.csv")
    matrix = frame[["c00", "c01", "c10", "c11"]].to_numpy().sum(0).reshape(2, 2)
    assert abs(100 * out["building_iou"] - float(iou_metric(matrix, 1))) <= 0.01
