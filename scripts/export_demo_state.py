"""Save the fitted SB-CF allocator (A4) as one small file for demo.py.

    python scripts/export_demo_state.py
As in the second-freeze test run: isotonic estimate and image head fitted on fold-2,
running-mean start from val. Reads no test data.
"""
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import sbcf_alloc as sb
from gainnet.budget.image_head import Ridge, image_inputs
from gainnet.budget.signals import Isotonic
from gainnet.utils import ROOT, load_config

OUT = ROOT / "results" / "final_configs" / "inria_sbcf_allocator.npz"


def main():
    final = yaml.safe_load((ROOT / "results" / "final_configs" / "inria_sbcf.yaml")
                           .read_text(encoding="utf-8"))
    column = final["column"]
    (fit, _), fit_pooled = sb.table_of("fold2")
    scalars = fit
    (val, val_arrays), val_pooled = sb.table_of("val")
    ids, values = scalars.image_id.to_numpy(), scalars[column].to_numpy(float)
    gain = scalars.gain.to_numpy(float)
    isotonic = Isotonic(values, np.maximum(gain, 0))
    edges = np.linspace(values.min(), values.max(), 11)
    target = np.array([np.maximum(gain[ids == i], 0).mean() for i in dict.fromkeys(ids.tolist())])
    head = Ridge(image_inputs(fit_pooled, ids, values, edges), target)
    start = head(image_inputs(val_pooled, val.image_id.to_numpy(),
                              val[column].to_numpy(float), edges))
    budget = load_config(ROOT / "configs" / "budget.yaml")["controller"]
    np.savez(OUT, iso_x=isotonic.x, iso_y=isotonic.y, score_mean=values.mean(),
             score_std=values.std() + 1e-12, edges=edges, head_mean=head.mean,
             head_std=head.std, head_weights=head.weights, head_y_mean=head.y_mean,
             head_start=np.maximum(start, 0).mean(), eta=budget["eta"],
             k_max_fraction=budget["k_max_fraction"])

    # check against the allocator of the experiments (test calibration, scored on val)
    a = sb.allocator(final["score"], (val, val_arrays), val_pooled,
                     sb.table_of("fold2")[0], fit_pooled, sb.table_of("val")[0], val_pooled)
    import demo_allocator as da

    mine = da.Allocator(OUT, rho=0.2)
    for number, image_id in enumerate(dict.fromkeys(val.image_id)):
        q90 = val[column].to_numpy(float)[number * 100:(number + 1) * 100]
        key, estimate = mine.utilities(q90, val_pooled[number])
        if not np.allclose(key, a.key[number * 100:(number + 1) * 100]):
            raise AssertionError(f"{image_id}: ranking differs")
        if not np.isclose(estimate, a.head_estimates[image_id]):
            raise AssertionError(f"{image_id}: image estimate differs")
    if not np.isclose(mine.controller.mean_gain, a.head_start):
        raise AssertionError("running-mean start differs")
    print(f"wrote {OUT} ({OUT.stat().st_size} bytes); matches the experiment allocator on val")


if __name__ == "__main__":
    main()
