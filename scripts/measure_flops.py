"""GFLOPs of each component at its exact input size (PLAN.md Section 3.11).

    python scripts/measure_flops.py
fvcore counts one multiply-add as one operation. Attention runs in "eager" mode here so
that its matrix products are counted. Wall-clock time is measured separately, on an idle
GPU. The residual cue and the signals are counted analytically (operations per pixel).
"""
from datetime import datetime

import pandas as pd
import torch
from fvcore.nn import FlopCountAnalysis

from gainnet.models.segmenter import Segmenter
from gainnet.utils import ROOT, atomic_write, git_commit, load_config, log_run


class LogitsOnly(torch.nn.Module):
    def __init__(self, model, context):
        super().__init__()
        self.model, self.context = model, context

    def forward(self, x):
        return self.model(x, self.context)[0]


def gflops(n_classes, size, use_context):
    torch.manual_seed(0)
    model = Segmenter(n_classes, use_context).eval()
    model.net.config._attn_implementation = "eager"
    context = torch.full((1, n_classes, size // 4, size // 4), 1 / n_classes) \
        if use_context else None
    analysis = FlopCountAnalysis(LogitsOnly(model, context), torch.zeros(1, 3, size, size))
    analysis.unsupported_ops_warnings(False).uncalled_modules_warnings(False)
    return analysis.total() / 1e9, dict(analysis.unsupported_ops())


def main():
    started, commit = datetime.now().isoformat(timespec="seconds"), git_commit()
    datasets = load_config(ROOT / "configs" / "datasets.yaml")
    rows = []
    for name, cfg in datasets.items():
        long_side, classes = cfg["thumbnail_long_side"], len(cfg["classes"])
        tiles = (cfg["image_size"] // cfg["tile_core"]) ** 2
        crop = cfg["tile_core"] + 2 * cfg["border"]
        pixels = cfg["image_size"] ** 2
        for component, size, context, per in [
                ("coarse pass", long_side, False, "image"),
                ("second coarse pass at 2x (cross-scale)", 2 * long_side, False, "image"),
                ("refiner, one tile", crop, True, "tile")]:
            value, unsupported = gflops(classes, size, context)
            rows.append({"dataset": name, "component": component, "input": size, "per": per,
                         "gflops": value, "tiles_per_image": tiles,
                         "uncounted_ops": ";".join(sorted(unsupported))})
        # Residual cue per full-resolution pixel: luminance 5, bicubic up and down about 40,
        # two 3 x 3 Sobel filters 36, three products 3, three separable Gaussians
        # (sigma 2, 13 taps, two passes) 156, eigenvalues and statistics 20.
        rows.append({"dataset": name, "component": "residual cue (analytic)",
                     "input": cfg["image_size"], "per": "image", "gflops": 260 * pixels / 1e9,
                     "tiles_per_image": tiles, "uncounted_ops": ""})
        # RUE-style: entropy on the coarse output (about 3C) plus a 5-point Laplacian.
        rows.append({"dataset": name, "component": "RUE-style high-frequency term (analytic)",
                     "input": cfg["image_size"], "per": "image", "gflops": 12 * pixels / 1e9,
                     "tiles_per_image": tiles, "uncounted_ops": ""})
    frame = pd.DataFrame(rows)
    with atomic_write(ROOT / "results" / "costs.csv") as tmp:
        frame.to_csv(tmp, index=False)
    print(frame.drop(columns="uncounted_ops").round(3).to_string(index=False))
    print("ops fvcore did not count:", sorted(set(";".join(frame.uncounted_ops).split(";"))))
    log_run(run_id="flops", phase="cost", dataset="all", git_commit=commit,
            config_path="configs/datasets.yaml", seed=0, start_time=started,
            end_time=datetime.now().isoformat(timespec="seconds"), status="complete")


if __name__ == "__main__":
    main()
