"""Inria 3x dense point: B0 on 1024-px crops of 3072 thumbnails, same recipe as 2x.

    python scripts/launch.py dense3x scripts/queue_dense_3x.py
Rerun the same command to resume. Val is the only evaluation.
"""
import shutil

from gainnet.data.images import resolve_ids
from gainnet.pipeline import Pipeline
from gainnet.utils import ROOT, load_config


def main():
    free = shutil.disk_usage(ROOT).free / 2**30
    if free < 3:
        raise SystemExit(f"only {free:.1f} GiB free")
    cfg = load_config(ROOT / "configs" / "pipeline_inria.yaml")
    cfg["training"] = {**cfg["training"], "crop": 1024}
    pipeline = Pipeline(cfg)
    resolve_ids("fold1", pipeline.splits)       # refuses test ids
    pipeline.train("inria_dense3x_coarse", "strong_base", "coarse", "fold1", "val",
                   cfg["iterations"]["coarse"], 3072)


if __name__ == "__main__":
    main()
