"""Rebuild the Inria gain tables from the frozen segmenters (no training).

    python scripts/rebuild_tables.py
Refuses to run if a checkpoint no longer matches results/tables/inria_segmenters.json.
"""
import json
from datetime import datetime

from gainnet.data.images import resolve_ids
from gainnet.pipeline import Pipeline
from gainnet.tables.builder import file_hash
from gainnet.train.runs import checkpoint_dir
from gainnet.utils import ROOT, git_commit, load_config, log_run


def main():
    started, commit = datetime.now().isoformat(timespec="seconds"), git_commit()
    pipeline = Pipeline(load_config(ROOT / "configs" / "pipeline_inria.yaml"))
    frozen = json.loads((ROOT / "results" / "tables" / "inria_segmenters.json").read_text())
    for name, expected in frozen["checkpoints"].items():
        if file_hash(checkpoint_dir(name, pipeline.root) / "best.pt") != expected:
            raise SystemExit(f"{name}: checkpoint differs from the frozen hash")
    long_side = frozen["thumbnail_long_side"]
    for split, fold, pair in (("val", 0, "A"), ("fold1", 1, "B"), ("fold2", 2, "A")):
        pipeline.table("inria", split, fold, resolve_ids(split, pipeline.splits),
                       f"inria_coarse_{pair}", f"inria_refiner_{pair}", long_side,
                       frozen["temperatures"][pair], frozen["class_weights"])
    log_run(run_id="inria_tables_unweighted_maps", phase="tables", dataset="inria",
            git_commit=commit, config_path="configs/pipeline_inria.yaml", seed=0,
            start_time=started, end_time=datetime.now().isoformat(timespec="seconds"),
            status="complete", notes="dense map targets changed to unweighted fractions")


if __name__ == "__main__":
    main()
