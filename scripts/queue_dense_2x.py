"""Wait for the DeepGlobe queue to finish, then train the Inria 2x dense baseline (E2).

    python scripts/launch.py dense2x scripts/queue_dense_2x.py
Rerun the same command to resume. Val is the only evaluation.
"""
import shutil
import time

from gainnet.data.images import resolve_ids
from gainnet.pipeline import Pipeline
from gainnet.utils import ROOT, load_config

QUEUE_LOG = ROOT / "results" / "logs" / "deepglobe.log"


def deepglobe_finished() -> bool:
    if not QUEUE_LOG.exists():
        return False
    lines = [l for l in QUEUE_LOG.read_text(errors="replace").splitlines()
             if l.startswith("=== exit code")]
    return bool(lines)


def main():
    while not deepglobe_finished():
        time.sleep(60)
    print("DeepGlobe queue has exited; starting the 2x baseline", flush=True)
    free = shutil.disk_usage(ROOT).free / 2**30
    if free < 3:
        raise SystemExit(f"only {free:.1f} GiB free")
    cfg = load_config(ROOT / "configs" / "pipeline_inria.yaml")
    cfg["training"] = {**cfg["training"], "crop": 1024}
    pipeline = Pipeline(cfg)
    resolve_ids("fold1", pipeline.splits)       # refuses test ids
    pipeline.train("inria_dense2x_coarse", "E2", "coarse", "fold1", "val",
                   cfg["iterations"]["coarse"], 2048)


if __name__ == "__main__":
    main()
