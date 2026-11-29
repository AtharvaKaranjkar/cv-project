"""Wall-clock time per image and peak GPU memory (PLAN.md Section 13).

    python scripts/timing.py            # needs an otherwise idle GPU
Batch of 1 image (refiner tiles in batches of 8), 20 warm-up images, synchronised,
median over 5 passes of the mean time per val image. Times start with the decoded
full-resolution image in host memory and end with the full label map in host memory.
"""
import statistics
import time
from datetime import datetime

import numpy as np
import pandas as pd
import torch

from gainnet.cues.residual import residual, tile_descriptors
from gainnet.data.images import resolve_ids
from gainnet.data.thumbnail import downsample
from gainnet.data.tiling import tile_boxes
from gainnet.evaluation.segment import coarse_forward, evaluating, refine_tiles, tile_logits
from gainnet.pipeline import Pipeline
from gainnet.signals.baselines import tile_statistics
from gainnet.utils import ROOT, atomic_write, git_commit, load_config, log_run

PASSES, WARMUP, TILE_BATCH = 5, 20, 8


def full_tensor(image, device):
    return torch.from_numpy(image).to(device).permute(2, 0, 1).float() / 255


class Methods:
    def __init__(self):
        self.p = Pipeline(load_config(ROOT / "configs" / "pipeline_inria.yaml"))
        self.g, self.device = self.p.geometry, self.p.device
        self.boxes = tile_boxes(self.g["image_size"], self.g["tile_core"])
        self.coarse = self.p.segmenter("inria_coarse_A", False).eval()
        self.refiner = self.p.segmenter("inria_refiner_A", True).eval()
        self.context_free = self.p.segmenter("inria_gate0_refiner_nocontext", False).eval()
        self.dense = {2048: self.p.segmenter("inria_dense2x_coarse", False).eval()}
        if (ROOT / "checkpoints" / "inria_dense3x_coarse" / "DONE").exists():
            self.dense[3072] = self.p.segmenter("inria_dense3x_coarse", False).eval()

    def stitch(self, logits, out):
        for box in self.boxes:
            out[box[2]:box[4], box[3]:box[5]] = tile_logits(
                logits, box, self.g).argmax(0).cpu().numpy()
        return out

    def first_stage(self, image, model, long_side):
        thumbnail = downsample(full_tensor(image, self.device), long_side)
        logits, _ = coarse_forward(model, thumbnail)
        return logits

    def single(self, image, model, long_side):
        """One pass over the whole image."""
        out = np.zeros(image.shape[:2], np.uint8)
        return self.stitch(self.first_stage(image, model, long_side), out)

    def full(self, image):
        out = np.zeros(image.shape[:2], np.uint8)
        for box, logits in refine_tiles(self.context_free, image, self.boxes, None, self.g,
                                        self.device, TILE_BATCH):
            out[box[2]:box[4], box[3]:box[5]] = logits.argmax(0).cpu().numpy()
        return out

    def selective(self, image, model, long_side, k):
        """Stage 1, entropy q90 per tile, refine the k highest, stitch."""
        logits = self.first_stage(image, model, long_side)
        out = np.zeros(image.shape[:2], np.uint8)
        scores = []
        for box in self.boxes:
            tile = tile_logits(logits, box, self.g)
            out[box[2]:box[4], box[3]:box[5]] = tile.argmax(0).cpu().numpy()
            if k < len(self.boxes):
                scores.append(float(tile_statistics(tile.softmax(0))["entropy_q90"]))
        chosen = (range(len(self.boxes)) if k >= len(self.boxes)
                  else np.argsort(scores)[::-1][:k])
        for box, refined in refine_tiles(self.refiner, image, [self.boxes[i] for i in chosen],
                                         logits.softmax(0), self.g, self.device, TILE_BATCH):
            out[box[2]:box[4], box[3]:box[5]] = refined.argmax(0).cpu().numpy()
        return out

    def cue(self, image):
        full = full_tensor(image, self.device)
        thumbnail = downsample(full, 1024)
        return tile_descriptors(residual(full, thumbnail), self.boxes, 16, 2.0, 8, 1e-6)

    def all(self):
        one = self.coarse
        yield "coarse only (1024)", lambda x: self.single(x, one, 1024)
        for k in (10, 20, 30):
            yield f"pipeline, {k} tiles", lambda x, k=k: self.selective(x, one, 1024, k)
        yield "pipeline, refine all", lambda x: self.selective(x, one, 1024, 100)
        yield "dense 2x (2048)", lambda x: self.single(x, self.dense[2048], 2048)
        if 3072 in self.dense:
            yield "dense 3x (3072)", lambda x: self.single(x, self.dense[3072], 3072)
        yield "full resolution, context-free", self.full
        for k in (10, 20, 30, 50):
            yield (f"strong base, {k} tiles",
                   lambda x, k=k: self.selective(x, self.dense[2048], 2048, k))
        yield "component: residual cue", self.cue


@torch.no_grad()
def main():
    started, commit = datetime.now().isoformat(timespec="seconds"), git_commit()
    m = Methods()
    ids = resolve_ids("val", m.p.splits)
    images = [m.p.store_class(m.p.data_dir, [i]).images[i] for i in ids]
    rows = []
    models = [m.coarse, m.refiner, m.context_free, *m.dense.values()]
    with evaluating(*models):
        for name, method in m.all():
            for i in range(WARMUP):
                method(images[i % len(images)])
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            passes = []
            for _ in range(PASSES):
                begin = time.perf_counter()
                for image in images:
                    method(image)
                    torch.cuda.synchronize()
                passes.append(1000 * (time.perf_counter() - begin) / len(images))
            rows.append({"method": name, "ms_per_image": statistics.median(passes),
                         "ms_min_pass": min(passes), "ms_max_pass": max(passes),
                         "peak_memory_gib": torch.cuda.max_memory_allocated() / 2**30,
                         "images": len(images), "gpu": torch.cuda.get_device_name()})
            print(rows[-1], flush=True)
    # peak memory includes the weights of every loaded model (under 0.1 GiB in total)
    with atomic_write(ROOT / "results" / "tables" / "timing_inria.csv") as tmp:
        pd.DataFrame(rows).to_csv(tmp, index=False)
    log_run(run_id="timing_inria", phase="timing", dataset="inria", git_commit=commit, seed=0,
            config_path="configs/pipeline_inria.yaml", start_time=started,
            end_time=datetime.now().isoformat(timespec="seconds"), status="complete")


if __name__ == "__main__":
    main()
