"""Data checks for Inria (PLAN.md Section 4.3).

Decodes every file, writes results/tables/dataset_stats.csv and saves five overlays
(validation images only) to results/figures/data_check/ for a person to inspect.
"""
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from PIL import Image

from gainnet.data.splits import assert_disjoint
from gainnet.utils import ROOT, atomic_write, load_config, log_line

Image.MAX_IMAGE_PIXELS = None
OVERLAYS = ["austin1", "chicago1", "kitsap1", "austin3", "chicago3"]


def check(image_id: str, data):
    with Image.open(data / "images" / f"{image_id}.tif") as im:
        mode, image = im.mode, np.asarray(im)
    with Image.open(data / "gt" / f"{image_id}.tif") as im:
        mask = np.asarray(im)
    size = (load_config(ROOT / "configs" / "datasets.yaml")["inria"]["image_size"],) * 2
    if mode != "RGB" or image.shape != (*size, 3) or mask.shape != size:
        raise ValueError(f"{image_id}: mode {mode}, image {image.shape}, mask {mask.shape}")
    counts = np.bincount(mask.ravel(), minlength=256)
    other = int(counts.sum() - counts[0] - counts[255])
    return image_id, int(counts[255] + counts[128:255].sum()), mask.size, other


def main():
    data = ROOT / "data" / "inria"
    splits = json.loads((ROOT / "splits" / "inria.json").read_text(encoding="utf-8"))
    assert_disjoint(splits)
    ids = [i for names in splits.values() for i in names]
    on_disk = {p.stem for p in (data / "images").glob("*.tif")}
    masks = {p.stem for p in (data / "gt").glob("*.tif")}
    if on_disk != set(ids) or masks != set(ids):
        raise SystemExit("files on disk do not match the 180 ids in the splits")
    with ThreadPoolExecutor(8) as pool:
        results = {r[0]: r[1:] for r in pool.map(lambda i: check(i, data), ids)}
    rows = []
    for split, members in splits.items():
        building = sum(results[i][0] for i in members)
        pixels = sum(results[i][1] for i in members)
        rows.append({"dataset": "inria", "split": split, "images": len(members),
                     "background_pct": 100 * (1 - building / pixels),
                     "building_pct": 100 * building / pixels,
                     "non_binary_mask_pixels": sum(results[i][2] for i in members)})
    frame = pd.DataFrame(rows)
    with atomic_write(ROOT / "results" / "tables" / "dataset_stats.csv") as tmp:
        frame.to_csv(tmp, index=False)
    print(frame.to_string(index=False))

    out = ROOT / "results" / "figures" / "data_check"
    out.mkdir(parents=True, exist_ok=True)
    for image_id in OVERLAYS:
        image = np.asarray(Image.open(data / "images" / f"{image_id}.tif"), dtype=np.float32)
        mask = np.asarray(Image.open(data / "gt" / f"{image_id}.tif")) >= 128
        image[mask] = 0.5 * image[mask] + 0.5 * np.array([255, 0, 0], dtype=np.float32)
        Image.fromarray(image.astype(np.uint8)).resize((1250, 1250)).save(out / f"{image_id}.png")
    log_line(f"checked {len(ids)} images and masks: all {len(ids)} decode with the right size")


if __name__ == "__main__":
    main()
