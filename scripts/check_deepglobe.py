"""Data checks for DeepGlobe (PLAN.md Section 4.3).

Decodes every file, writes results/tables/dataset_stats_deepglobe.csv and saves five
overlays (validation images only) to results/figures/data_check/ for a person to inspect.
"""
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from PIL import Image

from gainnet.data.labels import decode_deepglobe
from gainnet.data.splits import assert_disjoint
from gainnet.utils import ROOT, atomic_write, load_config, log_line


def main():
    cfg = load_config(ROOT / "configs" / "datasets.yaml")["deepglobe"]
    data = ROOT / "data" / "deepglobe"
    splits = json.loads((ROOT / "splits" / "deepglobe.json").read_text(encoding="utf-8"))
    assert_disjoint(splits)
    ids = [i for names in splits.values() for i in names]
    images = {p.name[:-8] for p in data.glob("*_sat.jpg")}
    masks = {p.name[:-9] for p in data.glob("*_mask.png")}
    if images != set(ids) or masks != set(ids):
        raise SystemExit("files on disk do not match the ids in the splits")
    size, classes = cfg["image_size"], cfg["classes"]

    def read(image_id):
        with Image.open(data / f"{image_id}_sat.jpg") as im:
            image = np.asarray(im.convert("RGB"))
        with Image.open(data / f"{image_id}_mask.png") as im:
            mask = np.asarray(im.convert("RGB"))
        if image.shape != (size, size, 3) or mask.shape != (size, size, 3):
            raise ValueError(f"{image_id}: image {image.shape}, mask {mask.shape}")
        label, corrected = decode_deepglobe(mask, cfg["colours"], cfg["unknown_colour"])
        return image, label, corrected

    def count(image_id):
        _, label, corrected = read(image_id)
        counts = np.bincount(label.ravel(), minlength=256)
        return image_id, counts, corrected

    with ThreadPoolExecutor(8) as pool:
        results = {r[0]: r[1:] for r in pool.map(count, ids)}
    rows = []
    for split, members in splits.items():
        counts = sum(results[i][0] for i in members)
        total = counts.sum()
        rows.append({"dataset": "deepglobe", "split": split, "images": len(members),
                     **{f"{name}_pct": 100 * counts[k] / total for k, name in enumerate(classes)},
                     "unknown_pct": 100 * counts[255] / total,
                     "corrected_mask_pixels": sum(results[i][1] for i in members)})
    frame = pd.DataFrame(rows)
    with atomic_write(ROOT / "results" / "tables" / "dataset_stats_deepglobe.csv") as tmp:
        frame.to_csv(tmp, index=False)
    print(frame.round(2).to_string(index=False))

    out = ROOT / "results" / "figures" / "data_check"
    out.mkdir(parents=True, exist_ok=True)
    colours = np.array(cfg["colours"] + [cfg["unknown_colour"]], dtype=np.float32)
    for image_id in splits["val"][:5]:
        image, label, _ = read(image_id)
        label = np.minimum(label, len(classes))
        blend = (0.6 * image + 0.4 * colours[label]).astype(np.uint8)
        Image.fromarray(blend).resize((1224, 1224)).save(out / f"deepglobe_{image_id}.png")
    log_line(f"checked {len(ids)} images and masks: all {len(ids)} decode with the right size")


if __name__ == "__main__":
    main()
