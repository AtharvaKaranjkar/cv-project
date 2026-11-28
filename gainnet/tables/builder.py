"""Gain-table builder (PLAN.md Section 8.1): one image at a time, resumable by shard."""
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy import ndimage

from gainnet.cues.residual import residual, tile_descriptors
from gainnet.data.images import city_of, sample_region
from gainnet.data.tiling import tile_boxes
from gainnet.evaluation.segment import (coarse_forward, core_region, label_core, refine_tiles,
                                        tile_logits)
from gainnet.signals.baselines import (cross_scale_disagreement, entropy_map, rue_style,
                                       tile_statistics)
from gainnet.tables.gain import boundary_mask, confusion, tile_targets

AREA_EDGES = [100, 400, 1600]


def file_hash(path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def detected(truth: np.ndarray, pred_labels: np.ndarray, pred_sizes: np.ndarray) -> bool:
    """Some predicted component overlaps the building with IoU >= 0.5."""
    hits = np.bincount(pred_labels[truth], minlength=len(pred_sizes))
    hits[0] = 0
    k = int(hits.argmax())
    if hits[k] == 0:
        return False
    return hits[k] / (truth.sum() + pred_sizes[k] - hits[k]) >= 0.5


def building_counts(label_full, boxes, predictions):
    """Per tile: ground-truth buildings fully inside the core, by area bin.

    predictions: {name: [core prediction per box]}. Components are 4-connected and
    predicted components are formed within the core.
    """
    components, _ = ndimage.label(label_full == 1)
    slices = ndimage.find_objects(components)
    total = np.zeros((len(boxes), 4), dtype=np.int64)
    found = {name: np.zeros_like(total) for name in predictions}
    core = boxes[0][4] - boxes[0][2]
    columns = label_full.shape[1] // core
    inside = {}
    for number, (sy, sx) in enumerate(slices, start=1):
        r, c = sy.start // core, sx.start // core
        if (sy.stop - 1) // core == r and (sx.stop - 1) // core == c:
            inside.setdefault(r * columns + c, []).append(number)
    for index, numbers in inside.items():
        box = boxes[index]
        local = label_core(components, box)
        preds = {}
        for name, maps in predictions.items():
            labelled, _ = ndimage.label(maps[index] == 1)
            preds[name] = (labelled, np.bincount(labelled.ravel()))
        for number in numbers:
            truth = local == number
            size_bin = int(np.searchsorted(AREA_EDGES, truth.sum(), side="right"))
            total[index, size_bin] += 1
            for name, (labelled, sizes) in preds.items():
                found[name][index, size_bin] += detected(truth, labelled, sizes)
    return total, found


@torch.no_grad()
def build_image(image_id, store, coarse, refiner, geometry, settings, device):
    """All tile records of one image. settings: dataset, split, fold,
    thumbnail_long_side, temperature, class_weights, batch_size, residual {...}."""
    image = store.tensor(image_id, device)
    label = store.labels[image_id]
    n_classes = coarse.n_classes
    boxes = tile_boxes(geometry["image_size"], geometry["tile_core"])
    long_side = settings["thumbnail_long_side"]

    thumbnail = store.thumbnail(image_id, long_side, device)
    logits, features = coarse_forward(coarse, thumbnail)
    logits_2x, _ = coarse_forward(coarse, store.thumbnail(image_id, 2 * long_side, device))
    probs = logits.softmax(0)
    cue = settings["residual"]
    energy, coherence, histogram = tile_descriptors(
        residual(image, thumbnail), boxes, cue["cell_grid"], cue["tensor_sigma"],
        cue["orientation_bins"], cue["eps"])
    luminance = 0.299 * image[0] + 0.587 * image[1] + 0.114 * image[2]
    boundary = boundary_mask(label)

    refined = {}
    for box, out in refine_tiles(refiner, store.images[image_id], boxes, probs, geometry,
                                 device, settings["batch_size"]):
        refined[box[:2]] = out.argmax(0).cpu().numpy().astype(np.uint8)

    rows, arrays, coarse_preds = [], {}, []

    def add(name, value):
        arrays.setdefault(name, []).append(value)

    for index, box in enumerate(boxes):
        tile = tile_logits(logits, box, geometry)
        tile_probs = tile.softmax(0)
        coarse_pred = tile.argmax(0).cpu().numpy().astype(np.uint8)
        coarse_preds.append(coarse_pred)
        refined_pred = refined[box[:2]]
        truth, near = label_core(label, box), label_core(boundary, box)
        targets = tile_targets(truth, coarse_pred, refined_pred, settings["class_weights"])
        stats = tile_statistics(tile_probs)
        calibrated = entropy_map((tile / settings["temperature"]).softmax(0)).mean()
        twice = tile_logits(logits_2x, box, geometry).argmax(0)
        y0, x0, y1, x1 = core_region(box)

        rows.append({
            "dataset": settings["dataset"], "split": settings["split"],
            "fold": settings["fold"], "image_id": image_id, "city": city_of(image_id) or settings["dataset"],
            "row": box[0], "col": box[1], "y0": y0, "x0": x0, "y1": y1, "x1": x1,
            "valid_pixels": targets["valid_pixels"],
            **{k: float(stats[k]) for k in ("entropy_mean", "entropy_max", "entropy_q90",
                                             "margin_mean", "edge_density")},
            **{k: targets[k] for k in ("coarse_error", "refined_error", "gain", "help",
                                        "damage")},
            "entropy_mean_calibrated": float(calibrated),
            "cross_scale": float(cross_scale_disagreement(tile.argmax(0), twice)),
            "rue_style": float(rue_style(tile_probs, luminance[y0:y1, x0:x1])),
            "residual_energy_mean": float(energy[index].mean()),
        })

        pooled = sample_region(features, (y0, x0, y1, x1), geometry["image_size"], 16)
        add("features", F.avg_pool2d(pooled[None], 4)[0].cpu().numpy().astype(np.float16))
        stacked = torch.cat([tile_probs, entropy_map(tile_probs)[None]])
        add("probs_entropy",
            F.adaptive_avg_pool2d(stacked[None], 16)[0].cpu().numpy().astype(np.float16))
        add("class_histogram", stats["class_histogram"].cpu().numpy())
        add("residual_energy", energy[index].cpu().numpy())
        add("residual_coherence", coherence[index].cpu().numpy())
        add("orientation_hist", histogram[index].cpu().numpy())
        add("confusion_coarse", confusion(truth, coarse_pred, n_classes))
        add("confusion_refined", confusion(truth, refined_pred, n_classes))
        add("confusion_coarse_boundary", confusion(truth, coarse_pred, n_classes, near))
        add("confusion_refined_boundary", confusion(truth, refined_pred, n_classes, near))
        add("fix_map", targets["fix_map"])
        add("break_map", targets["break_map"])

    if settings["dataset"] == "deepglobe":      # building objects are an Inria measure
        total = np.zeros((len(boxes), 4), dtype=np.int64)
        found = {"coarse": total, "refined": total}
    else:
        total, found = building_counts(
            label, boxes, {"coarse": coarse_preds, "refined": [refined[b[:2]] for b in boxes]})
    arrays = {k: np.stack(v) for k, v in arrays.items()}
    arrays["buildings_total"] = total
    arrays["buildings_coarse"] = found["coarse"]
    arrays["buildings_refined"] = found["refined"]
    per_image = {"pooled_features": features.mean((1, 2)).cpu().numpy()}
    return pd.DataFrame(rows), arrays, per_image


def build_table(writer, ids, store, coarse, refiner, geometry, settings, device, log_fn=print):
    """Build missing shards, then merge. Per-image features go to <shards>/image_<id>.npy."""
    for number, image_id in enumerate(ids, start=1):
        pooled = Path(writer.dir) / f"image_{image_id}.npy"
        if writer.is_done(image_id) and pooled.exists():
            continue
        scalars, arrays, per_image = build_image(image_id, store, coarse, refiner, geometry,
                                                 settings, device)
        np.save(pooled, per_image["pooled_features"])
        writer.write(image_id, scalars, arrays)
        log_fn(f"{settings['split']}: {number}/{len(ids)} {image_id}")
    writer.merge(ids)
