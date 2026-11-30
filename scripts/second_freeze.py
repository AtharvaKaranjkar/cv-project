"""Second freeze, designed after the first test run: SB-CF tables and Gate 3.

    python scripts/second_freeze.py tables --splits val fold2 test-seen test-unseen
    python scripts/second_freeze.py check          # val and fold-2 only
    python scripts/second_freeze.py gate3          # val and fold-2 CV only
Definitions: docs/gates.md. The tables step only writes per-tile records; it computes no
metric, so it may run on test images before the gate decision.
"""
import argparse
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR / "src"))

import rnp
from gainnet.data.images import STORES, resolve_ids
from gainnet.evaluation.segment import tile_logits
from gainnet.pipeline import _LazyStore
from gainnet.signals.baselines import tile_statistics
from gainnet.tables.builder import building_counts, file_hash
from gainnet.tables.gain import EPSILON, boundary_mask, confusion
from gainnet.tables.schema import load_table
from gainnet.tables.shards import ShardWriter
from gainnet.train.runs import checkpoint_dir, dataset_config, load_segmenter
from gainnet.utils import ROOT, git_commit, load_config, log_run, set_seed

TABLES = ROOT / "gain_tables" / "sbcf"
SPLITS = ["val", "fold2", "test-seen", "test-unseen"]
THUMB_RUN, BASE_RUN, REFINER_RUN = ("inria_coarse_A", "inria_dense2x_coarse",
                                    "inria_gate0_refiner_nocontext")
THUMB_SIDE, BASE_SIDE = 1024, 2048
NOCONTEXT_DIR = ROOT / "gain_tables" / "nocontext"      # reproduce script redirects these
MODEL_ARGS = {}


def settings():
    import json

    config = load_config(ROOT / "configs" / "pipeline_inria.yaml")
    geometry = dataset_config(config)
    weights = json.loads((ROOT / "results" / "tables" / "inria_segmenters.json")
                         .read_text(encoding="utf-8"))["class_weights"]
    return config, geometry, np.asarray(weights)


def ids_of(split):
    return resolve_ids(split, ROOT / "splits" / "inria.json",
                       allow_test=split.startswith("test"))


def weighted_error(matrices, weights):
    """Per-tile class-weighted error from (tiles, C, C) counts (as tile_targets)."""
    wrong = matrices.sum(2) - np.diagonal(matrices, axis1=1, axis2=2)
    return (wrong * weights).sum(1) / np.maximum(matrices.sum((1, 2)), 1)


# ------------------------------------------------------------------ tables

@torch.no_grad()
def base_image(image_id, store, thumb, base, geometry, device):
    """Per tile of one image: 2x confusion matrices, q90 entropy and disagreement."""
    boxes = rnp.boxes_of(geometry)
    label = store.labels[image_id]
    thumbnail = store.thumbnail(image_id, THUMB_SIDE, device)
    from gainnet.evaluation.segment import coarse_forward

    coarse_logits, _ = coarse_forward(thumb, thumbnail)
    hidden = rnp.encode(base, store.thumbnail(image_id, BASE_SIDE, device))
    logits, features = rnp.decode(base, hidden, keep_features=True)
    boundary = boundary_mask(label)
    preds, rows, plain, near = [], [], [], []
    for box in boxes:
        tile = tile_logits(logits, box, geometry)
        pred = tile.argmax(0)
        stats = tile_statistics(tile.softmax(0))
        disagreement = (tile_logits(coarse_logits, box, geometry).argmax(0) != pred).float().mean()
        pred = pred.cpu().numpy().astype(np.uint8)
        preds.append(pred)
        truth = label[box[2]:box[4], box[3]:box[5]]
        plain.append(confusion(truth, pred, 2))
        near.append(confusion(truth, pred, 2, boundary[box[2]:box[4], box[3]:box[5]]))
        rows.append({"entropy_mean": float(stats["entropy_mean"]),
                     "entropy_max": float(stats["entropy_max"]),
                     "entropy_q90": float(stats["entropy_q90"]),
                     "margin_mean": float(stats["margin_mean"]),
                     "edge_density": float(stats["edge_density"]),
                     "cross_scale": float(disagreement)})
    total, found = building_counts(label, boxes, {"base": preds})
    return (pd.DataFrame(rows), np.stack(plain), np.stack(near), found["base"], total,
            features.mean((1, 2)).cpu().numpy())


def tables(splits):
    set_seed(0)
    _, geometry, weights = settings()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    thumb = load_segmenter(checkpoint_dir(THUMB_RUN), geometry, False, device, **MODEL_ARGS)
    base = load_segmenter(checkpoint_dir(BASE_RUN), geometry, False, device, **MODEL_ARGS)
    store = _LazyStore(ROOT / "data" / "inria", STORES["inria"])
    for split in splits:
        ids = ids_of(split)
        # refined side: the E9 tables of the same refiner, tiles and image order
        refined, arrays = load_table(NOCONTEXT_DIR, "inria", split)
        if list(dict.fromkeys(refined.image_id)) != ids:
            raise AssertionError(f"{split}: E9 table has another image order")
        fingerprint = {"split": split, "ids": ids, "thumb": file_hash(
            checkpoint_dir(THUMB_RUN) / "best.pt"),
            "base": file_hash(checkpoint_dir(BASE_RUN) / "best.pt"),
            "refiner": file_hash(checkpoint_dir(REFINER_RUN) / "best.pt")}
        writer = ShardWriter(TABLES, "inria", split, 2, fingerprint)
        for number, image_id in enumerate(ids, 1):
            pooled_path = writer.dir / f"image_{image_id}.npy"
            if writer.is_done(image_id) and pooled_path.exists():
                continue
            mask = (refined.image_id == image_id).to_numpy()
            scalars = refined[mask].reset_index(drop=True)
            a = {k: v[mask].copy() for k, v in arrays.items()}
            stats, plain, near, found, total, pooled = base_image(image_id, store, thumb, base,
                                                                  geometry, device)
            if not np.array_equal(total, a["buildings_total"]):
                raise AssertionError(f"{image_id}: building counts differ from the E9 table")
            if not np.array_equal(plain.sum(2), a["confusion_refined"].sum(2)):
                raise AssertionError(f"{image_id}: tile order differs from the E9 table")
            for column in stats.columns:
                scalars[column] = stats[column].to_numpy()
            scalars["coarse_error"] = weighted_error(plain, weights)
            scalars["refined_error"] = weighted_error(a["confusion_refined"], weights)
            scalars["gain"] = scalars.coarse_error - scalars.refined_error
            scalars["help"] = scalars.gain > EPSILON
            scalars["damage"] = scalars.gain < -EPSILON
            a["confusion_coarse"] = plain
            a["confusion_coarse_boundary"] = near
            a["buildings_coarse"] = found
            np.save(pooled_path, pooled)
            writer.write(image_id, scalars, a)
            print(f"{datetime.now():%H:%M:%S} {split} {number}/{len(ids)} {image_id}", flush=True)
        writer.merge(ids)
        print(f"{split}: table written", flush=True)


# ------------------------------------------------------------------ check

def check():
    """No tile = full-image 2x; every tile = full-resolution context-free (val, fold-2)."""
    from gainnet.evaluation.statistics import iou_metric

    rows = []
    for split in ("val", "fold2"):
        scalars, arrays = load_table(TABLES, "inria", split)
        for name, key, reference in (("no tile", "confusion_coarse", "dense2x"),
                                     ("every tile", "confusion_refined", "full")):
            frame = pd.read_csv(ROOT / "results" / "strong_base"
                                / f"dense_{reference}_{split}_confusion.csv")
            matrix = frame[["c00", "c01", "c10", "c11"]].to_numpy().sum(0).reshape(2, 2)
            a = float(iou_metric(arrays[key].sum(0), 1))
            b = float(iou_metric(matrix, 1))
            rows.append({"split": split, "case": name, "table_iou": a, "full_image_iou": b,
                         "difference": a - b})
    frame = pd.DataFrame(rows)
    (ROOT / "results" / "second_freeze").mkdir(exist_ok=True)
    frame.to_csv(ROOT / "results" / "second_freeze" / "table_check.csv", index=False)
    print(frame.to_string(index=False))
    if (frame.difference.abs() > 0.01).any():
        raise SystemExit("TABLE CHECK FAILED")
    print("table check passed (within 0.01)")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["tables", "check"])
    parser.add_argument("--splits", nargs="+", default=SPLITS)
    args = parser.parse_args()
    started, commit = datetime.now().isoformat(timespec="seconds"), git_commit()
    if args.step == "tables":
        tables(args.splits)
    else:
        check()
    log_run(run_id=f"second_freeze_{args.step}", phase="second_freeze", dataset="inria",
            git_commit=commit, seed=0, config_path="configs/pipeline_inria.yaml",
            start_time=started, end_time=datetime.now().isoformat(timespec="seconds"),
            status="complete")


if __name__ == "__main__":
    main()
