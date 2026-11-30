"""Second freeze: qualitative unseen-city example, wall-clock time and peak memory.

    python scripts/sbcf_extras.py qualitative   # test-unseen, after the test run
    python scripts/sbcf_extras.py timing        # val images; GPU otherwise idle
No RnP output is made for a test image: Gate 4 failed.
"""
import argparse
import statistics
import time
from datetime import datetime

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sbcf_alloc as sb
import torch
import yaml
from PIL import Image

import rnp_session as rs      # puts src/ on the path
import second_freeze as sf
import rnp
from gainnet.data.images import resolve_ids
from gainnet.signals.baselines import tile_statistics
from gainnet.evaluation.segment import tile_logits
from gainnet.utils import ROOT, atomic_write, git_commit, log_run, set_seed

FINAL = ROOT / "results" / "final_configs" / "inria_sbcf.yaml"
FIG = ROOT / "results" / "figures"
OUT = ROOT / "results" / "second_freeze"
PASSES, WARMUP = 5, 20
RED, GREEN, BLUE = "#B3261E", "#5DAA3A", "#1E5AA8"


def tiles_to_map(tiles, geometry):
    n, core = geometry["image_size"] // geometry["tile_core"], geometry["tile_core"]
    return tiles.reshape(n, n, core, core).permute(0, 2, 1, 3).reshape(n * core, n * core)


def qualitative():
    cfg = yaml.safe_load(FINAL.read_text(encoding="utf-8"))
    splits = sb.Splits(allow_test=True)
    table = splits.table("test-unseen")
    selected = sb.select(splits.parts("test-unseen", cfg["score"]), cfg["allocation"],
                         cfg["operating_target"])[0]
    base, _ = sb.per_image(table, np.zeros(len(selected), bool))
    mixed, spent = sb.per_image(table, selected)
    iou = lambda m: 100 * m[:, 1, 1] / np.maximum(m[:, 1, 1] + m[:, 0, 1] + m[:, 1, 0], 1)
    gain = iou(mixed) - iou(base)
    ids = list(dict.fromkeys(table[0].image_id))
    number = int(np.argsort(gain, kind="stable")[(len(gain) - 1) // 2])     # lower median
    image_id = ids[number]
    chosen = np.flatnonzero(selected[number * 100:(number + 1) * 100]).tolist()
    session = rs.Session()
    item = session.load(image_id)
    final = rnp.compose(item.base_pred, item.refined, chosen)
    geometry = session.geometry
    maps = {"2x dense": tiles_to_map(item.base_pred, geometry).cpu().numpy(),
            "SB-CF": tiles_to_map(final, geometry).cpu().numpy(),
            "ground truth": session.store.labels[image_id]}
    image = session.store.images[image_id]
    side = 1250
    step = geometry["image_size"] // side
    small = image[::step, ::step]
    plt.rcParams.update({"font.size": 10, "savefig.dpi": 170})
    fig, axes = plt.subplots(2, 2, figsize=(11, 11.6))
    colour = np.array([0xB3, 0x26, 0x1E])
    truth = maps["ground truth"][::step, ::step] == 1
    panels = [("input", None)] + list(maps.items())
    for ax, (name, mask) in zip(axes.ravel(), panels):
        view = small.copy()
        if mask is not None:
            m = mask[::step, ::step] == 1
            rgb = (np.array([0x1E, 0x5A, 0xA8]) if name == "ground truth"
                   else np.array([0x5D, 0xAA, 0x3A]))
            view[m] = (0.4 * view[m] + 0.6 * rgb).astype(np.uint8)
            if name != "ground truth":
                wrong = m != truth
                view[wrong] = (0.35 * view[wrong] + 0.65 * colour).astype(np.uint8)
        ax.imshow(view)
        if name == "SB-CF":
            for i in chosen:
                _, _, y0, x0, y1, x1 = session.boxes[i]
                ax.add_patch(plt.Rectangle((x0 / step, y0 / step), (x1 - x0) / step,
                                           (y1 - y0) / step, fill=False, ec=RED, lw=1.3))
        title = name
        if name in ("2x dense", "SB-CF"):
            value = iou(base)[number] if name == "2x dense" else iou(mixed)[number]
            title += f": building IoU {value:.2f}"
        if name == "SB-CF":
            title += f", {len(chosen)} tiles refined (outlined)"
        ax.set_title(title, fontsize=10)
        ax.axis("off")
    fig.suptitle(f"{image_id} (test-unseen, lower-median gain). Second freeze, designed after "
                 "the first test run.\nPredicted buildings green, wrong pixels red; ground "
                 "truth blue.", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "second_freeze_qualitative.png")
    pd.DataFrame([{"image_id": image_id, "tiles_refined": len(chosen),
                   "dense2x_iou": iou(base)[number], "sbcf_iou": iou(mixed)[number],
                   "tiles": " ".join(map(str, chosen))}]).to_csv(
        FIG / "second_freeze_qualitative.csv", index=False)
    print(image_id, len(chosen), iou(base)[number], iou(mixed)[number])


# ------------------------------------------------------------------ timing

def timing():
    """Batch of 1 image (refiner tiles in batches of 8), warm-up, median of 5 passes over
    the val images. From the decoded image in host memory to the label map in host memory."""
    set_seed(0)
    session = rs.Session()
    geometry, device, boxes = session.geometry, session.device, session.boxes
    from gainnet.data.thumbnail import downsample
    from gainnet.evaluation.segment import coarse_forward, refine_tiles
    from gainnet.train.runs import checkpoint_dir, load_segmenter

    thumb = load_segmenter(checkpoint_dir(sf.THUMB_RUN), geometry, False, device)
    context = load_segmenter(checkpoint_dir("inria_refiner_A"), geometry, True, device)
    dense3x = load_segmenter(checkpoint_dir("inria_dense3x_coarse"), geometry, False, device)
    ids = resolve_ids("val", ROOT / "splits" / "inria.json")
    images = [session.store.images[i].copy() for i in ids]
    config = __import__("json").loads((OUT / "rnp_chosen.json").read_text(encoding="utf-8"))
    cfg = yaml.safe_load(FINAL.read_text(encoding="utf-8"))
    k = int(round(cfg["operating_target"] * 100))
    k_coarse = int(round((cfg["reported_gflops"] - sb.THUMB) / sb.TILE))

    def tensor(image):
        return torch.from_numpy(image).to(device).permute(2, 0, 1).float() / 255

    def stitch(tiles):
        return tiles_to_map(tiles, geometry).cpu().numpy()

    def dense(image, model, side):
        logits, _ = coarse_forward(model, downsample(tensor(image), side))
        return stitch(rnp.tile_predictions(logits, boxes, geometry))

    def selective(image, first, side, refiner, k, mode=None):
        full = tensor(image)
        if first is session.base:
            hidden = rnp.encode(first, downsample(full, side))
            with torch.no_grad():
                logits = rnp.decode(first, hidden)
        else:
            logits, _ = coarse_forward(first, downsample(full, side))
        tiles, scores = [], []
        for box in boxes:
            tile = tile_logits(logits, box, geometry)
            tiles.append(tile.argmax(0).to(torch.uint8))
            scores.append(tile_statistics(tile.softmax(0))["entropy_q90"])
        tiles = torch.stack(tiles)
        chosen = torch.stack(scores).argsort(descending=True)[:k].tolist()
        probs = logits.softmax(0) if refiner.use_context else None
        refined = {}
        for i, (_, out) in zip(chosen, refine_tiles(refiner, image, [boxes[i] for i in chosen],
                                                    probs, geometry, device, 8)):
            refined[i] = out.softmax(0)
        if mode is None:
            return stitch(rnp.compose(tiles, refined, chosen))
        return stitch(rnp.propagate(first, hidden, logits, tiles, refined, chosen, boxes,
                                    geometry, config, seed=0, mode=mode))

    def full(image):
        out = {}
        for i, (_, logits) in enumerate(refine_tiles(session.refiner, image, boxes, None,
                                                     geometry, device, 8)):
            out[i] = logits.argmax(0).to(torch.uint8)
        return stitch(torch.stack([out[i] for i in range(len(boxes))]))

    methods = [
        ("dense 2x", lambda x: dense(x, session.base, 2048)),
        (f"SB-CF, {k} tiles", lambda x: selective(x, session.base, 2048, session.refiner, k)),
        (f"RnP, {k} tiles (failed Gate 4)",
         lambda x: selective(x, session.base, 2048, session.refiner, k, "rnp")),
        (f"coarse 1024 + context-free, {k_coarse} tiles",
         lambda x: selective(x, thumb, 1024, session.refiner, k_coarse)),
        (f"first-freeze context pipeline, {k_coarse} tiles",
         lambda x: selective(x, thumb, 1024, context, k_coarse)),
        ("full resolution, context-free", full),
        ("dense 3x", lambda x: dense(x, dense3x, 3072)),
    ]
    rows = []
    with torch.no_grad():
        for name, method in methods:
            torch.cuda.empty_cache()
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
    with atomic_write(OUT / "timing.csv") as tmp:
        pd.DataFrame(rows).to_csv(tmp, index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["qualitative", "timing"])
    step = parser.parse_args().step
    started, commit = datetime.now().isoformat(timespec="seconds"), git_commit()
    {"qualitative": qualitative, "timing": timing}[step]()
    log_run(run_id=f"sbcf_{step}", phase="second_freeze", dataset="inria", git_commit=commit,
            seed=0, config_path="results/final_configs/inria_sbcf.yaml", start_time=started,
            end_time=datetime.now().isoformat(timespec="seconds"), status="complete")


if __name__ == "__main__":
    main()
