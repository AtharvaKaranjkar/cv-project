"""Live demo of the frozen SB-CF pipeline on one aerial image. Offline; never trains.

    python scripts/demo.py data/inria/images/austin1.tif --gt data/inria/gt/austin1.tif
    python scripts/demo.py my_crop.png --show

SB-CF: one dense pass at 2x thumbnail resolution, then the context-free refiner on the
tiles chosen by entropy and the streaming budget controller (A4). Saves one PNG with four
panels: input, coarse (2x) prediction, refined tiles outlined, final mask overlay.

Any image size. Sides that are not a square multiple of 500 px are padded by mirroring;
tiles that lie wholly in the padding are never refined, and the outputs are cropped back.
The models were trained at 0.3 m per pixel (Inria): expect worse results at other scales.
GFLOPs are measured values at 5000 x 5000; for other sizes the 2x pass is scaled by area.
"""
import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import argparse
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src"), str(ROOT / "scripts")]

import numpy as np
import torch
from PIL import Image

import rnp
from demo_allocator import Allocator
from gainnet.data.labels import decode_inria
from gainnet.data.thumbnail import downsample
from gainnet.evaluation.segment import tile_logits
from gainnet.signals.baselines import tile_statistics
from gainnet.train.runs import dataset_config, load_segmenter
from offline import model_args

Image.MAX_IMAGE_PIXELS = None
BASE_GFLOPS, TILE_GFLOPS = 375.624, 13.2172        # 2x pass at 5000 x 5000; one tile
OPERATING_BUDGET = 0.31                            # results/final_configs/inria_sbcf.yaml
RED, GREEN = "#E02020", np.array([93, 220, 58])


def checkpoint(run_id: str) -> Path:
    for base in (ROOT / "weights", ROOT / "checkpoints"):
        if (base / run_id / "best.pt").exists():
            return base / run_id
    raise SystemExit(f"weights/{run_id}/best.pt not found (see README.md, Trained weights)")


def pad_to_tiles(image: np.ndarray, core: int) -> np.ndarray:
    """Mirror-pad the bottom and right to a square whose side is a multiple of core."""
    height, width = image.shape[:2]
    side = math.ceil(max(height, width) / core) * core
    if (height, width) == (side, side):
        return image
    return np.pad(image, ((0, side - height), (0, side - width), (0, 0)), mode="symmetric")


def tiles_inside(boxes, height: int, width: int) -> list:
    """Indices of the tiles that contain at least one real (not padded) pixel."""
    return [i for i, box in enumerate(boxes) if box[2] < height and box[3] < width]


def building_iou(pred: np.ndarray, label: np.ndarray) -> float:
    p, y = pred == 1, label == 1
    union = (p | y).sum()
    return 100 * float((p & y).sum()) / float(union) if union else float("nan")


def read_label(path: Path, shape) -> np.ndarray:
    with Image.open(path) as im:
        mask = np.asarray(im)
    if mask.ndim == 3:
        mask = mask[..., 0]
    if mask.shape != shape:
        raise SystemExit(f"mask is {mask.shape[1]} x {mask.shape[0]}, image is "
                         f"{shape[1]} x {shape[0]}")
    return (mask > 0).astype(np.uint8) if mask.max() <= 1 else decode_inria(mask)[0]


class Pipeline:
    def __init__(self, budget: float, device: str):
        if device == "cuda" and not torch.cuda.is_available():
            raise SystemExit("no CUDA device: use --device cpu")
        self.device = device
        self.geometry = dataset_config({"dataset": "inria"})
        self.base = load_segmenter(checkpoint("inria_dense2x_coarse"), self.geometry, False,
                                   device, **model_args())
        self.refiner = load_segmenter(checkpoint("inria_gate0_refiner_nocontext"),
                                      self.geometry, False, device, **model_args())
        self.allocator = Allocator(ROOT / "results" / "final_configs"
                                   / "inria_sbcf_allocator.npz", budget)
        if device == "cuda":                # one-off CUDA start-up, so the timing is typical
            with torch.no_grad():
                rnp.decode(self.base, rnp.encode(self.base,
                                                 torch.zeros(3, 2048, 2048, device=device)))
                rnp.refine(self.refiner, np.zeros((500, 500, 3), np.uint8),
                           [(0, 0, 0, 0, 500, 500)] * 8, range(8), self.geometry, device)
            torch.cuda.synchronize()

    @torch.no_grad()
    def run(self, image: np.ndarray) -> dict:
        height, width = image.shape[:2]
        core = self.geometry["tile_core"]
        padded = pad_to_tiles(image, core)
        side = padded.shape[0]
        geometry = {**self.geometry, "image_size": side}
        boxes = rnp.boxes_of(geometry)
        inside = tiles_inside(boxes, height, width)

        full = torch.from_numpy(padded.copy()).to(self.device).permute(2, 0, 1).float() / 255
        thumbnail = downsample(full, round(side * 2048 / 5000))
        del full
        logits, features = rnp.decode(self.base, rnp.encode(self.base, thumbnail),
                                      keep_features=True)
        tiles, scores = [], []
        for i, box in enumerate(boxes):
            tile = tile_logits(logits, box, geometry)
            tiles.append(tile.argmax(0).to(torch.uint8))
            if i in inside:
                scores.append(tile_statistics(tile.softmax(0))["entropy_q90"])
        base_pred = torch.stack(tiles)
        # image features for the controller: only the part that covers the real image
        fh = max(round(features.shape[1] * height / side), 1)
        fw = max(round(features.shape[2] * width / side), 1)
        picked = self.allocator.choose(torch.stack(scores).cpu().numpy(),
                                       features[:, :fh, :fw].mean((1, 2)).cpu().numpy())
        chosen = [inside[i] for i in picked]
        refined = rnp.refine(self.refiner, padded, boxes, chosen, geometry, self.device)
        final = rnp.compose(base_pred, refined, chosen)

        n = side // core

        def to_map(x):
            whole = x.reshape(n, n, core, core).permute(0, 2, 1, 3).reshape(side, side)
            return whole[:height, :width].cpu().numpy()

        return {"coarse": to_map(base_pred), "final": to_map(final),
                "boxes": [boxes[i] for i in chosen], "tiles": len(inside),
                "gflops": BASE_GFLOPS * (side / 5000) ** 2 + TILE_GFLOPS * len(chosen)}


def save_figure(path: Path, image, result, title: str, show: bool):
    import matplotlib

    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    height, width = image.shape[:2]
    step = max(max(height, width) // 1250, 1)
    small, final = image[::step, ::step], result["final"][::step, ::step]
    overlay = small.copy()
    overlay[final == 1] = (0.45 * overlay[final == 1] + 0.55 * GREEN).astype(np.uint8)
    panels = [("input", small, None),
              ("coarse prediction (2x)", result["coarse"][::step, ::step], "gray"),
              (f"{len(result['boxes'])} refined tiles outlined", small, None),
              ("final mask overlay (SB-CF)", overlay, None)]
    figure, axes = plt.subplots(1, 4, figsize=(20, 20 / 4 * min(height / width, 2) + 0.9))
    for ax, (name, array, cmap) in zip(axes, panels):
        ax.imshow(array, cmap=cmap, vmin=0 if cmap else None, vmax=1 if cmap else None,
                  interpolation="nearest")
        ax.set_title(name, fontsize=11)
        ax.axis("off")
    for _, _, y0, x0, y1, x1 in result["boxes"]:
        y1, x1 = min(y1, height), min(x1, width)
        axes[2].add_patch(Rectangle((x0 / step, y0 / step), (x1 - x0) / step, (y1 - y0) / step,
                                    fill=False, ec=RED, lw=1.5))
    figure.suptitle(title, fontsize=12)
    figure.tight_layout()
    figure.savefig(path, dpi=110)
    if show:
        plt.show()
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("image", type=Path, help="aerial image: TIFF, JPG or PNG")
    parser.add_argument("--gt", type=Path, help="building mask of the same size")
    parser.add_argument("--budget", type=float, default=OPERATING_BUDGET,
                        help="target share of tiles to refine (default: the frozen 0.31)")
    parser.add_argument("--device", choices=["cuda", "cpu"],
                        default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", type=Path, default=ROOT / "demo_out")
    parser.add_argument("--show", action="store_true", help="also open the figure in a window")
    args = parser.parse_args()
    if not 0 <= args.budget <= 1:
        parser.error("--budget is a share between 0 and 1")
    for path in (args.image, args.gt):
        if path and not path.is_file():
            parser.error(f"no such file: {path}")
    torch.set_num_threads(min(32, os.cpu_count() or 8))

    started = time.perf_counter()
    pipeline = Pipeline(args.budget, args.device)
    load_seconds = time.perf_counter() - started

    clock = time.perf_counter()
    with Image.open(args.image) as im:
        image = np.asarray(im.convert("RGB"))
    label = read_label(args.gt, image.shape[:2]) if args.gt else None
    read_seconds = time.perf_counter() - clock

    clock = time.perf_counter()
    result = pipeline.run(image)            # ends with the maps on the CPU: GPU work is done
    run_seconds = time.perf_counter() - clock

    height, width = image.shape[:2]
    summary = (f"{len(result['boxes'])} of {result['tiles']} tiles refined  |  "
               f"{result['gflops']:.0f} GFLOPs  |  {run_seconds:.2f} s")
    print(f"image: {args.image.name}, {width} x {height} px, device {args.device}")
    print(f"tiles refined: {len(result['boxes'])} of {result['tiles']} "
          f"(budget target {args.budget:g})")
    print(f"GFLOPs: {result['gflops']:.0f}")
    print(f"wall-clock: {run_seconds:.2f} s for the pipeline "
          f"(model loading {load_seconds:.2f} s, reading files {read_seconds:.2f} s extra)")
    title = f"{args.image.name}  |  {summary}"
    if label is not None:
        a, b = building_iou(result["coarse"], label), building_iou(result["final"], label)
        print(f"building IoU: coarse {a:.2f}, SB-CF {b:.2f} ({b - a:+.2f})")
        title += f"\nbuilding IoU: coarse {a:.2f}, SB-CF {b:.2f}"

    args.out.mkdir(parents=True, exist_ok=True)
    target = args.out / f"{args.image.stem}_sbcf.png"
    save_figure(target, image, result, title, args.show)
    print(f"saved: {target}")
    print(f"total, start of loading to saved figure: {time.perf_counter() - started:.2f} s")


if __name__ == "__main__":
    main()
