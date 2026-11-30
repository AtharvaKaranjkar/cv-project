"""Live demo: SB-CF (or RnP) on one image or a folder. Offline; no training, no download.

    python demo.py --image data/inria/images/vienna29.tif --budget 0.2 --method sbcf
    python demo.py --folder demo_images --gt data/inria/gt --device cuda
Window: input | 2x prediction | selected tiles over the final map | final map.
In folder mode press any key (or click) for the next image, q to quit.
Second freeze, designed after the first test run. RnP failed its gate (Gate 4): it is
included for demonstration only.
"""
import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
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
BASE_GFLOPS, TILE_GFLOPS, DECODER_GFLOPS = 375.624, 13.2172, 74.2224    # at 5000 x 5000
SUFFIXES = {".tif", ".tiff", ".png", ".jpg", ".jpeg"}
RED = "#B3261E"


def checkpoint(run_id):
    for base in (ROOT / "checkpoints", ROOT / "release" / "checkpoints"):
        if (base / run_id / "best.pt").exists():
            return base / run_id
    raise SystemExit(f"checkpoint {run_id}/best.pt not found (see README.md, release)")


class Demo:
    def __init__(self, method, budget, device):
        if device == "cuda" and not torch.cuda.is_available():
            raise SystemExit("no CUDA device: use --device cpu")
        self.method, self.device = method, device
        self.geometry = dataset_config({"dataset": "inria"})
        started = time.perf_counter()
        self.base = load_segmenter(checkpoint("inria_dense2x_coarse"), self.geometry, False,
                                   device, **model_args())
        self.refiner = load_segmenter(checkpoint("inria_gate0_refiner_nocontext"), self.geometry,
                                      False, device, **model_args())
        self.allocator = Allocator(ROOT / "results" / "final_configs"
                                   / "inria_sbcf_allocator.npz", budget)
        self.config = json.loads((ROOT / "results" / "second_freeze" / "rnp_chosen.json")
                                 .read_text(encoding="utf-8"))
        if device == "cuda":            # one-off CUDA start-up, so the first image is typical
            with torch.no_grad():
                hidden = rnp.encode(self.base, torch.zeros(3, 2048, 2048, device=device))
                rnp.decode(self.base, hidden)
                blank = np.zeros((500, 500, 3), np.uint8)
                rnp.refine(self.refiner, blank, [(0, 0, 0, 0, 500, 500)] * 8, range(8),
                           self.geometry, device)
            torch.cuda.synchronize()
        self.load_seconds = time.perf_counter() - started

    def clock(self):
        if self.device == "cuda":
            torch.cuda.synchronize()
        return time.perf_counter()

    def run(self, image: np.ndarray) -> dict:
        size = image.shape[0]
        core = self.geometry["tile_core"]
        if image.shape[0] != image.shape[1] or size % core:
            raise SystemExit(f"the demo needs a square image with sides a multiple of {core} px "
                             f"(Inria: 5000); got {image.shape[1]} x {image.shape[0]}")
        geometry = {**self.geometry, "image_size": size}
        boxes = rnp.boxes_of(geometry)
        times, t = {}, self.clock()

        def stage(name):
            nonlocal t
            now = self.clock()
            times[name] = now - t
            t = now

        with torch.no_grad():
            full = torch.from_numpy(image.copy()).to(self.device).permute(2, 0, 1).float() / 255
            thumbnail = downsample(full, round(size * 2048 / 5000))
            del full
            hidden = rnp.encode(self.base, thumbnail)
            logits, features = rnp.decode(self.base, hidden, keep_features=True)
            stage("2x pass")
            tiles, scores = [], []
            for box in boxes:
                tile = tile_logits(logits, box, geometry)
                tiles.append(tile.argmax(0).to(torch.uint8))
                scores.append(tile_statistics(tile.softmax(0))["entropy_q90"])
            base_pred = torch.stack(tiles)
            chosen = self.allocator.choose(torch.stack(scores).cpu().numpy(),
                                           features.mean((1, 2)).cpu().numpy())
            stage("score and choose tiles")
            refined = rnp.refine(self.refiner, image, boxes, chosen, geometry, self.device)
            stage("refine")
        if self.method == "rnp":
            final = rnp.propagate(self.base, hidden, logits, base_pred, refined, chosen, boxes,
                                  geometry, self.config)
            stage("adapt decoder and propagate")
        else:
            final = rnp.compose(base_pred, refined, chosen)
            stage("compose")
        n = size // core

        def to_map(x):
            return x.reshape(n, n, core, core).permute(0, 2, 1, 3).reshape(size, size).cpu().numpy()

        scale = (size / 5000) ** 2
        gflops = BASE_GFLOPS * scale + TILE_GFLOPS * len(chosen)
        if self.method == "rnp" and chosen:
            gflops += rnp.adaptation_gflops(DECODER_GFLOPS * scale, self.config["S"])
        return {"base": to_map(base_pred), "final": to_map(final), "chosen": chosen,
                "boxes": boxes, "times": times, "gflops": gflops}


def building_iou(pred, label):
    valid = label != 255
    p, y = (pred == 1) & valid, (label == 1) & valid
    union = (p | y).sum()
    return 100 * (p & y).sum() / union if union else float("nan")


def read_label(gt, image_path):
    if gt is None:
        return None
    path = Path(gt)
    if path.is_dir():
        found = [p for p in path.glob(image_path.stem + ".*") if p.suffix.lower() in SUFFIXES]
        if not found:
            print(f"  no ground truth for {image_path.name} in {path}")
            return None
        path = found[0]
    with Image.open(path) as im:
        return decode_inria(np.asarray(im))[0]


def draw(figure, image, result, title):
    figure.clear()
    step = max(image.shape[0] // 1250, 1)
    small = image[::step, ::step]
    axes = figure.subplots(2, 2).ravel()
    final = result["final"][::step, ::step]
    over = small.copy()
    over[final == 1] = (0.45 * over[final == 1] + 0.55 * np.array([93, 170, 58])).astype(np.uint8)
    panels = [("input", small, None), ("2x prediction", result["base"][::step, ::step], "gray"),
              (f"{len(result['chosen'])} tiles refined (red), final map overlaid", over, None),
              ("final map", final, "gray")]
    for ax, (name, array, cmap) in zip(axes, panels):
        ax.imshow(array, cmap=cmap, vmin=0 if cmap else None, vmax=1 if cmap else None,
                  interpolation="nearest")
        ax.set_title(name, fontsize=10)
        ax.axis("off")
    for i in result["chosen"]:
        _, _, y0, x0, y1, x1 = result["boxes"][i]
        from matplotlib.patches import Rectangle

        axes[2].add_patch(Rectangle((x0 / step, y0 / step), (x1 - x0) / step, (y1 - y0) / step,
                                    fill=False, ec=RED, lw=1.5))
    figure.suptitle(title, fontsize=11)
    figure.tight_layout()


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--image", type=Path)
    source.add_argument("--folder", type=Path)
    parser.add_argument("--budget", type=float, default=0.2,
                        help="target share of tiles to refine (0 to 0.6)")
    parser.add_argument("--method", choices=["sbcf", "rnp"], default="sbcf")
    parser.add_argument("--device", choices=["cuda", "cpu"],
                        default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--gt", type=Path, help="mask file, or folder with same-named masks")
    parser.add_argument("--save", type=Path, help="also save each window as PNG in this folder")
    parser.add_argument("--no-show", action="store_true", help="no window (for testing)")
    parser.add_argument("--threads", type=int, default=min(32, os.cpu_count() or 8),
                        help="CPU threads")
    args = parser.parse_args()
    if not 0 <= args.budget <= 1:
        parser.error("--budget is a share between 0 and 1")
    torch.set_num_threads(args.threads)

    import matplotlib

    if args.no_show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    paths = ([args.image] if args.image else
             sorted(p for p in args.folder.iterdir() if p.suffix.lower() in SUFFIXES))
    if not paths:
        raise SystemExit(f"no images in {args.folder}")
    demo = Demo(args.method, args.budget, args.device)
    print(f"models loaded once in {demo.load_seconds:.2f} s on {args.device} (includes GPU warm-up)")
    if args.method == "rnp":
        print("note: RnP failed Gate 4 (no gain over SB-CF); shown for demonstration only")
    figure = plt.figure(figsize=(10.5, 10.5))
    for number, path in enumerate(paths, 1):
        started = time.perf_counter()
        with Image.open(path) as im:
            image = np.asarray(im.convert("RGB"))
        label = read_label(args.gt, path)
        read_seconds = time.perf_counter() - started
        result = demo.run(image)
        total = sum(result["times"].values())
        lines = [f"[{number}/{len(paths)}] {path.name}: {args.method}, budget {args.budget:g}: "
                 f"{len(result['chosen'])} of {len(result['boxes'])} tiles refined, "
                 f"{result['gflops']:.0f} GFLOPs",
                 "  " + ", ".join(f"{k} {v:.2f} s" for k, v in result["times"].items())
                 + f"; total {total:.2f} s (reading files {read_seconds:.2f} s extra)"]
        title = (f"{path.name}  |  {args.method}  |  {len(result['chosen'])} tiles  |  "
                 f"{result['gflops']:.0f} GFLOPs  |  {total:.2f} s")
        if label is not None:
            a, b = building_iou(result["base"], label), building_iou(result["final"], label)
            lines.append(f"  building IoU: 2x {a:.2f}, final {b:.2f} ({b - a:+.2f})")
            title += f"\nbuilding IoU: 2x {a:.2f}, final {b:.2f}"
        print("\n".join(lines), flush=True)
        draw(figure, image, result, title)
        if args.save:
            args.save.mkdir(parents=True, exist_ok=True)
            figure.savefig(args.save / f"{path.stem}_{args.method}.png", dpi=130)
        if args.no_show:
            continue
        if args.folder is None:
            plt.show()
        else:
            plt.show(block=False)
            figure.canvas.draw_idle()
            print("  press a key for the next image (q quits)")
            keys = []
            handle = figure.canvas.mpl_connect("key_press_event", lambda e: keys.append(e.key))
            pressed = None
            while pressed is None and plt.fignum_exists(figure.number):
                pressed = figure.waitforbuttonpress(timeout=1)
            if not plt.fignum_exists(figure.number):
                break
            figure.canvas.mpl_disconnect(handle)
            if "q" in keys:
                break


if __name__ == "__main__":
    main()
