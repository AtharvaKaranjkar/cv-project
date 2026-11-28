"""Image store, split resolution and coordinate-exact resampling."""
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from gainnet.data.labels import decode_deepglobe, decode_inria
from gainnet.data.thumbnail import downsample, thumbnail_size
from gainnet.utils import ROOT, load_config

Image.MAX_IMAGE_PIXELS = None


def city_of(image_id: str) -> str:
    return image_id.rstrip("0123456789")


def resolve_ids(spec, splits_file, allow_test: bool = False) -> list:
    """spec: split name, list of split names, or {"ids": [...]}. Test ids are refused."""
    splits = json.loads(Path(splits_file).read_text(encoding="utf-8"))
    test_ids = {i for name, ids in splits.items() if name.startswith("test") for i in ids}
    if isinstance(spec, dict):
        ids = list(spec["ids"])
    else:
        names = [spec] if isinstance(spec, str) else spec
        ids = [i for name in names for i in splits[name]]
    if not allow_test and test_ids.intersection(ids):
        raise PermissionError("test images may only be used in the final test run (Section 14)")
    return ids


class ImageStore:
    """Decoded RGB images and label maps held in RAM. Subclasses define read()."""

    def __init__(self, root, ids):
        self.root, self.ids = Path(root), list(ids)
        with ThreadPoolExecutor(8) as pool:         # results keep the order of ids
            loaded = list(pool.map(self.read, self.ids))
        self.images = {i: image for i, (image, _) in zip(self.ids, loaded)}
        self.labels = {i: label for i, (_, label) in zip(self.ids, loaded)}

    def read(self, image_id: str):
        raise NotImplementedError

    def tensor(self, image_id: str, device="cpu") -> torch.Tensor:
        """(3, H, W) float in [0, 1]."""
        array = torch.from_numpy(self.images[image_id].copy()).to(device)
        return array.permute(2, 0, 1).float() / 255

    def thumbnail(self, image_id: str, long_side: int, device="cpu") -> torch.Tensor:
        return downsample(self.tensor(image_id, device), long_side)

    def thumbnail_label(self, image_id: str, long_side: int) -> torch.Tensor:
        label = torch.from_numpy(self.labels[image_id].copy())
        size = thumbnail_size(*label.shape, long_side)
        return F.interpolate(label[None, None].float(), size=size, mode="nearest-exact")[0, 0].long()


class InriaStore(ImageStore):
    """Files are <root>/{images,gt}/<id>.tif."""

    def read(self, image_id):
        with Image.open(self.root / "images" / f"{image_id}.tif") as im:
            image = np.asarray(im.convert("RGB"))
        with Image.open(self.root / "gt" / f"{image_id}.tif") as im:
            label, _ = decode_inria(np.asarray(im))
        return image, label


class DeepGlobeStore(ImageStore):
    """Files are <root>/<id>_sat.jpg and <root>/<id>_mask.png."""

    def read(self, image_id):
        cfg = load_config(ROOT / "configs" / "datasets.yaml")["deepglobe"]
        with Image.open(self.root / f"{image_id}_sat.jpg") as im:
            image = np.asarray(im.convert("RGB"))
        with Image.open(self.root / f"{image_id}_mask.png") as im:
            label, _ = decode_deepglobe(np.asarray(im.convert("RGB")), cfg["colours"],
                                        cfg["unknown_colour"], cfg["ignore_index"])
        return image, label


STORES = {"inria": InriaStore, "deepglobe": DeepGlobeStore}


def sample_region(maps: torch.Tensor, box, image_size: int, out_size: int) -> torch.Tensor:
    """Bilinear sample of a full-image region from low-resolution maps (C, h, w).

    box = (y0, x0, y1, x1) in full-image pixels; it may extend outside the image,
    where values are edge-replicated.
    """
    y0, x0, y1, x1 = box
    steps = (torch.arange(out_size, device=maps.device, dtype=torch.float32) + 0.5) / out_size
    ys = (y0 + steps * (y1 - y0)) / image_size * 2 - 1
    xs = (x0 + steps * (x1 - x0)) / image_size * 2 - 1
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    grid = torch.stack([gx, gy], dim=-1)[None]
    return F.grid_sample(maps[None].float(), grid, mode="bilinear", padding_mode="border",
                         align_corners=False)[0]
