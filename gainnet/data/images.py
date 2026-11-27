"""Image store, split resolution and coordinate-exact resampling."""
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from gainnet.data.labels import decode_inria
from gainnet.data.thumbnail import downsample, thumbnail_size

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


class InriaStore:
    """Decoded images and masks held in RAM; files are <root>/{images,gt}/<id>.tif."""

    def __init__(self, root, ids):
        self.ids = list(ids)
        self.images, self.labels = {}, {}
        for image_id in self.ids:
            with Image.open(Path(root) / "images" / f"{image_id}.tif") as im:
                self.images[image_id] = np.asarray(im.convert("RGB"))
            with Image.open(Path(root) / "gt" / f"{image_id}.tif") as im:
                self.labels[image_id], _ = decode_inria(np.asarray(im))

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
