"""Coarse and refined inference. The prediction is always argmax of bilinear logits."""
import contextlib

import numpy as np
import torch

from gainnet.data.images import sample_region
from gainnet.data.tiling import crop_with_border, tile_boxes
from gainnet.tables.gain import confusion


def autocast(device):
    if torch.device(device).type == "cuda":
        return torch.autocast("cuda", dtype=torch.float16)
    return contextlib.nullcontext()


@torch.no_grad()
def coarse_forward(model, thumbnail):
    """thumbnail (3, h, w) -> (logits (C, h/4, w/4), features (F, h/4, w/4))."""
    with autocast(thumbnail.device):
        logits, features = model(thumbnail[None])
    return logits[0].float(), features[0].float()


@contextlib.contextmanager
def evaluating(*models):
    """Run every given model in eval mode, then restore the mode it had."""
    modes = [(m, m.training) for m in models if m is not None]
    for model, _ in modes:
        model.eval()
    try:
        yield
    finally:
        for model, mode in modes:
            model.train(mode)


def core_region(box):
    _, _, y0, x0, y1, x1 = box
    return y0, x0, y1, x1


def tile_logits(maps, box, geometry):
    """Coarse logits resampled onto one tile core at full resolution."""
    return sample_region(maps, core_region(box), geometry["image_size"], geometry["tile_core"])


@torch.no_grad()
def refine_tiles(model, image: np.ndarray, boxes, coarse_probs, geometry, device,
                 batch_size: int = 8):
    """Yield (box, refined logits on the core) for each tile.

    image: (H, W, 3) uint8. coarse_probs: (C, h, w) or None for context-free.
    """
    core, border = geometry["tile_core"], geometry["border"]
    size = core + 2 * border
    for start in range(0, len(boxes), batch_size):
        batch = boxes[start:start + batch_size]
        crops = np.stack([crop_with_border(image, b, border) for b in batch])
        x = torch.from_numpy(crops).to(device).permute(0, 3, 1, 2).float() / 255
        context = None
        if model.use_context:
            context = torch.stack([
                sample_region(coarse_probs, (b[2] - border, b[3] - border, b[4] + border,
                                             b[5] + border), geometry["image_size"], size // 4)
                for b in batch])
        with autocast(device):
            logits, _ = model(x, context)
        logits = torch.nn.functional.interpolate(logits.float(), size=(size, size),
                                                 mode="bilinear", align_corners=False)
        for box, out in zip(batch, logits):
            yield box, out[:, border:border + core, border:border + core]


def label_core(label, box):
    return label[box[2]:box[4], box[3]:box[5]]


@torch.no_grad()
def validate_coarse(model, store, ids, geometry, long_side, device) -> np.ndarray:
    """Summed full-resolution confusion matrix of the coarse model."""
    total = np.zeros((model.n_classes,) * 2, dtype=np.int64)
    boxes = tile_boxes(geometry["image_size"], geometry["tile_core"])
    with evaluating(model):
        for image_id in ids:
            logits, _ = coarse_forward(model, store.thumbnail(image_id, long_side, device))
            for box in boxes:
                pred = tile_logits(logits, box, geometry).argmax(0).cpu().numpy()
                total += confusion(label_core(store.labels[image_id], box), pred,
                                   model.n_classes)
    return total


@torch.no_grad()
def validate_refiner(model, store, ids, geometry, device, coarse=None, long_side=None,
                     batch_size: int = 8) -> np.ndarray:
    """Summed confusion matrix when every tile is refined."""
    total = np.zeros((model.n_classes,) * 2, dtype=np.int64)
    boxes = tile_boxes(geometry["image_size"], geometry["tile_core"])
    with evaluating(model, coarse):      # a coarse model in train mode would change the context
        for image_id in ids:
            probs = None
            if model.use_context:
                logits, _ = coarse_forward(coarse,
                                           store.thumbnail(image_id, long_side, device))
                probs = logits.softmax(0)
            for box, out in refine_tiles(model, store.images[image_id], boxes, probs,
                                         geometry, device, batch_size):
                total += confusion(label_core(store.labels[image_id], box),
                                   out.argmax(0).cpu().numpy(), model.n_classes)
    return total
