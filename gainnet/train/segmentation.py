"""Resumable training of the coarse model and the refiner (PLAN.md Section 7.1).

Every random choice of a batch depends only on (seed, iteration), so a resumed run
sees the same data as an uninterrupted one.
"""
import numpy as np
import torch
import torch.nn.functional as F

from gainnet.data.images import sample_region
from gainnet.evaluation.segment import autocast, coarse_forward, validate_coarse, validate_refiner
from gainnet.evaluation.statistics import iou_metric
from gainnet.train.checkpoint import Trainable, train_loop

IGNORE = 255


def lr_factor(step: int, total: int, warmup: int, power: float = 1.0) -> float:
    """Linear warm-up then polynomial decay."""
    if step < warmup:
        return (step + 1) / warmup
    return max(1 - (step - warmup) / max(total - warmup, 1), 0.0) ** power


def geometric(rng, *tensors):
    """The same random flips and 90-degree rotation for every (..., H, W) tensor."""
    flip_h, flip_v, turns = rng.random() < 0.5, rng.random() < 0.5, int(rng.integers(4))
    out = []
    for t in tensors:
        if flip_h:
            t = t.flip(-1)
        if flip_v:
            t = t.flip(-2)
        out.append(torch.rot90(t, turns, (-2, -1)))
    return out


def colour_jitter(rng, image, strength: float):
    brightness, contrast, saturation = 1 + rng.uniform(-strength, strength, 3)
    image = image * float(brightness)
    image = (image - image.mean()) * float(contrast) + image.mean()
    grey = image.mean(0, keepdim=True)
    return (grey + (image - grey) * float(saturation)).clamp(0, 1)


def context_dropout(rng, context, probability: float, sigma: float):
    """Uniform probabilities with some chance, otherwise light noise and renormalise."""
    if rng.random() < probability:
        return torch.full_like(context, 1 / context.shape[0])
    noise = torch.from_numpy(rng.standard_normal(context.shape).astype(np.float32))
    noisy = (context + sigma * noise.to(context.device)).clamp(min=1e-6)
    return noisy / noisy.sum(0, keepdim=True)


class CoarseData:
    def __init__(self, store, ids, long_side: int):
        self.items = [((store.thumbnail(i, long_side) * 255).round().byte(),
                       store.thumbnail_label(i, long_side)) for i in ids]

    def batch(self, rng, cfg):
        images, labels = [], []
        for k in rng.integers(len(self.items), size=cfg["batch_size"]):
            image, label = self.items[k]
            image = colour_jitter(rng, image.float() / 255, cfg["colour_jitter"])
            image, label = geometric(rng, image, label)
            size = cfg.get("crop")
            if size:
                y = int(rng.integers(image.shape[-2] - size + 1))
                x = int(rng.integers(image.shape[-1] - size + 1))
                image, label = image[:, y:y + size, x:x + size], label[y:y + size, x:x + size]
            images.append(image)
            labels.append(label)
        return torch.stack(images), torch.stack(labels), None


class RefinerData:
    """Random full-resolution crops; a set share is centred near a building pixel."""

    def __init__(self, store, ids, geometry, coarse=None, long_side=None, device="cpu"):
        self.store, self.ids, self.geometry = store, list(ids), geometry
        self.size = geometry["tile_core"] + 2 * geometry["border"]
        # building-centred crops exist only where there is a building class (7.1)
        has_buildings = "building" in geometry.get("classes", ["building"])
        self.positives = [np.flatnonzero(store.labels[i] == 1).astype(np.int64) if has_buildings
                          else np.empty(0, np.int64) for i in self.ids]
        self.context = None
        if coarse is not None:
            coarse.eval()
            self.context = [coarse_forward(coarse, store.thumbnail(i, long_side, device))[0]
                            .softmax(0).cpu() for i in self.ids]

    def _corner(self, rng, k, positive: bool):
        n, size, border = self.geometry["image_size"], self.size, self.geometry["border"]
        low, high = -border, n + border - size
        if positive and len(self.positives[k]):
            y, x = divmod(int(rng.choice(self.positives[k])), n)
            return (int(np.clip(y - rng.integers(size), low, high)),
                    int(np.clip(x - rng.integers(size), low, high)))
        return int(rng.integers(low, high + 1)), int(rng.integers(low, high + 1))

    def _crop(self, array, y0, x0, fill=None):
        n = array.shape[0]
        ys = np.clip(np.arange(y0, y0 + self.size), 0, n - 1)
        xs = np.clip(np.arange(x0, x0 + self.size), 0, n - 1)
        out = array[ys[:, None], xs]
        if fill is not None:
            outside_y = (np.arange(y0, y0 + self.size) < 0) | (np.arange(y0, y0 + self.size) >= n)
            outside_x = (np.arange(x0, x0 + self.size) < 0) | (np.arange(x0, x0 + self.size) >= n)
            out[outside_y, :] = fill
            out[:, outside_x] = fill
        return out

    def batch(self, rng, cfg):
        images, labels, contexts = [], [], []
        n_positive = int(np.ceil(cfg["positive_fraction"] * cfg["batch_size"]))
        for slot in range(cfg["batch_size"]):
            candidates = [k for k, p in enumerate(self.positives) if len(p)]
            positive = slot < n_positive and bool(candidates)
            k = int(rng.choice(candidates)) if positive else int(rng.integers(len(self.ids)))
            y0, x0 = self._corner(rng, k, positive)
            image_id = self.ids[k]
            image = torch.from_numpy(self._crop(self.store.images[image_id], y0, x0))
            image = colour_jitter(rng, image.permute(2, 0, 1).float() / 255, cfg["colour_jitter"])
            label = torch.from_numpy(
                self._crop(self.store.labels[image_id], y0, x0, fill=IGNORE)).long()
            if self.context is None:
                image, label = geometric(rng, image, label)
            else:
                context = sample_region(self.context[k], (y0, x0, y0 + self.size, x0 + self.size),
                                        self.geometry["image_size"], self.size // 4)
                image, label, context = geometric(rng, image, label, context)
                contexts.append(context_dropout(rng, context, cfg["context_dropout"],
                                                cfg["context_noise"]))
            images.append(image)
            labels.append(label)
        return torch.stack(images), torch.stack(labels), torch.stack(contexts) if contexts else None


def score(matrix: np.ndarray, metric: str) -> float:
    """Percent IoU: 'building' (class 1) or 'miou'."""
    return float(iou_metric(matrix, 1 if metric == "building" else None))


def train_segmenter(model, data, cfg, geometry, store, val_ids, run_dir, device,
                    log=None, coarse=None) -> int:
    """cfg: the training section of a segmenter config."""
    model.to(device).train()
    optimiser = torch.optim.AdamW(model.parameter_groups(cfg["encoder_lr"], cfg["decoder_lr"]),
                                  weight_decay=cfg["weight_decay"])
    total = cfg["iterations"]
    warmup = min(cfg["warmup_iterations"], max(total // 10, 1))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimiser, lambda s: lr_factor(s, total, warmup, cfg["poly_power"]))
    scaler = torch.amp.GradScaler("cuda", enabled=torch.device(device).type == "cuda")

    def step(iteration):
        rng = np.random.default_rng([cfg["seed"], iteration])
        images, labels, context = data.batch(rng, cfg)
        images, labels = images.to(device), labels.to(device)
        context = context.to(device) if context is not None else None
        optimiser.zero_grad(set_to_none=True)
        with autocast(device):
            logits, _ = model(images, context)
        logits = F.interpolate(logits.float(), size=labels.shape[-2:], mode="bilinear",
                               align_corners=False)
        loss = F.cross_entropy(logits, labels, ignore_index=IGNORE)
        scaler.scale(loss).backward()
        scaler.step(optimiser)
        scaler.update()
        scheduler.step()
        return loss.detach()

    def validate():
        if isinstance(data, CoarseData):
            matrix = validate_coarse(model, store, val_ids, geometry,
                                     cfg["thumbnail_long_side"], device)
        else:
            matrix = validate_refiner(model, store, val_ids, geometry, device, coarse,
                                      cfg.get("thumbnail_long_side"), cfg["batch_size"])
        return score(matrix, cfg["metric"])

    trainable = Trainable(model, optimiser, scheduler, scaler)
    return train_loop(run_dir, trainable, step, total, every=cfg["checkpoint_every"], log=log,
                      validate_fn=validate)
