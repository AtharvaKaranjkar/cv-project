"""SB-CF and RnP (Refine-and-Propagate) inference on one image.

Second freeze, designed after the first test run. Definitions: docs/gates.md (Gate 3, Gate 4).

SB-CF: the dense 2x model gives the base map; selected 500-px tiles are re-segmented by
the context-free refiner and their cores replace the base map. RnP additionally adapts the
2x decoder on this image, using the refiner output on the refined cores as supervision,
and applies the adapted decoder to every unrefined pixel. The decoder is reset afterwards.
"""
import torch
import torch.nn.functional as F

from gainnet.data.tiling import tile_boxes
from gainnet.evaluation.segment import autocast, refine_tiles, tile_logits

IGNORE = 255
UNREFINED_SHARE = 0.25      # share of unrefined cells used by the KL term in each step


# ------------------------------------------------------------------ base model

@torch.no_grad()
def encode(model, thumbnail):
    """2x encoder, run once per image: the four stage maps in float32."""
    x = (thumbnail[None] - model.mean) / model.std
    with autocast(thumbnail.device):
        out = model.net.segformer(pixel_values=x, output_hidden_states=True)
    return [h.float() for h in out.hidden_states]


def decode(model, hidden, keep_features: bool = False):
    """Decoder on cached stage maps -> logits (C, h, w) in float32.

    The same call makes the SB-CF base map and the adapted map, so with no adaptation
    the two are identical. keep_features also returns the pre-classifier features.
    """
    head = model.net.decode_head
    logits = head(hidden)[0]
    features, head.classifier.features = head.classifier.features, None
    return (logits, features[0]) if keep_features else logits


# ------------------------------------------------------------------ tiles

def boxes_of(geometry):
    return tile_boxes(geometry["image_size"], geometry["tile_core"])


@torch.no_grad()
def tile_predictions(logits, boxes, geometry) -> torch.Tensor:
    """(tiles, core, core) uint8 class map of every tile core from low-resolution logits."""
    return torch.stack([tile_logits(logits, b, geometry).argmax(0).to(torch.uint8)
                        for b in boxes])


@torch.no_grad()
def refine(refiner, image, boxes, indices, geometry, device, batch_size: int = 8) -> dict:
    """{tile index: class probabilities (C, core, core)} of the context-free refiner."""
    indices = [int(i) for i in indices]
    chosen = [boxes[i] for i in indices]
    out = {}
    for index, (_, logits) in zip(indices, refine_tiles(refiner, image, chosen, None, geometry,
                                                        device, batch_size)):
        out[index] = logits.softmax(0)
    return out


@torch.no_grad()
def compose(base_pred: torch.Tensor, refined: dict, selected) -> torch.Tensor:
    """Final map: refined cores keep the refiner output, everything else the given map.

    base_pred: (tiles, core, core) from the (adapted or frozen) 2x logits.
    refined: {index: probabilities}; selected: the tile indices to take from it.
    """
    out = base_pred.clone()
    for i in selected:
        out[int(i)] = refined[int(i)].argmax(0).to(torch.uint8)
    return out


# ------------------------------------------------------------------ adaptation targets

@torch.no_grad()
def grid_target(refined: dict, selected, boxes, image_size: int, grid):
    """Refiner probabilities on the 2x output grid.

    Returns (target (C, h, w), coverage (h, w)): the mean probability over the covered
    full-resolution pixels of each cell, and the share of the cell that is covered.
    """
    first = refined[int(selected[0])]
    classes, core = first.shape[0], first.shape[1]
    probs = first.new_zeros((classes, image_size, image_size))
    mask = first.new_zeros((image_size, image_size))
    for i in selected:
        _, _, y0, x0, y1, x1 = boxes[int(i)]
        probs[:, y0:y1, x0:x1] = refined[int(i)][:, :core, :core]
        mask[y0:y1, x0:x1] = 1
    coverage = F.adaptive_avg_pool2d(mask[None, None], grid)[0, 0]
    pooled = F.adaptive_avg_pool2d(probs[None], grid)[0]
    return pooled / coverage.clamp(min=1e-8), coverage


class Supervised:
    """Soft cross-entropy to the refiner on refined cells + beta x KL on unrefined cells."""

    def __init__(self, base_logits, target, coverage, tau: float, beta: float):
        self.target = target
        self.sup = (coverage >= 0.5) & (target.max(0).values >= tau)
        self.unrefined = torch.nonzero(coverage.flatten() == 0)[:, 0]
        self.base_logp = base_logits.detach().log_softmax(0)
        self.beta = beta

    def __call__(self, logits, generator):
        logp = logits.log_softmax(0)
        loss = None
        if bool(self.sup.any()):
            loss = -(self.target * logp).sum(0)[self.sup].mean()
        n = len(self.unrefined)
        if self.beta > 0 and n:
            take = max(int(UNREFINED_SHARE * n), 1)
            pick = self.unrefined[torch.randperm(n, generator=generator,
                                                 device=self.unrefined.device)[:take]]
            kl = (logp.exp() * (logp - self.base_logp)).sum(0).flatten()[pick].mean()
            loss = self.beta * kl if loss is None else loss + self.beta * kl
        return loss


def entropy_objective(logits, generator):
    """Control (iii), TENT-style: mean entropy over the whole 2x output."""
    logp = logits.log_softmax(0)
    return -(logp.exp() * logp).sum(0).mean()


# ------------------------------------------------------------------ adaptation

def adapted_parameters(model, params: str):
    head = model.net.decode_head
    if params == "classifier":
        return list(head.classifier.conv.parameters())
    if params == "decoder":
        return list(head.parameters())
    raise KeyError(params)


def adapt(model, hidden, objective, params: str, lr: float, steps, seed: int = 0) -> dict:
    """Adapt the decoder on one image -> {S: logits after S steps} for each S in `steps`.

    The encoder maps are fixed. Batch-norm statistics stay frozen (eval mode). The decoder
    weights are restored before returning, also after an error.
    """
    model.eval()
    head = model.net.decode_head
    backup = {k: v.detach().clone() for k, v in head.state_dict().items()}
    flags = [p.requires_grad for p in model.parameters()]
    out = {}
    try:
        for p in model.parameters():
            p.requires_grad_(False)
        chosen = adapted_parameters(model, params)
        for p in chosen:
            p.requires_grad_(True)
        optimiser = torch.optim.Adam(chosen, lr=lr)
        generator = torch.Generator(hidden[0].device).manual_seed(seed)
        if 0 in steps:
            with torch.no_grad():
                out[0] = decode(model, hidden)
        for step in range(1, max(steps) + 1):
            with torch.enable_grad():
                loss = objective(decode(model, hidden), generator)
                if loss is not None and loss.requires_grad:
                    optimiser.zero_grad(set_to_none=True)
                    loss.backward()
                    optimiser.step()
            if step in steps:
                with torch.no_grad():
                    out[step] = decode(model, hidden)
    finally:
        head.load_state_dict(backup)
        for p, flag in zip(model.parameters(), flags):
            p.requires_grad_(flag)
            p.grad = None
    return out


def propagate(model, hidden, base_logits, base_pred, refined, selected, boxes, geometry,
              cfg: dict, seed: int = 0, mode: str = "rnp"):
    """RnP (mode "rnp") or the entropy control (mode "tent") for one image.

    cfg: {S, lr, tau, beta, params}. Returns the final (tiles, core, core) map. With no
    selected tile, or S = 0, this is the SB-CF map.
    """
    selected = [int(i) for i in selected]
    if not selected or cfg["S"] == 0:
        return compose(base_pred, refined, selected)
    if mode == "rnp":
        target, coverage = grid_target(refined, selected, boxes, geometry["image_size"],
                                       base_logits.shape[-2:])
        objective = Supervised(base_logits, target, coverage, cfg["tau"], cfg["beta"])
    elif mode == "tent":
        objective = entropy_objective
    else:
        raise KeyError(mode)
    logits = adapt(model, hidden, objective, cfg["params"], cfg["lr"], [cfg["S"]], seed)[cfg["S"]]
    return compose(tile_predictions(logits, boxes, geometry), refined, selected)


# ------------------------------------------------------------------ scoring

def confusion_tiles(pred: torch.Tensor, label: torch.Tensor, classes: int) -> torch.Tensor:
    """(tiles, C, C) counts, rows = truth. pred, label: (tiles, core, core)."""
    out = []
    for p, y in zip(pred, label):
        keep = y != IGNORE
        index = classes * y[keep].long() + p[keep].long()
        out.append(torch.bincount(index, minlength=classes ** 2).reshape(classes, classes))
    return torch.stack(out)


def damage_counts(base_pred, final_pred, label, selected) -> dict:
    """Pixels outside the refined cores: valid, correct->wrong, wrong->correct."""
    keep = torch.ones(len(label), dtype=torch.bool, device=label.device)
    keep[[int(i) for i in selected]] = False
    y, b, f = label[keep], base_pred[keep], final_pred[keep]
    valid = y != IGNORE
    return {"unrefined_valid": int(valid.sum()),
            "damaged": int((valid & (b == y) & (f != y)).sum()),
            "fixed": int((valid & (b != y) & (f == y)).sum())}


def label_tiles(label, boxes, device) -> torch.Tensor:
    full = torch.from_numpy(label.copy()).to(device)
    return torch.stack([full[b[2]:b[4], b[3]:b[5]] for b in boxes])


# ------------------------------------------------------------------ cost

def decoder_gflops(model, hidden) -> float:
    """fvcore GFLOPs of one decoder forward at the cached feature sizes."""
    from fvcore.nn import FlopCountAnalysis

    head = model.net.decode_head

    class Decoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.head = head

        def forward(self, a, b, c, d):
            return self.head([a, b, c, d])

    analysis = FlopCountAnalysis(Decoder().eval(), tuple(torch.zeros_like(h) for h in hidden))
    analysis.unsupported_ops_warnings(False).uncalled_modules_warnings(False)
    with torch.no_grad():
        total = analysis.total() / 1e9
    head.classifier.features = None
    return float(total)


def adaptation_gflops(decoder: float, steps: int) -> float:
    """Gate 4 rule: decoder forward + backward (= 2 x forward) per step, plus one pass."""
    return (3 * steps + 1) * decoder if steps else 0.0
