"""C1: sampling-residual cue (PLAN.md Section 3.6). Runs on CPU or GPU."""
import math

import torch
import torch.nn.functional as F

from gainnet.data.thumbnail import upsample


def luminance(rgb: torch.Tensor) -> torch.Tensor:
    """(3, H, W) in [0, 1] -> (H, W)."""
    return 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]


def residual(image: torch.Tensor, thumbnail: torch.Tensor) -> torch.Tensor:
    """R = Y(I) - Y(I_hat)."""
    return luminance(image) - luminance(upsample(thumbnail, image.shape[-2:]))


def _filter(x: torch.Tensor, kernel: torch.Tensor) -> torch.Tensor:
    ph, pw = kernel.shape[0] // 2, kernel.shape[1] // 2
    x = F.pad(x[None, None], (pw, pw, ph, ph), mode="replicate")
    return F.conv2d(x, kernel[None, None])[0, 0]


def sobel(r: torch.Tensor):
    kx = r.new_tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]) / 8
    return _filter(r, kx), _filter(r, kx.t())


def gaussian_smooth(x: torch.Tensor, sigma: float) -> torch.Tensor:
    radius = int(math.ceil(3 * sigma))
    t = torch.arange(-radius, radius + 1, dtype=x.dtype, device=x.device)
    k = torch.exp(-t ** 2 / (2 * sigma ** 2))
    k = k / k.sum()
    return _filter(_filter(x, k[None, :]), k[:, None])


def pixel_maps(r: torch.Tensor, sigma: float, eps: float):
    """Per-pixel energy, coherence and Sobel gradients of the residual."""
    gx, gy = sobel(r)
    jxx = gaussian_smooth(gx * gx, sigma)
    jyy = gaussian_smooth(gy * gy, sigma)
    jxy = gaussian_smooth(gx * gy, sigma)
    # eigenvalue difference and sum of the 2x2 structure tensor
    diff = torch.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2)
    coherence = (diff / (jxx + jyy + eps)).clamp(0, 1)
    return r * r, coherence, gx, gy


def tile_descriptors(r: torch.Tensor, boxes, cell_grid: int = 16, tensor_sigma: float = 2.0,
                     orientation_bins: int = 8, eps: float = 1e-6):
    """Descriptors for every tile core.

    Filters run on the whole residual so tile edges create no artefacts.
    Returns energy (N, g, g), coherence (N, g, g), histogram (N, bins).
    Coherence is weighted by residual energy within each cell. The histogram
    covers unsigned orientation [0, pi), weighted by magnitude, and sums to 1.
    """
    energy, coherence, gx, gy = pixel_maps(r, tensor_sigma, eps)
    magnitude = torch.sqrt(gx * gx + gy * gy)
    angle = torch.remainder(torch.atan2(gy, gx), math.pi)
    bins = (angle / math.pi * orientation_bins).long().clamp(max=orientation_bins - 1)

    energies, coherences, histograms = [], [], []
    for _, _, y0, x0, y1, x1 in boxes:
        e = energy[y0:y1, x0:x1]
        pooled_e = F.adaptive_avg_pool2d(e[None, None], cell_grid)[0, 0]
        weighted = F.adaptive_avg_pool2d((e * coherence[y0:y1, x0:x1])[None, None], cell_grid)[0, 0]
        plain = F.adaptive_avg_pool2d(coherence[y0:y1, x0:x1][None, None], cell_grid)[0, 0]
        # cells with no residual energy fall back to the unweighted mean
        coh = torch.where(pooled_e > 1e-12, weighted / pooled_e.clamp(min=1e-12), plain)
        hist = torch.bincount(bins[y0:y1, x0:x1].flatten(),
                              weights=magnitude[y0:y1, x0:x1].flatten().double(),
                              minlength=orientation_bins)
        hist = hist / hist.sum().clamp(min=1e-12)
        energies.append(pooled_e)
        coherences.append(coh)
        histograms.append(hist.float())
    return torch.stack(energies), torch.stack(coherences), torch.stack(histograms)
