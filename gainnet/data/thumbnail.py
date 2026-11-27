"""Antialiased thumbnail and bicubic upsampling, on CPU or GPU."""
import torch
import torch.nn.functional as F


def thumbnail_size(height: int, width: int, long_side: int):
    scale = long_side / max(height, width)
    return round(height * scale), round(width * scale)


def downsample(image: torch.Tensor, long_side: int) -> torch.Tensor:
    """(C, H, W) float in [0, 1] -> antialiased bicubic thumbnail."""
    size = thumbnail_size(*image.shape[-2:], long_side)
    out = F.interpolate(image[None], size=size, mode="bicubic", align_corners=False,
                        antialias=True)
    return out[0].clamp(0, 1)


def upsample(thumbnail: torch.Tensor, size) -> torch.Tensor:
    out = F.interpolate(thumbnail[None], size=tuple(size), mode="bicubic", align_corners=False)
    return out[0].clamp(0, 1)
