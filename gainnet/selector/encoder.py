"""C2: two-stream gain-structured tile encoder (PLAN.md Section 3.7)."""
import torch
import torch.nn.functional as F
from torch import nn


def scalar_dim(n_classes: int) -> int:
    """Entropy mean / max / q90, margin, class histogram, edge density."""
    return 5 + n_classes


def _conv(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.ReLU(inplace=True))


class TileEncoder(nn.Module):
    def __init__(self, n_classes: int, feature_channels: int = 256, use_detail: bool = True,
                 embedding_dim: int = 128, projection_dim: int = 64,
                 use_features: bool = True):
        super().__init__()
        self.use_detail = use_detail
        self.semantic = nn.Sequential(_conv(n_classes + 1, 64), _conv(64, 64))
        # raw decoder features differ between segmenter pairs; they can be left out
        self.features = nn.Sequential(nn.Flatten(), nn.Linear(feature_channels * 16, 64),
                                      nn.ReLU(inplace=True)) if use_features else None
        self.detail = nn.Sequential(_conv(2, 32), _conv(32, 32)) if use_detail else None
        self.fuse = _conv(64 + (32 if use_detail else 0), 64)
        extra = (64 if use_features else 0) + scalar_dim(n_classes) + (8 if use_detail else 0)
        self.mlp = nn.Sequential(nn.Linear(64 + extra, embedding_dim), nn.ReLU(inplace=True),
                                 nn.Linear(embedding_dim, embedding_dim))
        self.map_head = nn.Conv2d(64, 2, 1)                 # fix and break logits
        self.projection = nn.Linear(embedding_dim, projection_dim)

    def forward(self, features, probs_entropy, scalars, detail_maps=None, histogram=None):
        maps = self.semantic(probs_entropy)
        if self.use_detail:
            maps = torch.cat([maps, self.detail(detail_maps)], dim=1)
        fused = self.fuse(maps)                             # joined at 16 x 16
        parts = [fused.mean((2, 3))]
        if self.features is not None:
            parts.append(self.features(features))
        parts.append(scalars)
        if self.use_detail:
            parts.append(histogram)
        embedding = self.mlp(torch.cat(parts, dim=1))
        return {"embedding": embedding, "map_logits": self.map_head(fused),
                "projection": F.normalize(self.projection(embedding), dim=1)}


def map_loss(map_logits, fix_map, break_map):
    """BCE against the unweighted fractions of fixed and broken pixels per cell."""
    target = torch.stack([fix_map, break_map], dim=1)
    return F.binary_cross_entropy_with_logits(map_logits, target)
