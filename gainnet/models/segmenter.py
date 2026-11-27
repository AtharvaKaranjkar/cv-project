"""SegFormer-B0 coarse model and context-conditioned refiner (PLAN.md Section 3.3)."""
import torch
import torch.nn.functional as F
from torch import nn
from transformers import SegformerConfig, SegformerForSemanticSegmentation

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


class _Classifier(nn.Module):
    """Final 1 x 1 classifier; optionally concatenates coarse probabilities first."""

    def __init__(self, channels: int, n_classes: int, context_channels: int):
        super().__init__()
        self.context_channels = context_channels
        self.conv = nn.Conv2d(channels + context_channels, n_classes, 1)
        if context_channels:
            with torch.no_grad():
                self.conv.weight[:, channels:] = 0      # context starts with no effect
        self.context = None
        self.features = None

    def forward(self, x):
        self.features = x
        if self.context_channels:
            context = F.interpolate(self.context.to(x.dtype), size=x.shape[-2:],
                                    mode="bilinear", align_corners=False)
            x = torch.cat([x, context], dim=1)
        return self.conv(x)


class Segmenter(nn.Module):
    def __init__(self, n_classes: int, use_context: bool = False,
                 pretrained: str | None = "nvidia/mit-b0", config: SegformerConfig | None = None):
        super().__init__()
        self.n_classes, self.use_context = n_classes, use_context
        if pretrained:
            self.net = SegformerForSemanticSegmentation.from_pretrained(pretrained,
                                                                        num_labels=n_classes)
        else:
            config = config or SegformerConfig(num_labels=n_classes)
            config.num_labels = n_classes
            self.net = SegformerForSemanticSegmentation(config)
        channels = self.net.config.decoder_hidden_size
        self.net.decode_head.classifier = _Classifier(channels, n_classes,
                                                      n_classes if use_context else 0)
        self.register_buffer("mean", torch.tensor(MEAN)[None, :, None, None], persistent=False)
        self.register_buffer("std", torch.tensor(STD)[None, :, None, None], persistent=False)

    def forward(self, images, context=None):
        """images (N, 3, H, W) in [0, 1] -> (logits at 1/4 size, decoder features)."""
        head = self.net.decode_head.classifier
        if self.use_context:
            if context is None:         # no information: uniform probabilities
                context = images.new_full((len(images), self.n_classes, 8, 8), 1 / self.n_classes)
            head.context = context
        logits = self.net(pixel_values=(images - self.mean) / self.std).logits
        features, head.features, head.context = head.features, None, None
        return logits, features

    def parameter_groups(self, encoder_lr: float, decoder_lr: float):
        return [{"params": self.net.segformer.parameters(), "lr": encoder_lr},
                {"params": self.net.decode_head.parameters(), "lr": decoder_lr}]
