"""Build the SegFormer-B0 models without any download.

The released checkpoints hold every weight, so the ImageNet weights are only needed for
training. `model_args()` is passed to load_segmenter / Pipeline.
"""
from transformers import SegformerConfig


def model_args() -> dict:
    return {"pretrained": None, "config": SegformerConfig()}
