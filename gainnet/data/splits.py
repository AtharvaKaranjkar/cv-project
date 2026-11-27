"""Split definitions and the no-overlap check (PLAN.md Section 4)."""
import json
from pathlib import Path

import numpy as np


def inria_splits(cfg: dict) -> dict:
    splits = {}
    for name, (first, last) in cfg["splits"].items():
        splits[name] = [f"{city}{i}" for city in cfg["seen_cities"]
                        for i in range(first, last + 1)]
    splits["test-unseen"] = [f"{city}{i}" for city in cfg["unseen_cities"]
                             for i in range(1, cfg["images_per_city"] + 1)]
    return splits


def deepglobe_splits(image_ids, sizes: dict, seed: int) -> dict:
    ids = sorted(str(i) for i in image_ids)
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate image ids")
    if len(ids) != sum(sizes.values()):
        raise ValueError(f"expected {sum(sizes.values())} images, got {len(ids)}")
    order = np.random.default_rng(seed).permutation(len(ids))
    splits, start = {}, 0
    for name, n in sizes.items():
        splits[name] = sorted(ids[i] for i in order[start:start + n])
        start += n
    return splits


def assert_disjoint(splits: dict) -> None:
    seen = {}
    for name, ids in splits.items():
        for image_id in ids:
            if image_id in seen:
                raise AssertionError(f"{image_id} is in both {seen[image_id]} and {name}")
            seen[image_id] = name


def save_splits(splits: dict, path) -> None:
    assert_disjoint(splits)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(splits, indent=1) + "\n", encoding="utf-8")
