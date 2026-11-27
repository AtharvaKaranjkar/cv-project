"""Resumable gain-table writing: one shard per image, finished images are skipped."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from gainnet.tables.schema import save_table, validate
from gainnet.utils import atomic_write


class ShardWriter:
    """Shards of one (dataset, split) table.

    `fingerprint` must identify everything that determines the contents (config,
    checkpoint hashes). Resuming with a different one is refused, so shards from
    different models are never mixed.
    """

    def __init__(self, directory, dataset: str, split: str, n_classes: int, fingerprint: dict):
        self.root = Path(directory)
        self.dir = self.root / "shards" / f"{dataset}_{split}"
        self.dataset, self.split, self.n_classes = dataset, split, n_classes
        meta = self.dir / "fingerprint.json"
        text = json.dumps(fingerprint, sort_keys=True)
        if meta.exists():
            if meta.read_text(encoding="utf-8") != text:
                raise ValueError(f"{self.dir} was built with a different fingerprint")
        else:
            with atomic_write(meta) as tmp:
                tmp.write_text(text, encoding="utf-8")

    def _paths(self, image_id: str):
        return self.dir / f"{image_id}.parquet", self.dir / f"{image_id}.npz"

    def _load(self, image_id: str):
        parquet, npz = self._paths(image_id)
        with np.load(npz) as data:
            arrays = {k: data[k] for k in data.files}
        return pd.read_parquet(parquet), arrays

    def is_done(self, image_id: str) -> bool:
        """True only if both shard files exist and read back completely."""
        if not all(p.exists() for p in self._paths(image_id)):
            return False
        try:
            validate(*self._load(image_id), self.n_classes)
        except Exception:       # truncated or damaged: rebuild it
            return False
        return True

    def write(self, image_id: str, scalars: pd.DataFrame, arrays: dict) -> None:
        validate(scalars, arrays, self.n_classes)
        parquet, npz = self._paths(image_id)
        with atomic_write(npz) as tmp, open(tmp, "wb") as f:
            np.savez_compressed(f, **arrays)
        with atomic_write(parquet) as tmp:
            scalars.to_parquet(tmp, index=False)

    def merge(self, image_ids) -> None:
        """Combine shards, in the given order, into the final table."""
        missing = [i for i in image_ids if not self.is_done(i)]
        if missing:
            raise ValueError(f"{len(missing)} images not finished, e.g. {missing[:3]}")
        parts = [self._load(i) for i in image_ids]
        scalars = pd.concat([p[0] for p in parts], ignore_index=True)
        arrays = {k: np.concatenate([p[1][k] for p in parts]) for k in parts[0][1]}
        save_table(self.root, self.dataset, self.split, scalars, arrays, self.n_classes)
