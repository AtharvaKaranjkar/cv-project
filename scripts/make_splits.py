"""Write splits/inria.json (and deepglobe.json once the images are present)."""
import argparse
from pathlib import Path

from gainnet.data.splits import deepglobe_splits, inria_splits, save_splits
from gainnet.utils import ROOT, load_config, set_seed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=ROOT / "configs" / "datasets.yaml")
    parser.add_argument("--deepglobe-dir", type=Path, help="folder with *_sat.jpg images")
    args = parser.parse_args()
    cfg = load_config(args.config)
    set_seed(cfg["deepglobe"]["split_seed"])

    splits = inria_splits(cfg["inria"])
    save_splits(splits, ROOT / "splits" / "inria.json")
    print("inria", {k: len(v) for k, v in splits.items()})

    if args.deepglobe_dir:
        ids = [p.name.removesuffix("_sat.jpg") for p in args.deepglobe_dir.glob("*_sat.jpg")]
        d = cfg["deepglobe"]
        splits = deepglobe_splits(ids, d["split_sizes"], d["split_seed"])
        save_splits(splits, ROOT / "splits" / "deepglobe.json")
        print("deepglobe", {k: len(v) for k, v in splits.items()})


if __name__ == "__main__":
    main()
