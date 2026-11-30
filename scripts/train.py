"""Train one segmenter of the project from its recorded run config.

    python scripts/train.py inria_dense2x_coarse

The config is results/run_configs/<run_id>.yaml, exactly as used. Rerunning resumes from
the latest checkpoint; a finished run is left alone. Needs the data, a GPU and (once) the
ImageNet weights nvidia/mit-b0 from Hugging Face. A refiner with context needs its coarse
model (coarse_run in the config) trained first.
"""
import argparse

from gainnet.train.runs import run_segmenter
from gainnet.utils import ROOT, load_config


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    names = sorted(p.stem for p in (ROOT / "results" / "run_configs").glob("*.yaml"))
    parser.add_argument("run_id", choices=names)
    run_id = parser.parse_args().run_id
    run_segmenter(load_config(ROOT / "results" / "run_configs" / f"{run_id}.yaml"))


if __name__ == "__main__":
    main()
