"""Build the synthetic gain table (development only, never reported)."""
import argparse

from gainnet.tables.schema import save_table
from gainnet.tables.synthetic import make_synthetic
from gainnet.utils import ROOT, load_config, set_seed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=ROOT / "configs" / "synthetic.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    scalars, arrays = make_synthetic(cfg)
    out = ROOT / cfg["output_dir"]
    save_table(out, cfg["dataset"], cfg["split"], scalars, arrays, cfg["n_classes"])
    print(f"{len(scalars)} tiles -> {out}")
    print(f"damage fraction {scalars['damage'].mean():.3f}, help fraction {scalars['help'].mean():.3f}")
    print(scalars[["gain", "entropy_mean", "residual_energy_mean"]].corr("spearman").round(3))


if __name__ == "__main__":
    main()
