"""Rebuild the main result tables from checkpoints + raw data and compare with the repo.

    python scripts/reproduce_main_table.py --splits test     # the paper's test tables
    python scripts/reproduce_main_table.py --splits val      # same path on val only
    python scripts/reproduce_main_table.py --splits test --rehearse   # val images under
                                            # test names: runs the test path, reads no test image

Tables (see README.md):
  T1 dense points                      Inria
  T2 first freeze, matched allocation  Inria (coarse 1024 + context refiner)
  T3 context-free pipeline (E9)        Inria, post-test ablation
  T4 second freeze, SB-CF              Inria
  T5 first freeze, matched allocation  DeepGlobe
Everything is rebuilt under --out (default results/tmp/reproduce); nothing committed is
changed. Needs checkpoints/ (or release/ unzipped over the repository) and data/.
No download happens. Fitting uses fold-2 and val tables, which are rebuilt as well.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "src"))

import prefreeze as pf
import sbcf_alloc as sb
import second_freeze as sf
from offline import model_args
from gainnet.data.images import STORES, resolve_ids
from gainnet.evaluation.segment import validate_coarse, validate_refiner
from gainnet.evaluation.statistics import iou_metric
from gainnet.pipeline import Pipeline, _LazyStore
from gainnet.tables.builder import build_table, file_hash
from gainnet.tables.schema import load_table
from gainnet.tables.shards import ShardWriter
from gainnet.utils import ROOT, load_config, set_seed

CELLS = ["c00", "c01", "c10", "c11"]
TOLERANCE = 0.02        # IoU points; mixed-precision GPU results differ far less
SBCF_COSTS = [551.8, 684.0, 816.1, 789.682]


class Repro:
    def __init__(self, splits, rehearse, out):
        self.rehearse, self.out = rehearse, Path(out)
        self.test = splits == "test"
        self.final = {d: yaml.safe_load((ROOT / "results" / "final_configs" / f"{d}.yaml")
                                        .read_text(encoding="utf-8"))
                      for d in ("inria", "deepglobe")}
        self.differences = []

    # ------------------------------------------------------------------ basics

    def ids(self, dataset, split, allow_test=False):
        path = ROOT / "splits" / f"{dataset}.json"
        if split.startswith("test") and self.rehearse:
            return resolve_ids("val", path)
        return resolve_ids(split, path, allow_test=split.startswith("test"))

    def pipeline(self, dataset):
        return Pipeline(load_config(ROOT / "configs" / f"pipeline_{dataset}.yaml"),
                        model_args=model_args())

    def check_hashes(self):
        expected = {}
        for dataset in self.final:
            expected.update(self.final[dataset]["segmenters"]["checkpoints"])
        sbcf = yaml.safe_load((ROOT / "results" / "final_configs" / "inria_sbcf.yaml")
                              .read_text(encoding="utf-8"))
        expected.update(sbcf["checkpoints"])
        needed = ["inria_coarse_A", "inria_refiner_A", "inria_dense2x_coarse",
                  "inria_dense3x_coarse", "inria_gate0_refiner_nocontext",
                  "deepglobe_coarse_A", "deepglobe_refiner_A"]
        for run_id in needed:
            if file_hash(ROOT / "checkpoints" / run_id / "best.pt") != expected[run_id]:
                raise SystemExit(f"checkpoint {run_id} differs from the frozen one")
        print("checkpoint hashes match the frozen configurations")

    def gain_table(self, dataset, folder, split, refiner, use_context):
        """A first-freeze style table (pair A) of one split, built under --out."""
        p = self.pipeline(dataset)
        seg = json.loads((ROOT / "results" / "tables" / f"{dataset}_segmenters.json")
                         .read_text(encoding="utf-8"))
        coarse = p.segmenter(f"{dataset}_coarse_A", False)
        model = p.segmenter(refiner, use_context)
        settings = {"dataset": dataset, "split": split, "fold": 2 if split == "fold2" else 0,
                    "thumbnail_long_side": seg["thumbnail_long_side"],
                    "temperature": seg["temperatures"]["A"],
                    "class_weights": seg["class_weights"],
                    "batch_size": p.cfg["tables"]["batch_size"], "residual": p.cues,
                    "map_targets": "unweighted_fraction"}
        ids = self.ids(dataset, split)
        directory = self.out / "gain_tables" / folder
        writer = ShardWriter(directory, dataset, split, coarse.n_classes,
                             {**settings, "ids": ids, "refiner": refiner,
                              "geometry": p.geometry})
        build_table(writer, ids, _LazyStore(p.data_dir, p.store_class), coarse, model,
                    p.geometry, settings, p.device, lambda m: print(f"  {folder} {m}", flush=True))

    def compare(self, table, split, mine: pd.DataFrame, committed: pd.DataFrame, keys, value):
        mine.to_csv(self.out / f"{table}_{split}.csv", index=False)
        if self.rehearse and split.startswith("test"):
            print(f"{table} {split}: computed {len(mine)} rows (rehearsal: nothing to compare)")
            return
        merged = mine.merge(committed, on=keys, suffixes=("_new", "_repo"))
        if len(merged) != len(mine):
            raise SystemExit(f"{table} {split}: {len(mine) - len(merged)} rows not in the repo")
        both_missing = merged[f"{value}_new"].isna() & merged[f"{value}_repo"].isna()
        d = (merged[f"{value}_new"] - merged[f"{value}_repo"]).abs()[~both_missing]
        worst = float(d.fillna(np.inf).max())
        self.differences.append({"table": table, "split": split, "rows": len(merged),
                                 "max_abs_difference": worst, "ok": worst <= TOLERANCE})
        merged.assign(difference=merged[f"{value}_new"] - merged[f"{value}_repo"]).to_csv(
            self.out / f"{table}_{split}_compare.csv", index=False)
        print(f"{table} {split}: {len(merged)} rows, largest difference {worst:.5f} IoU points")

    # ------------------------------------------------------------------ T1 dense

    def dense(self, split):
        p = self.pipeline("inria")
        store = _LazyStore(p.data_dir, p.store_class)
        ids = self.ids("inria", split)
        runs = {"coarse1024": ("inria_coarse_A", 1024), "dense2x": ("inria_dense2x_coarse", 2048),
                "full": ("inria_gate0_refiner_nocontext", None),
                "dense3x": ("inria_dense3x_coarse", 3072)}
        out = {}
        for name, (run_id, side) in runs.items():
            model = p.segmenter(run_id, False)
            matrices = [validate_coarse(model, store, [i], p.geometry, side, p.device) if side
                        else validate_refiner(model, store, [i], p.geometry, p.device)
                        for i in ids]
            out[name] = np.stack(matrices)
            print(f"  dense {split} {name}", flush=True)
        return out

    def dense_committed(self, split):
        rows = []
        for name in ("coarse1024", "dense2x", "full", "dense3x"):
            if split == "val":
                path = ROOT / "results" / "strong_base" / f"dense_{name}_val_confusion.csv"
                matrix = pd.read_csv(path)[CELLS].to_numpy().sum(0).reshape(2, 2)
            elif self.rehearse:
                continue
            elif name == "coarse1024":
                curves = pd.read_csv(ROOT / "results" / "test_second_freeze"
                                     / f"inria_{split}_sbcf_curves.csv")
                rows.append({"model": name, "building_iou": float(
                    curves[curves.series == "coarse 1024"].building_iou.iloc[0])})
                continue
            else:
                stem = {"dense2x": "dense2x", "full": "densefull", "dense3x": "dense3x"}[name]
                path = ROOT / "results" / "test" / f"inria_{split}_{stem}_confusion.csv"
                matrix = pd.read_csv(path)[CELLS].to_numpy().sum(0).reshape(2, 2)
            rows.append({"model": name, "building_iou": float(iou_metric(matrix, 1))})
        return pd.DataFrame(rows)

    # ------------------------------------------------------------------ T2, T3, T5

    def context(self, dataset, folder):
        ctx = pf.Context.__new__(pf.Context)
        ctx.dataset = dataset
        ctx.cfg = {**load_config(ROOT / "configs" / "selector.yaml"), "dataset": dataset}
        ctx.budget = load_config(ROOT / "configs" / "budget.yaml")
        ctx.building = 1 if dataset == "inria" else None
        ctx.metric = "building_iou" if dataset == "inria" else "miou"
        ctx.directory = self.out / "gain_tables" / folder
        ctx.device = "cuda" if torch.cuda.is_available() else "cpu"
        return ctx

    def matched(self, dataset, folder, split, methods):
        ctx = self.context(dataset, folder)
        final = self.final[dataset]
        a7, at = final["a7"], final["allocation_targets"]
        tables, pooled = {}, {}
        for name in {"val", "fold2", split}:
            tables[name] = load_table(ctx.directory, dataset, name)
            folder_of = ctx.directory / "shards" / f"{dataset}_{name}"
            pooled[name] = np.stack([np.load(folder_of / f"image_{i}.npy")
                                     for i in dict.fromkeys(tables[name][0].image_id)])
        ctx.val, ctx.fold2 = tables["val"], tables["fold2"]
        calibration = None if split == "val" else (tables["val"], pooled["val"])
        allocator = pf.Allocator(ctx, tables[split], tables["fold2"], pooled[split],
                                 pooled["fold2"], a7["signal_sd"], a7["multiplier"], calibration)
        table = tables[split]
        parts = [(np.ones(len(table[0]), dtype=bool), allocator)]
        ev = ctx.evaluator(table)
        rows = []
        for method in methods:
            values = pf._curves(ev, pf._sweep(table, parts, method), at)
            rows += [{"method": method, "rho": rho, ctx.metric: float(values[:, j].mean())}
                     for j, rho in enumerate(at)]
        return pd.DataFrame(rows), ctx.metric

    # ------------------------------------------------------------------ T4 SB-CF

    def sbcf(self, split, dense):
        sbcf = yaml.safe_load((ROOT / "results" / "final_configs" / "inria_sbcf.yaml")
                              .read_text(encoding="utf-8"))
        sb.TABLES = self.out / "gain_tables" / "sbcf"
        sb.ids_of = lambda s, allow_test=False: self.ids("inria", s)
        splits = sb.Splits(allow_test=split.startswith("test"))
        table = splits.table(split)
        swept = sb.sweep(splits.parts(split, sbcf["score"]), sbcf["allocation"])
        points = sb.curve_points(sb.evaluator(table), swept, sbcf["score"])
        costs = sb.COST_GRID if split == "val" else np.array(SBCF_COSTS)
        values = sb.at_costs(points, costs)
        vertices = sb.hull([(sb.DENSE[n], float(iou_metric(m.sum(0), 1)), n)
                            for n, m in dense.items()])
        frontier = np.interp(costs, [v[0] for v in vertices], [v[1] for v in vertices])
        return pd.DataFrame({"gflops": np.round(costs, 1), "sbcf_iou": values,
                             "frontier_iou": frontier})

    def sbcf_committed(self, split):
        if split == "val":
            m = pd.read_csv(ROOT / "results" / "second_freeze" / "gate3_margins.csv")
            return pd.DataFrame({"gflops": m.gflops.round(1), "sbcf_iou": m.val_iou,
                                 "frontier_iou": m.val_frontier})
        if self.rehearse:
            return None
        m = pd.read_csv(ROOT / "results" / "test_second_freeze" / f"inria_{split}_sbcf_vs.csv")
        m = m[m.other == "dense frontier (matched cost)"]
        return pd.DataFrame({"gflops": m.gflops.round(1), "sbcf_iou": m.sbcf_iou,
                             "frontier_iou": m.other_iou})

    # ------------------------------------------------------------------ everything

    def inria(self):
        splits = ["test-unseen", "test-seen"] if self.test else ["val"]
        build = list(dict.fromkeys(["val", "fold2", *splits]))
        for split in build:
            self.gain_table("inria", "inria", split, "inria_refiner_A", True)
            self.gain_table("inria", "nocontext", split, "inria_gate0_refiner_nocontext", False)
        sf.TABLES = self.out / "gain_tables" / "sbcf"
        sf.NOCONTEXT_DIR = self.out / "gain_tables" / "nocontext"
        sf.MODEL_ARGS = model_args()
        sf.ids_of = lambda s: self.ids("inria", s)
        sf.tables(build)
        first = ["A1 fixed", "A2 threshold", "A2 threshold on raw entropy", "A3 controller",
                 "A4 controller, image head", "A5 global top-K", "A6 oracle allocation",
                 "A7 self-adjusting threshold"]
        free = ["A1 fixed", "A2 threshold", "A4 controller, image head", "A5 global top-K",
                "A6 oracle allocation"]
        for split in splits:
            dense = self.dense(split)
            mine = pd.DataFrame([{"model": n, "building_iou": float(iou_metric(m.sum(0), 1))}
                                 for n, m in dense.items()])
            self.compare("T1_dense", split, mine, self.dense_committed(split), ["model"],
                         "building_iou")

            mine, metric = self.matched("inria", "inria", split, first)
            repo = None
            if split == "val":
                repo = pd.read_csv(ROOT / "results" / "tables" / "inria_matched_allocation.csv")
                repo = repo[repo.data == "val"][["method", "rho", metric]]
            elif not self.rehearse:
                repo = pd.read_csv(ROOT / "results" / "test"
                                   / f"inria_{split}_allocation_matched.csv")
            self.compare("T2_first_freeze", split, mine, repo if repo is None else
                         repo[["method", "rho", metric]], ["method", "rho"], metric)

            mine, metric = self.matched("inria", "nocontext", split, free)
            repo = None
            if not (self.rehearse and split.startswith("test")):
                repo = pd.read_csv(ROOT / "results" / "e9" / "allocation_matched.csv")
                repo = repo[(repo.split == split) & (repo.refiner == "context-free")
                            & repo.rho.isin([0.1, 0.2, 0.3])][["method", "rho", metric]]
            self.compare("T3_context_free", split, mine, repo, ["method", "rho"], metric)

            mine = self.sbcf(split, dense)
            repo = self.sbcf_committed(split)
            self.compare("T4_sbcf", split, mine, repo, ["gflops"], "sbcf_iou")
            if repo is not None:
                self.compare("T4_frontier", split, mine, repo, ["gflops"], "frontier_iou")

    def deepglobe(self):
        split = "test" if self.test else "val"
        for name in dict.fromkeys(["val", "fold2", split]):
            self.gain_table("deepglobe", "deepglobe", name, "deepglobe_refiner_A", True)
        methods = ["A1 fixed", "A2 threshold", "A3 controller", "A4 controller, image head",
                   "A5 global top-K", "A6 oracle allocation", "A7 self-adjusting threshold",
                   "A2 threshold on raw entropy"]
        mine, metric = self.matched("deepglobe", "deepglobe", split, methods)
        repo = None
        if split == "val":
            repo = pd.read_csv(ROOT / "results" / "tables" / "deepglobe_matched_allocation.csv")
            repo = repo[repo.data == "val"]
        elif not self.rehearse:
            repo = pd.read_csv(ROOT / "results" / "test"
                               / "deepglobe_test_allocation_matched.csv")
        self.compare("T5_deepglobe", split, mine,
                     repo if repo is None else repo[["method", "rho", metric]],
                     ["method", "rho"], metric)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--splits", choices=["val", "test"], required=True)
    parser.add_argument("--rehearse", action="store_true")
    parser.add_argument("--datasets", nargs="+", default=["inria", "deepglobe"],
                        choices=["inria", "deepglobe"])
    parser.add_argument("--out", default=ROOT / "results" / "tmp" / "reproduce")
    args = parser.parse_args()
    set_seed(0)
    started = time.time()
    name = args.splits + ("_rehearsal" if args.rehearse else "")
    r = Repro(args.splits, args.rehearse, Path(args.out) / name)
    r.out.mkdir(parents=True, exist_ok=True)
    r.check_hashes()
    for dataset in args.datasets:
        getattr(r, dataset)()
    print(f"\nfinished in {(time.time() - started) / 60:.1f} min; outputs in {r.out}")
    if r.differences:
        frame = pd.DataFrame(r.differences)
        frame.to_csv(r.out / "differences.csv", index=False)
        print(frame.to_string(index=False))
        if not frame.ok.all():
            raise SystemExit(f"SOME TABLES DIFFER by more than {TOLERANCE} IoU points")
        print(f"all compared tables agree within {TOLERANCE} IoU points")


if __name__ == "__main__":
    main()
