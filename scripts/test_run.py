"""The single test run (PLAN.md Section 14), driven by results/final_configs/.

    python scripts/test_run.py inria --dry-run           # val stands in for test
    python scripts/test_run.py inria --approved-by-team  # ONLY after the freeze is confirmed

The real run needs the team's confirmation, committed code and configs, and no earlier
test results. A dry run reads no test image: it scores val, calibrates as the val numbers
were calibrated, and writes to results/tmp/dryrun/.
"""
import argparse
import math
import subprocess
from datetime import datetime

import numpy as np
import pandas as pd
import torch
import yaml

import prefreeze as pf
from gainnet.data.images import resolve_ids
from gainnet.evaluation.segment import validate_coarse, validate_refiner
from gainnet.evaluation.statistics import holm, iou_metric, paired_bootstrap
from gainnet.pipeline import Pipeline, _LazyStore
from gainnet.selector.heads import utility
from gainnet.selector.inputs import detail_statistics, prepare
from gainnet.selector.train import Selector, predict_heads
from gainnet.signals.baselines import PredictorMLP
from gainnet.sim.simulator import gain_capture, select_top_k
from gainnet.tables.builder import file_hash
from gainnet.tables.schema import load_table
from gainnet.utils import ROOT, atomic_write, git_commit, load_config, log_run

FROZEN = ["gainnet", "scripts", "configs", "splits", "results/final_configs",
          "FREEZE_SUMMARY.md"]


def check_hash(path, expected):
    if file_hash(ROOT / path) != expected:
        raise SystemExit(f"{path} differs from the frozen configuration")


def guard(args, out):
    if args.dry_run == args.approved_by_team:
        raise SystemExit("give exactly one of --dry-run or --approved-by-team")
    if args.dry_run:
        return
    dirty = subprocess.run(["git", "status", "--porcelain", "--", *FROZEN], cwd=ROOT,
                           capture_output=True, text=True, check=True).stdout.strip()
    if dirty:
        raise SystemExit(f"commit the frozen files first:\n{dirty}")
    if not (ROOT / "FREEZE_SUMMARY.md").exists():
        raise SystemExit("FREEZE_SUMMARY.md is missing")
    if list(out.glob(f"{args.dataset}_*.csv")) and not args.rerun:
        raise SystemExit("test results exist; record why in docs/deviations.md, then --rerun")


def pooled_features(ctx, split, scalars):
    """Per-image features of a test table. ctx.pooled() refuses test splits."""
    folder = ctx.directory / "shards" / f"{ctx.dataset}_{split}"
    return np.stack([np.load(folder / f"image_{i}.npy")
                     for i in dict.fromkeys(scalars["image_id"])])


class Run:
    def __init__(self, dataset, dry_run):
        self.dry = dry_run
        path = ROOT / "results" / "final_configs" / f"{dataset}.yaml"
        self.final = yaml.safe_load(path.read_text(encoding="utf-8"))
        self.ctx = pf.Context(dataset)
        self.pipeline = Pipeline(load_config(ROOT / "configs" / f"pipeline_{dataset}.yaml"))
        self.out = ROOT / "results" / ("tmp/dryrun" if dry_run else "test")
        self.out.mkdir(parents=True, exist_ok=True)
        for name, expected in self.final["segmenters"]["checkpoints"].items():
            check_hash(f"checkpoints/{name}/best.pt", expected)
        for models in self.final["learned_models"].values():
            for model in models.values():
                check_hash(model["path"], model["sha256"])
        chosen = self.ctx.chosen()
        if chosen["column"] != self.final["proposed_method"]["column"]:
            raise SystemExit("chosen signal differs from the frozen configuration")
        if self.ctx.multiplier() != self.final["a7"]["multiplier"]:
            raise SystemExit("A7 multiplier differs from the frozen configuration")
        self.stats = None

    def save(self, frame, split, name):
        with atomic_write(self.out / f"{self.ctx.dataset}_{split}_{name}.csv") as tmp:
            frame.to_csv(tmp, index=False)

    # ------------------------------------------------------------------ inputs

    def table(self, split):
        """(scalars, arrays), pooled image features, image ids of one scored split."""
        ctx, dataset = self.ctx, self.ctx.dataset
        if split == "val":
            return ctx.val, ctx.pooled("val")
        segmenters = self.final["segmenters"]
        ids = resolve_ids(split, self.pipeline.splits, allow_test=True)
        self.pipeline.table(dataset, split, 0, ids, f"{dataset}_coarse_A",
                            f"{dataset}_refiner_A", segmenters["thumbnail_long_side"],
                            segmenters["temperatures"]["A"], segmenters["class_weights"])
        table = load_table(ctx.directory, dataset, split)
        return table, pooled_features(ctx, split, table[0])

    def learned(self, table):
        """{method: [scores per seed]} of the learned selectors, all as saved."""
        scalars, arrays = table
        device = self.ctx.device
        if self.stats is None:
            pool_s, pool_a = self.ctx.table(["fold1", "fold2"])
            self.stats = detail_statistics(pool_a, pool_s)
        out = {}
        for method, models in self.final["learned_models"].items():
            out[method] = []
            for model in models.values():
                saved = torch.load(ROOT / model["path"], map_location="cpu",
                                   weights_only=False)      # our own file, hash checked
                stats = saved.get("stats", self.stats) if "state" in saved else self.stats
                inputs = {k: v.to(device) for k, v in prepare(scalars, arrays, stats).items()}
                if method.startswith("best learned"):
                    net = Selector("semantic", saved["n_classes"], False).to(device)
                    net.load_state_dict(saved["state"])
                    scores = utility(predict_heads(net.eval(), inputs), saved["risk"])
                else:
                    net = PredictorMLP(inputs["scalars"].shape[1]).to(device)
                    net.load_state_dict(saved["state"] if "state" in saved else saved)
                    with torch.no_grad():
                        scores = net.eval()(inputs["scalars"])
                out[method].append(scores.detach().cpu().numpy().astype(float))
        return out

    # ------------------------------------------------------------------ ranking

    def ranking(self, split, table, learned):
        ctx, metric = self.ctx, self.ctx.metric
        ev, scalars = ctx.evaluator(table), table[0]
        budgets = self.final["ranking_budgets"]
        methods = {name: ([scalars[pf.SIGNALS[name][0]].to_numpy(float)], False)
                   for name in self.final["signals"]}
        methods["error oracle"] = ([scalars["coarse_error"].to_numpy(float)], False)
        methods["gain oracle"] = ([scalars["gain"].to_numpy(float)], True)
        for name, scores in learned.items():
            methods[name] = (scores, name != "predicted error MLP")
        rows = []
        for name, (seeds, is_utility) in methods.items():
            for seed, scores in enumerate(seeds):
                rows += [{"method": name, "seed": seed, **r}
                         for r in ev.rows(scores, budgets, is_utility)]
        rng = np.random.default_rng(0)
        draws = []
        for _ in range(ctx.cfg["random_draws"]):
            draws += ev.rows(rng.random(len(scalars)), budgets, False)
        mean = pd.DataFrame(draws).groupby("rho").mean().reset_index()
        rows += [{"method": "random (mean of 100)", "seed": 0, **r}
                 for r in mean.to_dict("records")]
        for name, flag in (("coarse only", False), ("refine all", True)):
            scored = ev.score(np.full(len(scalars), flag))
            rows.append({"method": name, "seed": 0, "rho": float(flag),
                         "rho_realised": scored["rho_realised"],
                         "building_iou": scored["building_iou"],
                         "boundary_iou": 100 * scored["boundary_iou"],
                         "small_building_recall": scored.get("small_building_recall")})
        frame = pd.DataFrame(rows).rename(columns={"building_iou": metric})
        self.save(frame, split, "ranking_by_seed")
        self.save(frame.groupby(["method", "rho"], sort=False).mean(numeric_only=True)
                  .drop(columns="seed").reset_index(), split, "ranking")

        # every method against the chosen ranking signal, paired over images
        reference = self.final["proposed_method"]["ranking_signal"]
        boot = []
        for rho in ctx.cfg["selection_budgets"]:
            matrices = {name: sum(pf._per_image(table, ev.select(s, rho, u)) for s in seeds)
                        for name, (seeds, u) in methods.items()}
            for name in methods:
                if name == reference:
                    continue
                # seeds are pooled; the single-seed reference is scaled to the same count
                factor = len(methods[name][0])
                result = paired_bootstrap(matrices[name], matrices[reference] * factor,
                                          ctx.building)
                boot.append({"rho": rho, "method": name, "minus": reference, **result})
        boot = pd.DataFrame(boot)
        boot["p_holm"] = holm(boot["p_value"])
        self.save(boot, split, "ranking_bootstrap")

    def matched_cost(self, split, table):
        """Signals at equal total GFLOPs: an extra pass is paid for with fewer tiles."""
        ctx = self.ctx
        ev, rows = ctx.evaluator(table), []
        refine = ctx.costs["refiner, one tile"]
        for name in self.final["signals"]:
            extra = ctx.extra_cost(name)
            scores = table[0][pf.SIGNALS[name][0]].to_numpy(float)
            for rho in self.final["matched_cost_budgets"]:
                k = max(math.floor(rho * ev.tiles - extra / refine + 1e-9), 0)
                value = ev.score(select_top_k(ev.ids, scores, k))["building_iou"]
                rows.append({"signal": name, "rho": rho, "extra_gflops": extra,
                             "tiles_per_image": k, ctx.metric: value,
                             "gain_capture": gain_capture(value, ev.coarse, ev.oracle(rho))})
        self.save(pd.DataFrame(rows), split, "matched_cost_signals")

    # ------------------------------------------------------------------ allocation

    def allocator(self, table, pooled):
        ctx = self.ctx
        # test: thresholds and starts come from val; dry run on val: as in the val numbers
        calibration = None if self.dry else (ctx.val, ctx.pooled("val"))
        return pf.Allocator(ctx, table, ctx.fold2, pooled, ctx.pooled("fold2"),
                            self.final["a7"]["signal_sd"], self.final["a7"]["multiplier"],
                            calibration)

    def allocation(self, split, table, allocator):
        ctx, at = self.ctx, self.final["allocation_targets"]
        ev = ctx.evaluator(table)
        nominal = []
        for rho in at:
            for method in pf.METHODS:
                for order, selected in enumerate(allocator(method, rho)):
                    nominal.append({"method": method, "rho": rho, "order": order,
                                    **pf._row(ctx, ev, selected, rho)})
        nominal = pd.DataFrame(nominal)
        self.save(nominal.groupby(["method", "rho"], sort=False).mean(numeric_only=True)
                  .drop(columns="order").reset_index(), split, "allocation_nominal")

        parts = [(np.ones(len(table[0]), dtype=bool), allocator)]
        rows, resampled, point = [], {}, {}
        for method in pf.METHODS:
            sweep = pf._sweep(table, parts, method)
            values = pf._curves(ev, sweep, at)
            for j, rho in enumerate(at):
                point[method, rho] = float(values[:, j].mean())
                rows.append({"method": method, "rho": rho, ctx.metric: point[method, rho],
                             "sd_over_orders": float(values[:, j].std())})
            resampled[method] = pf._resampled(table, ev, sweep, at, ctx.building)
        self.save(pd.DataFrame(rows), split, "allocation_matched")
        for baseline in ("A2 threshold", "A1 fixed"):
            boot = []
            for method in pf.METHODS:
                if method == baseline:
                    continue
                difference = resampled[method] - resampled[baseline]
                for j, rho in enumerate(at):
                    d = difference[:, j]
                    d = d[~np.isnan(d)]
                    p = 2 * min((d <= 0).sum() + 1, (d >= 0).sum() + 1) / (len(d) + 1)
                    boot.append({"method": method, "rho": rho, "minus": baseline,
                                 "difference": point[method, rho] - point[baseline, rho],
                                 "ci_low": float(np.quantile(d, 0.025)),
                                 "ci_high": float(np.quantile(d, 0.975)),
                                 "p_value": float(min(p, 1.0)), "resamples": len(d)})
            boot = pd.DataFrame(boot)
            boot["p_holm"] = holm(boot["p_value"])
            self.save(boot, split, f"allocation_bootstrap_vs_{baseline.split()[0]}")

    # ------------------------------------------------------------------ dense baseline

    def dense(self, split):
        """Dense reference points: the 2x coarse pass and the context-free refiner on
        every tile. Per-image confusion matrices are kept for the paired bootstrap."""
        store = _LazyStore(self.pipeline.data_dir, self.pipeline.store_class)
        ids = resolve_ids(split, self.pipeline.splits, allow_test=split != "val")
        geometry, device = self.pipeline.geometry, self.ctx.device
        for key, name in (("dense_baseline_2x", "dense2x"),
                          ("dense_full_resolution", "densefull")):
            entry = self.final.get(key)
            if not entry:
                continue
            check_hash(entry["path"], entry["sha256"])
            model = self.pipeline.segmenter(entry["run_id"], False)
            rows, total = [], 0
            for image_id in ids:
                if name == "dense2x":
                    matrix = validate_coarse(model, store, [image_id], geometry,
                                             entry["thumbnail_long_side"], device)
                else:
                    matrix = validate_refiner(model, store, [image_id], geometry, device)
                total = total + matrix
                rows.append({"image_id": image_id,
                             **{f"c{i}{j}": matrix[i, j] for i in range(len(matrix))
                                for j in range(len(matrix))}})
            self.save(pd.DataFrame(rows), split, f"{name}_confusion")
            value = float(iou_metric(total, self.ctx.building))
            self.save(pd.DataFrame([{"model": entry["run_id"], self.ctx.metric: value}]),
                      split, name)
            print(f"{split}: {name} {value:.2f}", flush=True)

    # ------------------------------------------------------------------ one split

    def split(self, split):
        print(f"=== {self.ctx.dataset} {split}", flush=True)
        table, pooled = self.table(split)
        learned = self.learned(table)
        self.ranking(split, table, learned)
        self.matched_cost(split, table)
        allocator = self.allocator(table, pooled)
        self.allocation(split, table, allocator)
        frame, low, high = pf.budget_to_target(self.ctx, table, allocator)
        self.save(frame, split, "budget_to_target")
        rows, regions = pf.e12_tables(self.ctx, [(split, table,
                                                  learned.get("best learned: (i) S1"))])
        self.save(rows, split, "e12")
        self.save(regions, split, "e12_boundary_regions")
        self.dense(split)
        print(f"coarse {low:.2f}, refine-all {high:.2f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", choices=["inria", "deepglobe"])
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--approved-by-team", action="store_true")
    parser.add_argument("--rerun", action="store_true",
                        help="overwrite earlier test results (record the reason first)")
    args = parser.parse_args()
    guard(args, ROOT / "results" / "test")
    torch.backends.cudnn.deterministic = True
    run = Run(args.dataset, args.dry_run)
    for split in (["val"] if args.dry_run else run.final["test_splits"]):
        started, commit = datetime.now().isoformat(timespec="seconds"), git_commit()
        run.split(split)
        log_run(run_id=f"{args.dataset}_{split}_{'dryrun' if args.dry_run else 'test'}",
                phase="dryrun" if args.dry_run else "test", dataset=args.dataset,
                git_commit=commit, seed="0,1,2",
                config_path=f"results/final_configs/{args.dataset}.yaml", start_time=started,
                end_time=datetime.now().isoformat(timespec="seconds"), status="complete")


if __name__ == "__main__":
    main()
