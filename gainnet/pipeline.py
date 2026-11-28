"""Stages run back to back; each one resumes if rerun. Gates stop for confirmation."""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from gainnet.data.images import STORES, ImageStore, resolve_ids
from gainnet.data.tiling import tile_boxes
from gainnet.evaluation.gates import (append_gate, gate0_decision, gate1_decision,
                                      headroom_table)
from gainnet.evaluation.segment import (autocast, coarse_forward, label_core, tile_logits,
                                        validate_coarse, validate_refiner)
from gainnet.evaluation.statistics import iou_metric
from gainnet.models.segmenter import Segmenter
from gainnet.selector.encoder import TileEncoder, map_loss
from gainnet.selector.heads import UtilityHeads, damage_pos_weight, utility, utility_loss
from gainnet.selector.inputs import detail_statistics, prepare
from gainnet.signals.baselines import fit_temperature
from gainnet.sim.simulator import select_top_k, simulate
from gainnet.tables.builder import build_table, file_hash
from gainnet.tables.gain import class_weights
from gainnet.tables.schema import load_table
from gainnet.tables.shards import ShardWriter
from gainnet.train.runs import (checkpoint_dir, dataset_config, device_name, load_segmenter,
                                run_segmenter)
from gainnet.utils import ROOT, atomic_write, load_config, log_line, set_seed


class Pipeline:
    def __init__(self, config: dict, root=ROOT, model_args=None):
        self.cfg, self.root = config, Path(root)
        self.model_args = model_args or {}
        self.device = device_name()
        self.geometry = dataset_config(config)
        self.data_dir = self.root / config["data_dir"]
        self.dataset = config["dataset"]
        self.store_class = STORES[self.dataset]
        self.splits = self.root / "splits" / f"{config['dataset']}.json"
        self.log = self.root / "results" / "logs" / "pipeline.log"
        self.cues = load_config(ROOT / "configs" / "cues.yaml")["residual"]

    def say(self, message):
        log_line(message, self.log)

    # ---------------------------------------------------------------- segmenters

    def train(self, run_id, phase, kind, train, val, iterations, long_side=None,
              context=False, coarse_run=None, checkpoint_every=None):
        training = {**self.cfg["training"], "iterations": iterations}
        if long_side:
            training["thumbnail_long_side"] = long_side
        if checkpoint_every:
            training["checkpoint_every"] = checkpoint_every
        run = {"run_id": run_id, "phase": phase, "dataset": self.cfg["dataset"],
               "data_dir": self.cfg["data_dir"], "kind": kind, "context": context,
               "coarse_run": coarse_run, "train": train, "val": val, "training": training}
        if "geometry" in self.cfg:
            run["geometry"] = self.cfg["geometry"]
        self.say(f"run {run_id}")
        return run_segmenter(run, self.root, self.model_args)

    def segmenter(self, run_id, use_context):
        return load_segmenter(checkpoint_dir(run_id, self.root), self.geometry, use_context,
                              self.device, **self.model_args)

    # ---------------------------------------------------------------- gain tables

    def weights(self, ids) -> list:
        """Class weights from the training-pool pixel counts."""
        counts = np.zeros(len(self.geometry["classes"]), dtype=np.int64)
        for image_id in ids:
            store = self.store_class(self.data_dir, [image_id])
            counts += np.bincount(store.labels[image_id].ravel(), minlength=256)[:len(counts)]
        return class_weights(counts).tolist()

    def temperature(self, coarse, ids, long_side) -> float:
        """Fit on validation pixels sampled per tile with a fixed seed."""
        rng = np.random.default_rng(0)
        boxes = tile_boxes(self.geometry["image_size"], self.geometry["tile_core"])
        per_tile = max(self.cfg["tables"]["temperature_pixels_per_image"] // len(boxes), 1)
        logits_list, label_list = [], []
        for image_id in ids:
            store = self.store_class(self.data_dir, [image_id])
            logits, _ = coarse_forward(coarse, store.thumbnail(image_id, long_side, self.device))
            for box in boxes:
                tile = tile_logits(logits, box, self.geometry).flatten(1)
                pick = rng.integers(tile.shape[1], size=per_tile)
                logits_list.append(tile[:, torch.from_numpy(pick).to(tile.device)].t().cpu())
                label_list.append(torch.from_numpy(
                    label_core(store.labels[image_id], box).ravel()[pick].astype(np.int64)))
        return fit_temperature(torch.cat(logits_list), torch.cat(label_list))

    def table(self, name, split, fold, ids, coarse_run, refiner_run, long_side, temperature,
              weights, use_context=True):
        directory = self.root / "gain_tables" / name
        coarse = self.segmenter(coarse_run, False)
        refiner = self.segmenter(refiner_run, use_context)
        settings = {"dataset": self.cfg["dataset"], "split": split, "fold": fold,
                    "thumbnail_long_side": long_side, "temperature": temperature,
                    "class_weights": weights, "batch_size": self.cfg["tables"]["batch_size"],
                    "residual": self.cues, "map_targets": "unweighted_fraction"}
        fingerprint = {**settings, "ids": ids, "geometry": self.geometry,
                       "coarse": file_hash(checkpoint_dir(coarse_run, self.root) / "best.pt"),
                       "refiner": file_hash(checkpoint_dir(refiner_run, self.root) / "best.pt")}
        writer = ShardWriter(directory, self.cfg["dataset"], split, coarse.n_classes, fingerprint)
        store = _LazyStore(self.data_dir, self.store_class)
        build_table(writer, ids, store, coarse, refiner, self.geometry, settings, self.device,
                    self.say)
        return load_table(directory, self.cfg["dataset"], split)

    # ---------------------------------------------------------------- stages

    def throughput(self, iterations: int = 50) -> pd.DataFrame:
        """Phase 0: time per training iteration and peak memory on random inputs."""
        set_seed(0)
        batch = self.cfg["training"]["batch_size"]
        crop = self.geometry["tile_core"] + 2 * self.geometry["border"]
        cases = [("coarse", s) for s in self.cfg["gate0"]["sizes"]] + [("refiner", crop)]
        rows = []
        for kind, size in cases:
            model = Segmenter(len(self.geometry["classes"]), kind == "refiner",
                              **self.model_args).to(self.device).train()
            optimiser = torch.optim.AdamW(model.parameters(), lr=6e-5)
            cuda = self.device == "cuda"
            scaler = torch.amp.GradScaler("cuda", enabled=cuda)
            if cuda:
                torch.cuda.reset_peak_memory_stats()
            x = torch.rand(batch, 3, size, size, device=self.device)
            y = torch.randint(0, model.n_classes, (batch, size, size), device=self.device)
            for i in range(iterations + 5):
                if i == 5:                          # skip warm-up
                    if cuda:
                        torch.cuda.synchronize()
                    start = time.perf_counter()
                optimiser.zero_grad(set_to_none=True)
                with autocast(self.device):
                    logits, _ = model(x)
                logits = F.interpolate(logits.float(), size=(size, size), mode="bilinear",
                                       align_corners=False)
                scaler.scale(F.cross_entropy(logits, y)).backward()
                scaler.step(optimiser)
                scaler.update()
            if cuda:
                torch.cuda.synchronize()
            seconds = (time.perf_counter() - start) / iterations
            peak = torch.cuda.max_memory_allocated() / 2**30 if cuda else float("nan")
            rows.append({"model": kind, "input": size, "batch": batch,
                         "seconds_per_iteration": seconds, "peak_memory_gib": peak,
                         "device": self.device})
            self.say(f"{kind} {size}: {seconds:.3f} s/iter, peak {peak:.1f} GiB")
        frame = pd.DataFrame(rows)
        path = self.root / "results" / "env" / "throughput.csv"
        with atomic_write(path) as tmp:
            frame.to_csv(tmp, index=False)
        return frame

    def pilot(self) -> None:
        """Section 6: the whole path on 20 images. Finds bugs; nothing is reported."""
        p = self.cfg["pilot"]
        long_side, every = p["thumbnail_long_side"], p["checkpoint_every"]
        self.train("pilot_coarse", "pilot", "coarse", p["train"], p["val"], p["iterations"],
                   long_side, checkpoint_every=every)
        self.train("pilot_refiner", "pilot", "refiner", p["train"], p["val"], p["iterations"],
                   long_side, context=True, coarse_run="pilot_coarse", checkpoint_every=every)
        train_ids = resolve_ids(p["train"], self.splits)
        val_ids = resolve_ids(p["val"], self.splits)
        coarse = self.segmenter("pilot_coarse", False)
        refiner = self.segmenter("pilot_refiner", True)
        temperature = self.temperature(coarse, val_ids, long_side)
        scalars, arrays = self.table("pilot", "val", 0, val_ids, "pilot_coarse",
                                     "pilot_refiner", long_side, temperature,
                                     self.weights(train_ids))

        # simulator unit test on real predictions (Section 8.2)
        store = self.store_class(self.data_dir, val_ids)
        full = {False: validate_coarse(coarse, store, val_ids, self.geometry, long_side,
                                       self.device),
                True: validate_refiner(refiner, store, val_ids, self.geometry, self.device,
                                       coarse, long_side, self.cfg["tables"]["batch_size"])}
        for refine_all, matrix in full.items():
            result = simulate(scalars, arrays, np.full(len(scalars), refine_all))
            difference = np.nanmax(np.abs(100 * result["iou_per_class"] - iou_metric_all(matrix)))
            if not difference <= 0.01:
                raise AssertionError(f"simulator mismatch: {difference:.4f} IoU points")
        self.say("simulator matches full-image results")

        # one baseline signal and one tiny selector
        k = max(len(scalars) // scalars["image_id"].nunique() // 5, 1)
        simulate(scalars, arrays, select_top_k(scalars["image_id"], scalars["entropy_mean"], k),
                 building_class=1)
        set_seed(0)
        inputs = prepare(scalars, arrays, detail_statistics(arrays))
        encoder, heads = TileEncoder(coarse.n_classes), UtilityHeads()
        optimiser = torch.optim.Adam([*encoder.parameters(), *heads.parameters()], lr=1e-3)
        gain = torch.from_numpy(scalars["gain"].to_numpy(np.float32))
        fix = torch.from_numpy(arrays["fix_map"])
        brk = torch.from_numpy(arrays["break_map"])
        rng = np.random.default_rng(0)
        for _ in range(p["selector_steps"]):
            index = torch.from_numpy(rng.integers(len(scalars), size=min(64, len(scalars))))
            out = encoder(**{name: value[index] for name, value in inputs.items()})
            loss = utility_loss(heads(out["embedding"]), gain[index], damage_pos_weight(gain))
            loss = loss + 0.5 * map_loss(out["map_logits"], fix[index], brk[index])
            if not torch.isfinite(loss):
                raise AssertionError("selector loss is not finite")
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
        with torch.no_grad():
            u = utility(heads(encoder.eval()(**inputs)["embedding"]), 1.0).numpy()
        simulate(scalars, arrays, select_top_k(scalars["image_id"], u, k, True), building_class=1)
        self.say("PILOT PASSED (numbers are meaningless and are not reported)")

    def gate0(self) -> dict:
        g = self.cfg["gate0"]
        for size in g["sizes"]:
            self.train(f"inria_gate0_coarse{size}", "gate0", "coarse", "fold1", "val",
                       g["coarse_iterations"], size)
        self.train("inria_gate0_refiner_nocontext", "gate0", "refiner", "fold1", "val",
                   g["refiner_iterations"])
        val_ids = resolve_ids("val", self.splits)
        store = self.store_class(self.data_dir, val_ids)
        refine_all = float(iou_metric(validate_refiner(
            self.segmenter("inria_gate0_refiner_nocontext", False), store, val_ids,
            self.geometry, self.device), 1))
        coarse = {}
        for size in g["sizes"]:
            coarse[size] = float(iou_metric(validate_coarse(
                self.segmenter(f"inria_gate0_coarse{size}", False), store, val_ids,
                self.geometry, size, self.device), 1))
        gaps = {size: refine_all - value for size, value in coarse.items()}
        decision = gate0_decision(gaps)
        lines = [f"Refine-all (context-free) building IoU on val: {refine_all:.2f}", "",
                 "| s | coarse IoU | G(s) |", "|---|---|---|"]
        lines += [f"| {s} | {coarse[s]:.2f} | {gaps[s]:.2f} |" for s in g["sizes"]]
        lines += ["", f"Rule gives thumbnail long side **{decision['chosen']}**."]
        if decision["report_to_team"]:
            lines.append("**G(1280) < 5: report to the team, the plan needs review.**")
        lines.append("Waiting for confirmation: set `inria.thumbnail_long_side` in "
                     "`configs/datasets.yaml`.")
        append_gate(self.root / "docs" / "gates.md", "Gate 0", lines)
        self.say("\n".join(lines))
        return decision

    def segmenters(self) -> None:
        """Pairs A and B, temperatures and the fold1 / fold2 / val gain tables."""
        long_side = self.geometry.get("thumbnail_long_side")
        if not long_side:
            raise SystemExit("Gate 0 is not confirmed: inria.thumbnail_long_side is empty")
        iterations, name = self.cfg["iterations"], self.dataset
        pairs = (("A", "fold1"), ("B", "fold2"))
        for pair, fold in pairs:            # both coarse models first
            self.train(f"{name}_coarse_{pair}", "segmenters", "coarse", fold, "val",
                       iterations["coarse"], long_side)
        for pair, fold in pairs:
            self.train(f"{name}_refiner_{pair}", "segmenters", "refiner", fold, "val",
                       iterations["refiner"], long_side, context=True,
                       coarse_run=f"{name}_coarse_{pair}")
        val_ids = resolve_ids("val", self.splits)
        weights = self.weights(resolve_ids(["fold1", "fold2"], self.splits))
        temperatures = {pair: self.temperature(self.segmenter(f"{name}_coarse_{pair}", False),
                                               val_ids, long_side) for pair in "AB"}
        frozen = {"thumbnail_long_side": long_side, "class_weights": weights,
                  "temperatures": temperatures,
                  "checkpoints": {f"{name}_{kind}_{pair}": file_hash(
                      checkpoint_dir(f"{name}_{kind}_{pair}", self.root) / "best.pt")
                      for kind in ("coarse", "refiner") for pair in "AB"}}
        with atomic_write(self.root / "results" / "tables" / f"{name}_segmenters.json") as tmp:
            tmp.write_text(json.dumps(frozen, indent=1), encoding="utf-8")
        # each fold is scored by the pair that never saw it
        for split, fold, pair in (("val", 0, "A"), ("fold1", 1, "B"), ("fold2", 2, "A")):
            self.table(name, split, fold, resolve_ids(split, self.splits),
                       f"{name}_coarse_{pair}", f"{name}_refiner_{pair}", long_side,
                       temperatures[pair], weights)

    def gate1(self) -> str:
        g = self.cfg["gate1"]
        scalars, arrays = load_table(self.root / "gain_tables" / "inria", "inria", "val")
        rows = headroom_table(scalars, arrays, g["budgets"], g["random_draws"], g["seed"])
        frame = pd.DataFrame(rows)
        with atomic_write(self.root / "results" / "tables" / "e0_headroom_inria_val.csv") as tmp:
            frame.to_csv(tmp, index=False)
        at = next(r for r in rows if abs(r["rho"] - 0.2) < 1e-9)
        headroom = at["gain_oracle"] - at["entropy_calibrated"]
        decision = gate1_decision(headroom)
        lines = ["```", frame.round(2).to_string(index=False), "```",
                 f"H(0.2) = {headroom:.2f} IoU points -> **{decision}**",
                 f"Gain oracle minus error oracle at 0.2: "
                 f"{at['gain_oracle'] - at['error_oracle']:.2f}",
                 f"(Gain oracle restricted to positive gains: "
                 f"{at['gain_oracle_positive_only']:.2f})",
                 "Waiting for confirmation."]
        append_gate(self.root / "docs" / "gates.md", "Gate 1 (E0)", lines)
        self.say("\n".join(lines))
        return decision


def iou_metric_all(matrix: np.ndarray) -> np.ndarray:
    tp = np.diag(matrix).astype(float)
    union = matrix.sum(0) + matrix.sum(1) - tp
    return np.where(union > 0, 100 * tp / np.maximum(union, 1), np.nan)


class _LazyStore(ImageStore):
    """Holds one image at a time, for table building."""

    def __init__(self, root, store_class):
        self.images = _OneImage(root, store_class, 0)
        self.labels = _OneImage(root, store_class, 1)


class _OneImage(dict):
    cache = {}

    def __init__(self, root, store_class, part):
        super().__init__()
        self.root, self.store_class, self.part = root, store_class, part

    def __missing__(self, image_id):
        key = (str(self.root), image_id)
        if key not in self.cache:
            store = self.store_class(self.root, [image_id])
            self.cache.clear()
            self.cache[key] = (store.images[image_id], store.labels[image_id])
        return self.cache[key][self.part]
