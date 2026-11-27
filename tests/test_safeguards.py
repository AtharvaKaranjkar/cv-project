"""Shutdown safeguards: a killed job must resume to the same result."""
import importlib.util
import subprocess
import sys
import textwrap

import numpy as np
import pytest
import torch

from gainnet.tables.schema import load_table
from gainnet.tables.shards import ShardWriter
from gainnet.tables.synthetic import make_synthetic
from gainnet.train.checkpoint import Trainable, checkpoints, train_loop
from gainnet.utils import ROOT, atomic_write, load_config

JOB = textwrap.dedent("""
    import os, sys
    import numpy as np, torch
    from gainnet.train.checkpoint import Trainable, train_loop
    from gainnet.utils import set_seed

    run_dir, die_at = sys.argv[1], int(sys.argv[2])
    set_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.Dropout(0.5), torch.nn.Linear(8, 1))
    opt = torch.optim.AdamW(model.parameters(), lr=0.01)
    sched = torch.optim.lr_scheduler.PolynomialLR(opt, total_iters=40)

    def step(i):
        if i == die_at:
            os._exit(9)                       # like pulling the plug: no cleanup
        x = torch.randn(16, 4) + float(np.random.rand())
        opt.zero_grad()
        loss = (model(x) - x.sum(1, keepdim=True)).square().mean()
        loss.backward()
        opt.step()
        sched.step()
        return loss

    train_loop(run_dir, Trainable(model, opt, sched), step, total=40, every=10, log_every=10)
""")


def _script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _final(run_dir):
    return torch.load(checkpoints(run_dir)[-1], weights_only=True)


def test_hard_kill_then_resume_matches_uninterrupted_run(tmp_path):
    job = tmp_path / "job.py"
    job.write_text(JOB, encoding="utf-8")

    def run(name, die_at):
        return subprocess.run([sys.executable, str(job), str(tmp_path / name), str(die_at)],
                              capture_output=True, text=True).returncode

    assert run("whole", -1) == 0
    assert run("killed", 27) == 9
    assert [p.name for p in checkpoints(tmp_path / "killed")] == ["ckpt_00000010.pt",
                                                                  "ckpt_00000020.pt"]
    assert run("killed", -1) == 0
    a, b = _final(tmp_path / "whole"), _final(tmp_path / "killed")
    assert a["iteration"] == b["iteration"] == 40
    for key in a["model"]:
        assert torch.equal(a["model"][key], b["model"][key])


def _trainable():
    model = torch.nn.Linear(2, 1)
    return Trainable(model, torch.optim.SGD(model.parameters(), lr=0.1))


def test_damaged_newest_checkpoint_falls_back(tmp_path):
    t = _trainable()
    for i in (1, 2, 3):
        t.save(tmp_path, i, {})
    assert len(checkpoints(tmp_path)) == 2
    checkpoints(tmp_path)[-1].write_bytes(b"half written")
    assert t.resume(tmp_path)[0] == 2
    checkpoints(tmp_path)[0].write_bytes(b"also broken")
    with pytest.raises(RuntimeError):
        t.resume(tmp_path)


def test_ctrl_c_saves_before_exit(tmp_path):
    import signal
    t = _trainable()

    def step(i):
        if i == 3:
            signal.raise_signal(signal.SIGINT)
        return 0.0

    assert train_loop(tmp_path, t, step, total=100, every=50) == 4
    assert t.resume(tmp_path)[0] == 4


def test_best_checkpoint_is_kept(tmp_path):
    scores = iter([0.5, 0.9, 0.1])
    train_loop(tmp_path, _trainable(), lambda i: 0.0, total=3, every=1,
               validate_fn=lambda: next(scores))
    best = torch.load(tmp_path / "best.pt", weights_only=True)
    assert best["iteration"] == 2 and best["extra"]["best_score"] == 0.9


def test_interrupted_write_keeps_old_file(tmp_path):
    path = tmp_path / "a.txt"
    path.write_text("old")
    with pytest.raises(KeyboardInterrupt):
        with atomic_write(path) as tmp:
            tmp.write_text("ne")
            raise KeyboardInterrupt
    assert path.read_text() == "old"


def test_shards_skip_finished_images(tmp_path):
    cfg = load_config(ROOT / "configs" / "synthetic.yaml")
    cfg["n_images"] = 3
    scalars, arrays = make_synthetic(cfg)
    ids = ["syn000", "syn001", "syn002"]

    def part(i):
        mask = (scalars["image_id"] == i).to_numpy()
        return scalars[mask], {k: v[mask] for k, v in arrays.items()}

    writer = ShardWriter(tmp_path, "synthetic", "train", 2, {"ckpt": "abc"})
    writer.write(ids[0], *part(ids[0]))
    writer.write(ids[1], *part(ids[1]))
    (writer.dir / "syn001.npz").write_bytes(b"truncated")

    again = ShardWriter(tmp_path, "synthetic", "train", 2, {"ckpt": "abc"})
    assert [again.is_done(i) for i in ids] == [True, False, False]
    with pytest.raises(ValueError):
        again.merge(ids)
    for i in ids[1:]:
        again.write(i, *part(i))
    again.merge(ids)
    loaded, loaded_arrays = load_table(tmp_path, "synthetic", "train")
    assert loaded["image_id"].tolist() == scalars["image_id"].tolist()
    assert np.array_equal(loaded_arrays["confusion_refined"], arrays["confusion_refined"])
    with pytest.raises(ValueError):
        ShardWriter(tmp_path, "synthetic", "train", 2, {"ckpt": "different"})


def test_launcher_logs_output_and_exit_code(tmp_path):
    job = tmp_path / "job.py"
    job.write_text("print('hello from job'); raise SystemExit(3)")
    log = tmp_path / "logs" / "run.log"
    launch = ROOT / "scripts" / "launch.py"
    for _ in range(2):
        done = subprocess.run([sys.executable, str(launch), "--child", str(log), str(job)],
                              capture_output=True, stdin=subprocess.DEVNULL)
        assert done.returncode == 3
    text = log.read_text(encoding="utf-8")
    assert text.count("hello from job") == 2 and text.count("exit code 3") == 2


def test_backup_copies_changes_and_never_deletes(tmp_path):
    backup = _script("backup").backup
    root, dest = tmp_path / "project", tmp_path / "usb"
    (root / "checkpoints" / "run").mkdir(parents=True)
    source = root / "checkpoints" / "run" / "best.pt"
    source.write_bytes(b"one")
    (root / "checkpoints" / "run" / "x.pt.tmp").write_bytes(b"partial")
    assert backup(root, dest) == (1, 0)
    assert backup(root, dest) == (0, 1)
    source.write_bytes(b"three")
    assert backup(root, dest) == (1, 0)
    source.unlink()
    backup(root, dest)
    assert (dest / "checkpoints" / "run" / "best.pt").read_bytes() == b"three"
    with pytest.raises(ValueError):
        backup(root, root / "inside")
