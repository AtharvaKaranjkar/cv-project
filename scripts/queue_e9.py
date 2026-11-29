"""After 3x training and timing: E9, then the optional DeepGlobe 2x dense model.

    python scripts/launch.py e9 scripts/queue_e9.py
DeepGlobe is started only before 17:00.
"""
import shutil
import subprocess
import sys
import time
from datetime import datetime

from gainnet.utils import ROOT

LOG = ROOT / "results" / "logs"


def run(*command) -> int:
    print("=== step:", " ".join(command), datetime.now().strftime("%H:%M"), flush=True)
    code = subprocess.run([sys.executable, *command], cwd=ROOT).returncode
    if code:
        print(f"=== step failed with code {code}", flush=True)
    return code


def main():
    after = LOG / "after3x.log"
    while not (after.exists() and "=== exit code" in after.read_text(errors="replace")):
        time.sleep(30)
    if not run("scripts/e9.py", "tables"):
        for step in ("dense3x", "analyse", "diagnose", "figures"):
            run("scripts/e9.py", step)
    run("scripts/make_results_summary.py")

    if datetime.now().hour >= 17:
        print("=== DeepGlobe dense not started: GPU not free by 17:00", flush=True)
        return
    free = shutil.disk_usage(ROOT).free / 2**30
    if free < 3:
        print(f"=== DeepGlobe dense not started: only {free:.1f} GiB free", flush=True)
        return
    if not run("scripts/dg_dense.py", "train"):
        run("scripts/dg_dense.py", "score")
        run("scripts/dg_dense.py", "compare")
        run("scripts/make_results_summary.py")


if __name__ == "__main__":
    main()
