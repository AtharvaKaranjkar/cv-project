"""After 3x training: its val / fold-2 dense point, timing, figure (a) and the summary.

    python scripts/launch.py after3x scripts/queue_after_3x.py
"""
import subprocess
import sys
import time

from gainnet.utils import ROOT


def main():
    log = ROOT / "results" / "logs" / "strong.log"
    while "=== exit code" not in log.read_text(errors="replace"):
        time.sleep(60)
    if not (ROOT / "checkpoints" / "inria_dense3x_coarse" / "DONE").exists():
        raise SystemExit("3x training did not finish")
    subprocess.run(["nvidia-smi"], check=False)      # record whether the GPU is idle
    for command in (["scripts/strong_base.py", "dense"], ["scripts/strong_base.py", "evaluate"],
                    ["scripts/timing.py"], ["scripts/figures.py", "a"],
                    ["scripts/make_results_summary.py"]):
        print("=== step:", " ".join(command), flush=True)
        code = subprocess.run([sys.executable, *command], cwd=ROOT).returncode
        if code:
            print(f"=== step failed with code {code}", flush=True)


if __name__ == "__main__":
    main()
