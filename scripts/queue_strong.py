"""Strong-base GPU queue: gain tables, dense points on val / fold-2, then 3x training.

    python scripts/launch.py strong scripts/queue_strong.py
Every step resumes if the command is rerun.
"""
import subprocess
import sys

from gainnet.utils import ROOT


def main():
    for command in (["scripts/strong_base.py", "tables"], ["scripts/strong_base.py", "dense"],
                    ["scripts/queue_dense_3x.py"]):
        print("=== step:", " ".join(command), flush=True)
        code = subprocess.run([sys.executable, *command], cwd=ROOT).returncode
        if code:
            raise SystemExit(code)


if __name__ == "__main__":
    main()
