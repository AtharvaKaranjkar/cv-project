"""The test run of the first freeze for both datasets, one after the other.

    python scripts/launch.py testrun scripts/queue_test.py
"""
import subprocess
import sys

from gainnet.utils import ROOT


def main():
    for dataset in ("inria", "deepglobe"):
        code = subprocess.run([sys.executable, "scripts/test_run.py", dataset,
                               "--approved-by-team"], cwd=ROOT).returncode
        if code:
            raise SystemExit(code)


if __name__ == "__main__":
    main()
