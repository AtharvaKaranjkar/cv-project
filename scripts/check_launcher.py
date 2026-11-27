"""Harmless job for checking that the separate-window launcher works."""
import argparse
import time

from gainnet.utils import log_line


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=int, default=5)
    args = parser.parse_args()
    for i in range(args.seconds):
        log_line(f"tick {i + 1}/{args.seconds}")
        time.sleep(1)


if __name__ == "__main__":
    main()
