"""Print the paper's main tables (Table 4 and Table 7) from the saved result CSVs.

    python scripts/paper_tables.py              # print and check
    python scripts/paper_tables.py --markdown   # the same tables as markdown

CPU only, a few seconds, needs numpy and pandas. Reads committed CSVs and writes nothing:
no model is loaded and no image is read.

Every printed value is compared with the value printed in the paper. Table 7 is also
cross-checked against other saved files (SB-CF test CSVs; dense frontier recomputed from
the per-image confusion counts). Exit code 1 if anything differs.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
COST = 789.6819728                      # GFLOPs of Table 7
SPLITS = ["test-unseen", "test-seen"]

SETS = [("Inria unseen", "inria_test-unseen", "building_iou"),
        ("Inria seen", "inria_test-seen", "building_iou"),
        ("DeepGlobe", "deepglobe_test", "miou")]
RULES = [("A1 fixed per image", "A1 fixed"),
         ("A2 validation threshold", "A2 threshold"),
         ("A7 self-correcting threshold", "A7 self-adjusting threshold"),
         ("A4 controller (ours)", "A4 controller, image head"),
         ("A5 global top-K (offline)", "A5 global top-K"),
         ("A6 oracle allocation", "A6 oracle allocation")]
# paper Table 4: (IoU, |budget error|) for unseen, seen, DeepGlobe
PAPER4 = {"A1 fixed": [(48.61, .000), (65.34, .000), (71.65, .002)],
          "A2 threshold": [(51.65, .045), (66.41, .005), (72.60, .010)],
          "A7 self-adjusting threshold": [(51.44, .021), (66.44, .009), (72.60, .009)],
          "A4 controller, image head": [(50.41, .002), (66.27, .012), (72.51, .002)],
          "A5 global top-K": [(51.66, .000), (66.42, .000), (72.60, .000)],
          "A6 oracle allocation": [(52.49, .000), (66.81, .000), (74.01, .000)]}

METHODS = [("Dense frontier", "dense frontier (matched cost)"),
           ("Context pipeline, A2", "first-freeze context, A2"),
           ("Context pipeline, A4", "first-freeze context, A4"),
           ("Thumbnail + context-free, A2", "coarse 1024 + context-free, A2"),
           ("Thumbnail + context-free, A4", "coarse 1024 + context-free, A4"),
           ("SB-CF, random tiles", "SB-CF, random tiles"),
           ("SB-CF, A4", "SB-CF")]
# paper Table 7: IoU for unseen, seen (None: the curve ends before this cost)
PAPER7 = {"dense frontier (matched cost)": (65.55, 72.04),
          "first-freeze context, A2": (59.57, 72.90),
          "first-freeze context, A4": (56.17, 70.97),
          "coarse 1024 + context-free, A2": (68.54, 73.99),
          "coarse 1024 + context-free, A4": (63.27, None),
          "SB-CF, random tiles": (64.69, 71.42),
          "SB-CF": (66.78, 72.81)}

problems, checked = [], 0


def check(what, value, expected, tolerance):
    global checked
    checked += 1
    missing = pd.isna(value), expected is None or pd.isna(expected)
    if any(missing):
        if not all(missing):
            problems.append(f"{what}: {value} against {expected}")
    elif abs(value - expected) > tolerance:
        problems.append(f"{what}: {value:.4f} against {expected:.4f}")


def table4() -> pd.DataFrame:
    rows = {label: {"Allocation": label} for label, _ in RULES}
    for j, (name, stem, metric) in enumerate(SETS):
        matched = pd.read_csv(RESULTS / "test" / f"{stem}_allocation_matched.csv")
        nominal = pd.read_csv(RESULTS / "test" / f"{stem}_allocation_nominal.csv")
        for label, method in RULES:
            def at_20(frame, column):
                found = frame[(frame.method == method) & np.isclose(frame.rho, 0.2)]
                return float(found[column].iloc[0])
            iou, error = at_20(matched, metric), at_20(nominal, "abs_budget_error")
            check(f"Table 4, {name}, {method}, IoU", iou, PAPER4[method][j][0], 0.0051)
            check(f"Table 4, {name}, {method}, budget error", error, PAPER4[method][j][1],
                  0.00051)
            rows[label][f"{name} IoU"] = f"{iou:.2f}"
            rows[label][f"{name} |err|"] = f"{error:.3f}"
    return pd.DataFrame(rows.values())


def iou_from_counts(path) -> float:
    c = pd.read_csv(path)[["c01", "c10", "c11"]].sum()
    return 100 * c.c11 / (c.c01 + c.c10 + c.c11)


def frontier(split) -> float:
    """Upper concave hull of the four dense models, read at COST."""
    folder = RESULTS / "test"
    curves = pd.read_csv(RESULTS / "test_second_freeze" / f"inria_{split}_sbcf_curves.csv")
    points = [(43.977, float(curves[curves.series == "coarse 1024"].building_iou.iloc[0])),
              (375.624, iou_from_counts(folder / f"inria_{split}_dense2x_confusion.csv")),
              (1321.71776, iou_from_counts(folder / f"inria_{split}_densefull_confusion.csv")),
              (1594.1, iou_from_counts(folder / f"inria_{split}_dense3x_confusion.csv"))]
    hull = []
    for x, y in sorted(points):
        while len(hull) > 1 and ((hull[-1][0] - hull[-2][0]) * (y - hull[-2][1])
                                 - (hull[-1][1] - hull[-2][1]) * (x - hull[-2][0])) >= 0:
            hull.pop()
        hull.append((x, y))
    return float(np.interp(COST, *zip(*hull)))


def table7() -> pd.DataFrame:
    main = pd.read_csv(ROOT / "paper_inputs" / "csv" / "c_main_table_790.csv")
    rows = {label: {"At 790 GFLOPs": label} for label, _ in METHODS}
    for j, split in enumerate(SPLITS):
        name = ["Unseen", "Seen"][j]
        values = main[main.split == split].set_index("method")
        base = float(values.loc["dense frontier (matched cost)", "building_iou"])

        check(f"{split}: frontier recomputed from confusion counts", frontier(split), base, 1e-3)
        vs = pd.read_csv(RESULTS / "test_second_freeze" / f"inria_{split}_sbcf_vs.csv")
        vs = vs[np.isclose(vs.gflops, COST, atol=0.05)
                & (vs.other == "dense frontier (matched cost)")].iloc[0]
        sbcf = values.loc["SB-CF"]
        check(f"{split}: SB-CF IoU against the test CSV", sbcf.building_iou, vs.sbcf_iou, 1e-6)
        check(f"{split}: frontier against the test CSV", base, vs.other_iou, 1e-6)
        check(f"{split}: SB-CF gain against the test CSV", sbcf.minus_frontier_difference,
              vs.difference, 1e-6)

        for label, method in METHODS:
            row = values.loc[method]
            iou = float(row.building_iou)
            check(f"Table 7, {split}, {method}", iou, PAPER7[method][j], 0.0051)
            rows[label][f"{name} IoU"] = "-" if np.isnan(iou) else f"{iou:.2f}"
            if method == "dense frontier (matched cost)" or np.isnan(iou):
                text = "-"
            else:
                text = f"{iou - base:+.2f}"
                if method == "SB-CF":
                    text += (f" [{row.minus_frontier_ci_low:+.2f}, "
                             f"{row.minus_frontier_ci_high:+.2f}] "
                             f"(Holm p = {row.minus_frontier_p_holm:.3f})")
                elif row.minus_frontier_p_holm >= 0.05:
                    text += " ns"
            rows[label][f"{name} vs frontier"] = text
    return pd.DataFrame(rows.values())


def markdown(frame) -> str:
    lines = ["| " + " | ".join(frame.columns).replace("|err|", "\\|err\\|") + " |",
             "|" + "---|" * len(frame.columns)]
    lines += ["| " + " | ".join(row) + " |" for row in frame.astype(str).values.tolist()]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--markdown", action="store_true")
    args = parser.parse_args()
    show = markdown if args.markdown else lambda f: f.to_string(index=False)

    print("Table 4. Allocation rules, frozen tile score, test splits. IoU (%) at a matched\n"
          "20% budget; |err| = absolute error of the realised budget at the 20% target.\n")
    print(show(table4()))
    print("\nTable 7. Second freeze (SB-CF, designed after the first test run): Inria test\n"
          "building IoU (%) at a matched cost of 790 GFLOPs. ns = not significant (Holm).\n")
    print(show(table7()))

    print()
    if problems:
        print(f"{len(problems)} of {checked} checks FAILED:")
        print("\n".join(problems))
        return 1
    print(f"all {checked} checks passed: the values match the paper and the saved CSVs agree")
    return 0


if __name__ == "__main__":
    sys.exit(main())
