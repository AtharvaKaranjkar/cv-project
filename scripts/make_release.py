"""Zip the checkpoints needed by the reproduce script and the demo, with SHA-256.

    python scripts/make_release.py
Writes release/gainnet_checkpoints.zip (not committed) and release/SHA256SUMS.txt.
Paths inside the zip are checkpoints/<run_id>/best.pt.
"""
import zipfile

from gainnet.tables.builder import file_hash
from gainnet.utils import ROOT

RUNS = {"inria_dense2x_coarse": "SB-CF stage 1; dense 2x; demo",
        "inria_gate0_refiner_nocontext": "context-free refiner; full resolution; demo",
        "inria_coarse_A": "1024 coarse model (first freeze, E9)",
        "inria_refiner_A": "context refiner (first freeze)",
        "inria_dense3x_coarse": "dense 3x",
        "deepglobe_coarse_A": "DeepGlobe coarse (first freeze)",
        "deepglobe_refiner_A": "DeepGlobe refiner (first freeze)"}


def main():
    out = ROOT / "release"
    out.mkdir(exist_ok=True)
    archive = out / "gainnet_checkpoints.zip"
    lines, rows = [], ["| File in the zip | Used for | Size (MB) | SHA-256 |", "|---|---|---|---|"]
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
        for run_id, use in RUNS.items():
            path = ROOT / "checkpoints" / run_id / "best.pt"
            name = f"checkpoints/{run_id}/best.pt"
            digest = file_hash(path)
            z.write(path, name)
            lines.append(f"{digest}  {name}")
            rows.append(f"| `{name}` | {use} | {path.stat().st_size / 1e6:.1f} | `{digest}` |")
    digest = file_hash(archive)
    lines.append(f"{digest}  gainnet_checkpoints.zip")
    rows += [f"| **gainnet_checkpoints.zip** | all of the above | "
             f"{archive.stat().st_size / 1e6:.1f} | `{digest}` |"]
    (out / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    readme = ROOT / "README.md"
    text = readme.read_text(encoding="utf-8")
    start = text.index("<!-- release table -->")
    end = text.index("## 7.")
    readme.write_text(text[:start] + "<!-- release table -->\n\n" + "\n".join(rows) + "\n\n"
                      + text[end:], encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
