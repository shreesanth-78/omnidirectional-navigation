"""Pack the trained policies of all nine rows and the predictor for a release.

The archive keeps the folders of the project. Unpacked in the project folder, all evaluation
commands work without training.

Example: python scripts/package_models.py --out runs/release/go2-nav-models.zip
"""

import argparse
import hashlib
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from evaluate_all import ROWS, SEEDS, run_folder  # noqa: E402

FILES = ("model.zip", "config.json", "training.json")


def package(runs, predictor, out):
    """Write the archive and return its SHA-256 hash."""
    folders = sorted({run_folder(runs, row, seed) for row in ROWS for seed in SEEDS})
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.write(predictor, "checkpoints/predictor.npz")
        for folder in folders:
            for name in FILES:
                archive.write(folder / name, f"runs/{folder.parent.name}/{folder.name}/{name}")
    return hashlib.sha256(out.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", type=Path, default=ROOT / "runs")
    parser.add_argument("--predictor", type=Path, default=ROOT / "checkpoints" / "predictor.npz")
    parser.add_argument("--out", type=Path, default=ROOT / "runs" / "release" / "go2-nav-models.zip")
    args = parser.parse_args()
    print(f"{package(args.runs, args.predictor, args.out)}  {args.out.name}")


if __name__ == "__main__":
    main()
