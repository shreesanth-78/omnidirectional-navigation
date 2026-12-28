"""Train omnidirectional PPO with and without shaping and curriculum.

Finished runs are skipped and interrupted runs continue from their checkpoint, so the
same command can be repeated after a shutdown.
"""

import argparse
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VARIANTS = {
    "full": [],
    "no_shaping": ["--no-shaping"],
    "no_curriculum": ["--no-curriculum"],
    "neither": ["--no-shaping", "--no-curriculum"],
}


def run(variant, seed, steps, out):
    folder = out / f"{variant}_seed{seed}"
    if (folder / "training.json").exists():
        return folder.name, "already finished"
    folder.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable, str(ROOT / "scripts" / "train.py"), "--algo", "ppo", "--mode", "omni",
        "--seed", str(seed), "--steps", str(steps), "--last-stage", "C4", "--resume",
        "--out", str(folder), *VARIANTS[variant],
    ]
    with open(folder / "output.txt", "a", encoding="utf-8") as log:
        code = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT).returncode
    return folder.name, "finished" if code == 0 else f"failed with code {code}"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--steps", type=int, default=3_000_000)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--out", type=Path, default=ROOT / "runs" / "phase_03")
    args = parser.parse_args()

    jobs = [(variant, seed) for seed in args.seeds for variant in args.variants]
    failed = False
    with ThreadPoolExecutor(args.workers) as pool:
        futures = [pool.submit(run, v, s, args.steps, args.out) for v, s in jobs]
        for future in futures:
            name, status = future.result()
            failed |= status.startswith("failed")
            print(f"{name}: {status}", flush=True)
    sys.exit(failed)


if __name__ == "__main__":
    main()
