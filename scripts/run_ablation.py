"""Train the runs of a phase, several seeds of each variant.

Phase 3 compares PPO with and without shaping and curriculum. Phase 4 compares a
recurrent policy with a stack of the last 10 observations. Phase 5 trains the Phase 3
policy with the safety shield. Phase 6 adds constant-velocity predictions
and Phase 7 uses the learned predictor instead. Phase 8 also gives the predictions to the
shield. Phase 10 trains both baselines with five seeds and adds seeds 3 and 4 to the rows of
the earlier phases.

Finished runs are skipped and interrupted runs continue from their checkpoint, so the
same command can be repeated after a shutdown.
"""

import argparse
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PHASES = {
    "phase_03": {
        "full": ["--algo", "ppo"],
        "no_shaping": ["--algo", "ppo", "--no-shaping"],
        "no_curriculum": ["--algo", "ppo", "--no-curriculum"],
        "neither": ["--algo", "ppo", "--no-shaping", "--no-curriculum"],
    },
    "phase_04": {
        "lstm": ["--algo", "recurrent_ppo", "--device", "cuda"],
        "stack10": ["--algo", "ppo", "--frames", "10"],
    },
    "phase_05": {
        "shield": ["--algo", "ppo", "--shield"],
    },
    "phase_06": {
        "cv": ["--algo", "ppo", "--shield", "--prediction", "cv"],
    },
    "phase_07": {
        "nn": ["--algo", "ppo", "--shield", "--prediction", "nn"],
    },
    "phase_08": {
        "pshield": ["--algo", "ppo", "--predictive-shield", "--prediction", "nn"],
    },
}
PHASES["phase_10"] = {
    "dqn": ["--algo", "dqn", "--mode", "discrete"],
    "diff": ["--algo", "ppo", "--mode", "diff"],
    "full": PHASES["phase_03"]["full"],
    "lstm": PHASES["phase_04"]["lstm"],
    "shield": PHASES["phase_05"]["shield"],
    "cv": PHASES["phase_06"]["cv"],
    "nn": PHASES["phase_07"]["nn"],
    "pshield": PHASES["phase_08"]["pshield"],
}


def default_seeds(phase, variant):
    if phase != "phase_10":
        return [0, 1, 2]
    return [0, 1, 2, 3, 4] if variant in ("dqn", "diff") else [3, 4]


def run(variant, options, seed, steps, out):
    folder = out / f"{variant}_seed{seed}"
    if (folder / "training.json").exists():
        return folder.name, "already finished"
    folder.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable, str(ROOT / "scripts" / "train.py"), "--mode", "omni",
        "--seed", str(seed), "--steps", str(steps), "--last-stage", "C4", "--resume",
        "--out", str(folder), *options,
    ]
    with open(folder / "output.txt", "a", encoding="utf-8") as log:
        code = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT).returncode
    return folder.name, "finished" if code == 0 else f"failed with code {code}"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("phase", choices=PHASES)
    parser.add_argument("--variants", nargs="+", help="default: all variants of the phase")
    parser.add_argument("--seeds", nargs="+", type=int, help="default: those of the phase")
    parser.add_argument("--steps", type=int, default=3_000_000)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--out", type=Path, help="default: runs/<phase>")
    args = parser.parse_args()
    options = PHASES[args.phase]
    variants = args.variants or list(options)
    if not set(variants) <= set(options):
        parser.error(f"variants of {args.phase}: {', '.join(options)}")
    out = args.out or ROOT / "runs" / args.phase

    jobs = [
        (variant, seed) for variant in variants
        for seed in args.seeds or default_seeds(args.phase, variant)
    ]
    jobs.sort(key=lambda job: job[1])
    failed = False
    with ThreadPoolExecutor(args.workers) as pool:
        futures = [pool.submit(run, v, options[v], s, args.steps, out) for v, s in jobs]
        for future in futures:
            name, status = future.result()
            failed |= status.startswith("failed")
            print(f"{name}: {status}", flush=True)
    sys.exit(failed)


if __name__ == "__main__":
    main()
