"""Measure the error of the obstacle predictions while a trained policy drives.

FDE is the distance between predicted and true position at a horizon. ADE is the mean
distance over all steps up to the horizon. Positions at 0.25 s are interpolated.

The groups "change ahead" and "change before" hold the predictions with a sudden velocity
change of the obstacle in the next second, or else in the last half second.
"""

import argparse
import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from go2_nav.config import EnvCfg, apply_overrides  # noqa: E402
from go2_nav.curriculum import EVAL_SEED_START, SUITES  # noqa: E402
from go2_nav.obstacles import KINDS  # noqa: E402
from go2_nav.power import disable_power_throttling, keep_awake  # noqa: E402
from go2_nav.spaces import HORIZONS  # noqa: E402
from go2_nav.tracking import PREDICTORS  # noqa: E402
from go2_nav.wrappers import make_env  # noqa: E402

# Velocity jump in one step, in m/s, that counts as a sudden change.
SUDDEN = 0.3
MOTIONS = ("steady", "change ahead", "change before")


def collect(run, suite, seeds, overrides=None):
    """Errors with shape (predictors, tracks, horizons, 2), kinds and motion groups."""
    import torch
    from stable_baselines3 import PPO

    torch.set_num_threads(1)
    record = json.loads((Path(run) / "config.json").read_text(encoding="utf-8"))
    model = PPO.load(Path(run) / "model", device="cpu")
    cfg = apply_overrides(EnvCfg(), record["env"])
    fill = cfg.prediction.kind != "none"
    cfg = apply_overrides(cfg, {"prediction": {"kind": "cv", **(overrides or {})}})
    env = make_env(record["mode"], cfg, SUITES[suite])
    dt = cfg.dt
    times = [np.append(np.arange(1, int(h / dt + 1e-9) + 1) * dt, h) for h in HORIZONS]
    times = [np.unique(np.round(t, 6)) for t in times]
    grid = np.unique(np.concatenate(times))
    errors, kinds, motions = [], [], []
    for seed in seeds:
        obs, _ = env.reset(seed=seed)
        base, tracker, done = env.unwrapped, env.tracker, False
        truth, steps = [base.obstacles.pos.copy()], []
        velocity = [base.obstacles.vel.copy()]
        while True:
            steps.append((tracker.truth.copy(), [p(tracker, grid, base) for p in PREDICTORS.values()]))
            if done:
                break
            if not fill:
                obs[36:144] = 0.0
            obs, _, terminated, truncated, _ = env.step(model.predict(obs, deterministic=True)[0])
            truth.append(base.obstacles.pos.copy())
            velocity.append(base.obstacles.vel.copy())
            done = terminated or truncated
        truth = np.array(truth)
        # A change is a jump of at least SUDDEN from one step to the next.
        jump = np.linalg.norm(np.diff(velocity, axis=0, prepend=velocity[:1]), axis=-1) > SUDDEN
        last = int(np.ceil(max(HORIZONS) / dt - 1e-9))
        for t, (index, predicted) in enumerate(steps[: max(len(truth) - last, 0)]):
            if not len(index):
                continue
            low = np.floor(grid / dt + 1e-9).astype(int)
            part = (grid / dt - low)[:, None, None]
            high = np.minimum(low + 1, last)
            future = (1 - part) * truth[t + low][:, index] + part * truth[t + high][:, index]
            gap = np.linalg.norm(np.array(predicted) - future, axis=-1)
            errors.append(
                np.stack(
                    [
                        np.stack([gap[:, np.isin(grid, w)].mean(1), gap[:, grid == w[-1]][:, 0]], -1)
                        for w in times
                    ],
                    axis=2,
                )
            )
            kinds.append(base.obstacles.kind[index])
            ahead = jump[t + 1 : t + last + 1, index].any(axis=0)
            before = jump[max(t - 4, 0) : t + 1, index].any(axis=0)
            motions.append(np.where(ahead, 1, np.where(before, 2, 0)))
    return np.concatenate(errors, axis=1), np.concatenate(kinds), np.concatenate(motions)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run", type=Path)
    parser.add_argument("--suites", nargs="+", choices=SUITES, default=["C4", "heldout_chaser", "heldout_erratic"])
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--out", type=Path, required=True, help="csv file")
    args = parser.parse_args()
    keep_awake()

    seeds = np.array_split(np.arange(EVAL_SEED_START, EVAL_SEED_START + args.episodes), 4)
    jobs = [(args.run, suite, [int(s) for s in part]) for suite in args.suites for part in seeds]
    with ProcessPoolExecutor(args.workers, initializer=disable_power_throttling) as pool:
        results = list(pool.map(collect, *zip(*jobs)))
    rows = []
    for suite in args.suites:
        parts = [r for job, r in zip(jobs, results) if job[1] == suite]
        errors = np.concatenate([p[0] for p in parts], axis=1)
        kinds = np.concatenate([p[1] for p in parts])
        motions = np.concatenate([p[2] for p in parts])
        groups = {"all": np.ones(len(kinds), bool)}
        groups.update({KINDS[k]: kinds == k for k in np.unique(kinds)})
        groups.update({name: motions == i for i, name in enumerate(MOTIONS)})
        for group, picked in groups.items():
            if not picked.any():
                continue
            for i, name in enumerate(PREDICTORS):
                for h, horizon in enumerate(HORIZONS):
                    ade, fde = errors[i, picked, h].mean(axis=0)
                    rows.append(
                        {
                            "suite": suite, "group": group,
                            "predictor": name, "horizon": horizon, "predictions": int(picked.sum()),
                            "ade": round(float(ade), 4), "fde": round(float(fde), 4),
                        }
                    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(*row.values())


if __name__ == "__main__":
    main()
