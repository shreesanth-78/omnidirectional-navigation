"""Measure the error of the obstacle predictions while a trained policy drives.

FDE is the distance between predicted and true position at a horizon. ADE is the mean
distance over all steps up to the horizon. Positions at 0.25 s are interpolated.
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


def collect(run, suite, seeds, overrides=None):
    """Errors with shape (predictors, tracks, horizons, 2) and the kind of each track."""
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
    errors, kinds = [], []
    for seed in seeds:
        obs, _ = env.reset(seed=seed)
        base, tracker, done = env.unwrapped, env.tracker, False
        truth, steps = [base.obstacles.pos.copy()], []
        while True:
            steps.append((tracker.truth.copy(), [p(tracker, grid) for p in PREDICTORS.values()]))
            if done:
                break
            if not fill:
                obs[36:144] = 0.0
            obs, _, terminated, truncated, _ = env.step(model.predict(obs, deterministic=True)[0])
            truth.append(base.obstacles.pos.copy())
            done = terminated or truncated
        truth = np.array(truth)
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
    return np.concatenate(errors, axis=1), np.concatenate(kinds)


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
        for kind in [None, *np.unique(kinds)]:
            picked = np.ones(len(kinds), bool) if kind is None else kinds == kind
            for i, name in enumerate(PREDICTORS):
                for h, horizon in enumerate(HORIZONS):
                    ade, fde = errors[i, picked, h].mean(axis=0)
                    rows.append(
                        {
                            "suite": suite, "kind": "all" if kind is None else KINDS[kind],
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
