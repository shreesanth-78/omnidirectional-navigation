"""Compare trained policies in the 2D model and on a walking Go2 in MuJoCo.

Both simulators use the same episode seeds, so start, goal and obstacles are the same.
Needs scripts/fetch_go2.py once.
Example: python scripts/evaluate_physics.py runs/phase_08/pshield_seed0 --suites C4
"""

import argparse
import functools
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

# One thread per worker, set before numpy is loaded.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from evaluate import EVAL_SEED_START, load_run, variant_name, write_csv  # noqa: E402
from go2_nav.config import EnvCfg, apply_overrides  # noqa: E402
from go2_nav.curriculum import SUITES  # noqa: E402
from go2_nav.power import disable_power_throttling, keep_awake  # noqa: E402
from go2_nav.wrappers import make_env  # noqa: E402

# Joint damping of the robot model: as published, and close to none, as an estimate of how
# much the result depends on it.
SIMULATORS = {"2d": None, "walking": {}, "walking_low_damping": {"joint_damping": 0.1}}
COMMANDS = [
    (0, 0, 0), (0.1, 0, 0), (0.3, 0, 0), (0.6, 0, 0), (1, 0, 0), (-0.3, 0, 0), (-0.5, 0, 0),
    (0, 0.25, 0), (0, 0.5, 0), (0, -0.25, 0), (0, -0.5, 0), (0, 0, 0.5), (0, 0, 1),
    (0, 0, -0.5), (0, 0, -1), (0.5, 0.3, 0.5), (0.7, -0.5, -0.6), (-0.4, 0.4, 0.8),
]


def evaluate(run, suite, simulator, first, episodes):
    """One row per episode with the outcome and the error of the executed velocity."""
    from go2_nav.envs.go2_nav_walking import Go2NavWalkingEnv

    model, record = load_run(run)
    base = None
    if simulator != "2d":
        base = functools.partial(Go2NavWalkingEnv, **SIMULATORS[simulator])
    cfg = apply_overrides(EnvCfg(), record["env"])
    env = make_env(record["mode"], cfg, SUITES[suite], record.get("frames", 1), base)
    rows = []
    for seed in range(first, first + episodes):
        obs, _ = env.reset(seed=seed)
        done, errors = False, []
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, _, terminated, truncated, info = env.step(action)
            errors.append(env.unwrapped.vel - info["cmd"])
            done = terminated or truncated
        metrics = info["episode_metrics"]
        fall = env.unwrapped._fallen()
        error = np.abs(errors).mean(axis=0)
        rows.append({
            "variant": variant_name(Path(run).name), "train_seed": record["seed"], "suite": suite,
            "simulator": simulator, "eval_seed": seed, "success": float(metrics["success"]),
            "collision": float(metrics["collision"] and not fall), "fall": float(fall),
            **{k: float(metrics[k]) for k in ("timeout", "min_clearance", "time", "path_len", "shield_rate")},
            **{f"error_{k}": float(e) for k, e in zip(("vx", "vy", "wz"), error)},
        })
    return rows


def track(walker, simulator):
    """Mean velocity for constant commands after the robot has reached a steady gait."""
    from go2_nav.physics import WalkingGo2

    robot = WalkingGo2(walker, **SIMULATORS[simulator])
    rows = []
    for command in COMMANDS:
        robot.reset([0.0, 0.0], 0.0)
        robot.walk(command, 1.5)
        velocity = robot.walk(command, 3.0)
        rows.append({
            "walker": walker, "simulator": simulator,
            **{f"cmd_{k}": float(c) for k, c in zip(("vx", "vy", "wz"), command)},
            **{k: float(v) for k, v in zip(("vx", "vy", "wz"), velocity)},
            "fallen": int(robot.fallen),
        })
    return rows


def summarise(rows, samples=2000):
    """Means over seeds and episodes with intervals that resample both."""
    keys = list(rows[0])[5:]
    seeds = sorted({row["train_seed"] for row in rows})
    data = np.array([[[r[k] for k in keys] for r in rows if r["train_seed"] == s] for s in seeds])
    rng = np.random.default_rng(0)
    means = [
        data[rng.integers(len(seeds), size=len(seeds))[:, None], rng.integers(data.shape[1], size=data.shape[:2])]
        .mean((0, 1)) for _ in range(samples)
    ]
    low, high = np.percentile(means, [2.5, 97.5], axis=0)
    out = {k: rows[0][k] for k in ("variant", "suite", "simulator")}
    out |= {"seeds": len(seeds), "episodes": data.shape[0] * data.shape[1]}
    for i, key in enumerate(keys):
        out[key], out[f"{key}_low"], out[f"{key}_high"] = data[..., i].mean(), low[i], high[i]
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", nargs="*", type=Path)
    parser.add_argument("--suites", nargs="+", choices=SUITES, default=["C4"])
    parser.add_argument("--simulators", nargs="+", choices=SIMULATORS, default=["2d", "walking"])
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--tracking", nargs="+", metavar="WALKER", help="only test constant commands")
    parser.add_argument("--out", type=Path, default=ROOT / "runs" / "physics")
    args = parser.parse_args()
    keep_awake()
    args.out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(args.workers, initializer=disable_power_throttling) as pool:
        if args.tracking:
            jobs = [(w, s) for w in args.tracking for s in args.simulators if s != "2d"]
            rows = [row for part in pool.map(track, *zip(*jobs)) for row in part]
            write_csv(args.out / "tracking.csv", rows)
            return
        # Parts of 25 episodes, so that the slow walking episodes are spread evenly.
        jobs = [
            (run, suite, simulator, EVAL_SEED_START + i, min(25, args.episodes - i))
            for simulator in args.simulators for run in args.runs for suite in args.suites
            for i in range(0, args.episodes, 25)
        ]
        rows = [row for part in pool.map(evaluate, *zip(*jobs)) for row in part]
    write_csv(args.out / "episodes.csv", rows)
    groups = {}
    for row in rows:
        groups.setdefault((row["variant"], row["suite"], row["simulator"]), []).append(row)
    table = [summarise(group) for group in groups.values()]
    write_csv(args.out / "summary.csv", table)
    for row in table:
        print(
            f"{row['variant']:8s} {row['suite']:16s} {row['simulator']:20s} success {row['success']:.3f} "
            f"collision {row['collision']:.3f} fall {row['fall']:.3f} timeout {row['timeout']:.3f} "
            f"error {row['error_vx']:.2f} {row['error_vy']:.2f} {row['error_wz']:.2f}"
        )


if __name__ == "__main__":
    main()
