"""Evaluate trained policies on fixed seeds and write csv tables.

Example: python scripts/evaluate.py runs/ppo_diff_seed0 --suites C1 C2 --out docs/results/phase_02
"""

import argparse
import csv
import json
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from go2_nav.config import PREDICTIVE_SHIELD_OVERRIDES, EnvCfg, apply_overrides  # noqa: E402
from go2_nav.curriculum import EVAL_SEED_START, SUITES  # noqa: E402
from go2_nav.power import disable_power_throttling, keep_awake  # noqa: E402
from go2_nav.predictor import fingerprint  # noqa: E402
from go2_nav.tracking import PREDICTORS, visible  # noqa: E402
from go2_nav.wrappers import make_env  # noqa: E402

# Sensor conditions, applied at evaluation only.
SENSORS = {
    "nominal": {},
    **{f"blind_{deg}": {"lidar": {"blind_deg": float(deg)}} for deg in (90, 180, 270)},
    **{f"delay_{steps}": {"lidar": {"delay": steps}} for steps in (1, 3, 5)},
    # Noise of the LiDAR ranges and of the detections, as a multiple of the normal noise.
    **{
        f"noise_{k}": {
            "lidar": {"sigma_abs": 0.01 * k, "sigma_rel": 0.01 * k},
            "prediction": {"pos_noise": 0.05 * k},
        }
        for k in (3, 6, 10)
    },
}
# Shields that can replace the one used in training.
SHIELDS = {
    "off": {"shield": {"enabled": False, "predictive": False}},
    "on": {"shield": {"enabled": True, "predictive": False}},
    "predictive": {"shield": {"enabled": True, **PREDICTIVE_SHIELD_OVERRIDES["shield"]}},
    "no_margin": {"shield": {"enabled": True, "predictive": True, "k_sigma": 0.0}},
}
METRICS = (
    "success", "collision", "timeout", "min_clearance", "path_len", "time", "mean_jerk", "return",
    "cmd_jerk", "shield_rate", "shield_trim", "hidden_collision",
)
# Steps before a collision in which the obstacle is checked for being out of view.
HIDDEN_STEPS = 5


def load_run(run):
    """Return the model and the training record of a run folder."""
    import torch
    from sb3_contrib import RecurrentPPO
    from stable_baselines3 import DQN, PPO

    torch.set_num_threads(1)
    record = json.loads((Path(run) / "config.json").read_text(encoding="utf-8"))
    algorithm = {"dqn": DQN, "ppo": PPO, "recurrent_ppo": RecurrentPPO}[record["algo"]]
    model = algorithm.load(Path(run) / "model", device="cpu")
    return model, record


def shield_name(cfg):
    if not cfg.enabled:
        return "off"
    if not cfg.predictive:
        return "on"
    return "predictive" if cfg.k_sigma else "no_margin"


def hidden_collision(history, blind_deg, half_size):
    """Whether the robot hit an obstacle that was seen before but hidden shortly before."""
    pose, field = history[-1]
    if not len(field):
        return False
    gaps = np.hypot(*(field[:, :2] - pose[:2]).T) - field[:, 4]
    if gaps.min() > half_size - np.abs(pose[:2]).max():
        return False
    seen = [visible(p, f, blind_deg)[gaps.argmin()] for p, f in history]
    return any(seen[:-HIDDEN_STEPS]) and not all(seen[-HIDDEN_STEPS:])


def evaluate(run, suite, episodes, sensor="nominal", shield="trained", prediction="trained"):
    """Run the deterministic policy and return one row per episode."""
    model, record = load_run(run)
    cfg = apply_overrides(EnvCfg(), record["env"])
    cfg = apply_overrides(cfg, SENSORS[sensor])
    if shield != "trained":
        cfg = apply_overrides(cfg, SHIELDS[shield])
    if prediction != "trained":
        cfg = apply_overrides(cfg, {"prediction": {"kind": prediction}})
    if cfg.prediction.kind == "nn" and record.get("predictor", fingerprint()) != fingerprint():
        raise ValueError(f"{run} was trained with other predictor weights")
    env = make_env(record["mode"], cfg, SUITES[suite], record.get("frames", 1))
    rows = []
    for i in range(episodes):
        seed = EVAL_SEED_START + i
        obs, _ = env.reset(seed=seed)
        latency, done, history = [], False, []
        memory, first = None, np.ones(1, dtype=bool)
        while not done:
            start = time.perf_counter()
            action, memory = model.predict(
                obs, state=memory, episode_start=first, deterministic=True
            )
            latency.append(time.perf_counter() - start)
            first = np.zeros(1, dtype=bool)
            obs, _, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            history.append((info["robot_pose"], info["gt_obstacles"]))
        metrics = info["episode_metrics"]
        metrics["hidden_collision"] = metrics["collision"] and hidden_collision(
            history, cfg.lidar.blind_deg, cfg.half_size
        )
        rows.append(
            {
                "run": Path(run).name, "algo": record["algo"], "mode": record["mode"],
                "train_seed": record["seed"], "suite": suite, "sensor": sensor,
                "shield": shield_name(cfg.shield),
                "prediction": cfg.prediction.kind, "eval_seed": seed,
                **{k: float(metrics[k]) for k in METRICS},
                "latency_ms": 1000.0 * float(np.median(latency)),
            }
        )
    return rows


def bootstrap_ci(values, samples=5000, seed=0):
    """95% percentile interval of the mean over episodes."""
    values = np.asarray(values, dtype=float)
    index = np.random.default_rng(seed).integers(len(values), size=(samples, len(values)))
    return np.percentile(values[index].mean(axis=1), [2.5, 97.5])


def summarise(rows):
    """Mean and interval of every metric for one run on one suite."""
    out = {k: rows[0][k] for k in ("run", "algo", "mode", "train_seed", "suite", "sensor", "shield", "prediction")}
    out["episodes"] = len(rows)
    for key in METRICS:
        values = [row[key] for row in rows]
        low, high = bootstrap_ci(values)
        out[key], out[f"{key}_low"], out[f"{key}_high"] = np.mean(values), low, high
    clearances = np.sort([row["min_clearance"] for row in rows])
    out["worst10_clearance"] = clearances[: max(1, len(rows) // 10)].mean()
    out["latency_ms"] = np.median([row["latency_ms"] for row in rows])
    return out


def aggregate(rows, samples=2000):
    """Mean over training seeds for one policy variant on one suite.

    The interval resamples training seeds first and then episodes, so it covers both the
    spread between seeds and between episodes. With few seeds it is only a rough guide.
    """
    seeds = sorted({row["train_seed"] for row in rows})
    out = {k: rows[0][k] for k in ("algo", "mode", "suite", "sensor", "shield", "prediction")}
    out = {"variant": variant_name(rows[0]["run"]), **out, "seeds": len(seeds)}
    rng = np.random.default_rng(0)
    groups = [[row for row in rows if row["train_seed"] == seed] for seed in seeds]
    data = np.array([[[row[k] for k in METRICS] for row in group] for group in groups])
    n_seeds, n_episodes = data.shape[:2]
    means = np.empty((samples, len(METRICS)))
    for i in range(samples):
        picked = rng.integers(n_seeds, size=n_seeds)[:, None]
        means[i] = data[picked, rng.integers(n_episodes, size=(n_seeds, n_episodes))].mean((0, 1))
    low, high = np.percentile(means, [2.5, 97.5], axis=0)
    for j, key in enumerate(METRICS):
        per_seed = data[:, :, j].mean(axis=1)
        out[key], out[f"{key}_low"], out[f"{key}_high"] = per_seed.mean(), low[j], high[j]
        out[f"{key}_seed_min"], out[f"{key}_seed_max"] = per_seed.min(), per_seed.max()
    clearances = np.sort(data[:, :, METRICS.index("min_clearance")], axis=1)
    out["worst10_clearance"] = clearances[:, : max(1, n_episodes // 10)].mean()
    out["latency_ms"] = np.median([row["latency_ms"] for row in rows])
    return out


def variant_name(run):
    """Name of a run without its training seed."""
    return re.sub(r"_seed\d+$", "", run)


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, rows[0].keys())
        writer.writeheader()
        for row in rows:
            writer.writerow({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--suites", nargs="+", choices=SUITES, default=["C0", "C1", "C2"])
    parser.add_argument("--sensors", nargs="+", choices=SENSORS, default=["nominal"])
    parser.add_argument(
        "--shields", nargs="+", choices=("trained", *SHIELDS), default=["trained"],
        help="shield during evaluation, default as in training",
    )
    parser.add_argument(
        "--predictions", nargs="+", choices=("trained", *PREDICTORS), default=["trained"],
        help="predictor during evaluation, default as in training",
    )
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--out", type=Path, default=ROOT / "runs" / "evaluation")
    args = parser.parse_args()
    keep_awake()

    jobs = [
        (run, suite, args.episodes, sensor, shield, prediction)
        for run in args.runs for suite in args.suites for sensor in args.sensors
        for shield in args.shields for prediction in args.predictions
    ]
    with ProcessPoolExecutor(
        min(args.workers, len(jobs)), initializer=disable_power_throttling
    ) as pool:
        results = list(pool.map(evaluate, *zip(*jobs)))
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / "episodes.csv", [row for rows in results for row in rows])
    table = [summarise(rows) for rows in results]
    write_csv(args.out / "summary.csv", table)
    groups = {}
    for rows in results:
        key = (variant_name(rows[0]["run"]), *(rows[0][k] for k in ("suite", "sensor", "shield", "prediction")))
        groups.setdefault(key, []).extend(rows)
    write_csv(args.out / "by_variant.csv", [aggregate(rows) for rows in groups.values()])
    for row in table:
        print(
            f"{row['run']:22s} {row['suite']:16s} {row['sensor']:9s} shield {row['shield']:10s} prediction {row['prediction']:6s} success {row['success']:.3f} "
            f"[{row['success_low']:.3f}, {row['success_high']:.3f}]  "
            f"collision {row['collision']:.3f}  timeout {row['timeout']:.3f}"
        )


if __name__ == "__main__":
    main()
