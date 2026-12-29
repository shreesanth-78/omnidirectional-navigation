"""Learned obstacle predictor. A small network that runs in numpy."""

import hashlib
from functools import lru_cache
from pathlib import Path

import numpy as np

from .spaces import HORIZONS

# Written by scripts/train_predictor.py. The folder is not in git.
WEIGHTS = Path(__file__).resolve().parents[1] / "checkpoints" / "predictor.npz"


def features(tracker):
    """Inputs for every track, in a frame along its estimated velocity.

    They hold the detections of the last second relative to the track, which of them
    exist, and the speed, radius, age and time since the last detection.
    """
    angle = np.arctan2(tracker.vel[:, 1], tracker.vel[:, 0])
    cos, sin = np.cos(angle)[:, None], np.sin(angle)[:, None]
    seen = tracker.history[:, :, 2]
    x, y = np.moveaxis((tracker.history[:, :, :2] - tracker.pos[:, None]) * seen[..., None], 2, 0)
    speed = np.hypot(tracker.vel[:, 0], tracker.vel[:, 1])
    inputs = np.column_stack(
        [
            cos * x + sin * y, cos * y - sin * x, seen, speed, tracker.radius,
            np.minimum(tracker.hits, 20) / 20.0, tracker.misses / 10.0,
        ]
    )
    return inputs, np.concatenate([cos, sin], axis=1)


@lru_cache(maxsize=1)
def load_weights():
    with np.load(WEIGHTS) as data:
        return {k: data[k] for k in data.files}


def fingerprint():
    """Hash of the weights file, stored with every run that uses it."""
    return hashlib.sha256(WEIGHTS.read_bytes()).hexdigest()[:16]


def forward(weights, inputs):
    """Corrections to constant velocity, (tracks, horizons, 2), and standard deviations."""
    x = (inputs - weights["mean"]) / weights["scale"]
    for i in range(2):
        x = np.maximum(x @ weights[f"w{i}"].T + weights[f"b{i}"], 0.0)
    x = x @ weights["w2"].T + weights["b2"]
    n = len(HORIZONS)
    return x[:, : 2 * n].reshape(-1, n, 2), np.exp(x[:, 2 * n :])


def predict_with_std(tracker, weights=None):
    """Positions (horizons, tracks, 2) and standard deviations (horizons, tracks)."""
    inputs, frame = features(tracker)
    offset, std = forward(weights or load_weights(), inputs)
    cos, sin = frame[:, :1], frame[:, 1:]
    world = np.stack(
        [cos * offset[..., 0] - sin * offset[..., 1], sin * offset[..., 0] + cos * offset[..., 1]], -1
    )
    straight = tracker.pos + np.asarray(HORIZONS)[:, None, None] * tracker.vel
    return straight + np.moveaxis(world, 1, 0), std.T


def interpolate(times, points, wanted):
    """Linear interpolation of points (times, tracks, 2) at the wanted times."""
    times, wanted = np.asarray(times), np.asarray(wanted)
    high = np.clip(np.searchsorted(times, wanted - 1e-9), 1, len(times) - 1)
    part = (wanted - times[high - 1]) / (times[high] - times[high - 1])
    return points[high - 1] + part[:, None, None] * (points[high] - points[high - 1])


def deviations(tracker, kind):
    """Standard deviations (horizons, tracks) of a predictor for the predictive shield."""
    if kind == "nn":
        return predict_with_std(tracker)[1]
    if kind == "oracle":
        return np.zeros((len(HORIZONS), len(tracker)))
    raise ValueError(f"The predictor {kind} has no uncertainty for the predictive shield")


def learned(tracker, horizons, env=None):
    """Mean prediction of the network. Times between its horizons are interpolated."""
    points = np.concatenate([tracker.pos[None], predict_with_std(tracker)[0]])
    return interpolate((0.0, *HORIZONS), points, horizons)


def oracle(tracker, horizons, env):
    """True future of the tracked obstacles, replayed with their own random stream.

    The robot is assumed to keep its current velocity. Obstacles that react to the robot
    therefore move a little differently when it does not. For upper bounds only.
    """
    dt = env.cfg.dt
    field = env.obstacles.clone()
    velocity = env._world_velocity(env.yaw)
    points = [field.pos.copy()]
    for i in range(int(np.ceil(max(horizons) / dt - 1e-9))):
        field.step(dt, env.pos + i * dt * velocity, velocity, env.cfg.robot_radius)
        points.append(field.pos.copy())
    points = np.array(points)[:, tracker.truth]
    return interpolate(np.arange(len(points)) * dt, points, horizons)
