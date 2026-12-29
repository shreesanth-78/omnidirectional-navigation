"""Tests of the detector, the tracker, the predictions and their wrapper."""

import dataclasses
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from go2_nav.config import EnvCfg, LidarCfg, PredictionCfg  # noqa: E402
from go2_nav.obstacles import STATIC, ObstacleField  # noqa: E402
from go2_nav.spaces import HORIZONS, PRED  # noqa: E402
from go2_nav.tracking import Detector, Tracker, constant_velocity, visible  # noqa: E402
from go2_nav.wrappers import make_env  # noqa: E402

CLEAN = PredictionCfg(kind="cv", pos_noise=0.0, miss_prob=0.0)
ORIGIN = np.zeros(3)


def row(x, y, vx=0.0, vy=0.0, radius=0.3):
    return [x, y, vx, vy, radius]


def make_cfg(prediction=CLEAN, **changes):
    return dataclasses.replace(EnvCfg(), prediction=prediction, **changes)


def static_field(positions, radius=0.3):
    n = len(positions)
    return ObstacleField(
        positions, [radius] * n, [STATIC] * n, [0.0] * n, [0.0] * n, [0.1] * n, 6.0,
        np.random.default_rng(0),
    )


def test_hidden_far_and_blind_obstacles_are_not_detected():
    field = np.array([row(1, 0), row(3, 0), row(0, 2), row(-2, 0), row(0, -5.5)])
    np.testing.assert_array_equal(visible(ORIGIN, field), [True, False, True, True, True])
    np.testing.assert_array_equal(visible(ORIGIN, field, 90.0), [True, False, True, False, True])
    detector = Detector(CLEAN, LidarCfg(blind_deg=90.0))
    detector.reset(np.random.default_rng(0))
    assert detector.detect(ORIGIN, field)[:, 3].tolist() == [0, 2]


def test_detection_noise_and_misses():
    detector = Detector(PredictionCfg(), LidarCfg())
    detector.reset(np.random.default_rng(0))
    field = np.array([row(2, 1)])
    seen = [detector.detect(ORIGIN, field) for _ in range(4000)]
    found = np.vstack(seen)
    assert abs(1 - len(found) / 4000 - 0.05) < 0.015
    np.testing.assert_allclose(found[:, :2].mean(0), [2, 1], atol=0.01)
    np.testing.assert_allclose(found[:, :2].std(0), 0.05, atol=0.005)


def test_detections_are_delayed_like_the_lidar():
    detector = Detector(CLEAN, LidarCfg(delay=3))
    detector.reset(np.random.default_rng(0))
    seen = [detector.detect(ORIGIN, np.array([row(1 + 0.1 * i, 0)]))[0, 0] for i in range(6)]
    np.testing.assert_allclose(seen, [1.0, 1.0, 1.0, 1.0, 1.1, 1.2])


def test_tracker_learns_the_velocity_and_predicts_it():
    tracker = Tracker(PredictionCfg(), 0.1)
    rng = np.random.default_rng(1)
    velocity = np.array([0.8, -0.5])
    for i in range(30):
        position = velocity * 0.1 * i + rng.normal(0, 0.05, 2)
        tracker.update(np.array([[*position, 0.3, 0]]))
    assert len(tracker) == 1
    np.testing.assert_allclose(tracker.vel[0], velocity, atol=0.3)
    predicted = constant_velocity(tracker, HORIZONS)
    np.testing.assert_allclose(predicted[:, 0] - tracker.pos[0], np.outer(HORIZONS, tracker.vel[0]))


def test_tracks_keep_their_identity_and_survive_short_gaps():
    tracker = Tracker(CLEAN, 0.1)
    for i in range(40):
        rows = [[0.1 * i, 0.0, 0.3, 0], [4 - 0.1 * i, 1.0, 0.3, 1]]
        tracker.update(np.array(rows[1:] if 12 <= i < 18 else rows))
        assert len(tracker) == 2
    np.testing.assert_allclose(tracker.vel, [[1, 0], [-1, 0]], atol=0.05)
    assert tracker.truth.tolist() == [0, 1]
    for _ in range(CLEAN.max_misses + 1):
        tracker.update(np.zeros((0, 4)))
    assert len(tracker) == 0


def test_static_obstacle_reads_like_the_lidar():
    cfg = make_cfg(lidar=LidarCfg(noise=False))
    env = make_env("omni", cfg, "C0")
    env.reset(seed=0)
    base = env.unwrapped
    base.set_state([0.0, 0.0], 0.4, [4.0, 4.0], static_field([[2.0, 0.0], [0.0, -1.5]]))
    env.tracker.reset()
    obs, *_ = env.step(np.zeros(3))
    lidar, predicted = obs[:36], obs[PRED].reshape(3, 36)
    hit = predicted[0] < 1.0
    assert 2 <= hit.sum() <= 12
    np.testing.assert_allclose(predicted[:, hit], np.tile(lidar[hit], (3, 1)), atol=1e-5)


def test_wrapper_only_changes_the_prediction_slots():
    plain, filled = make_env("omni", EnvCfg(), "C4"), make_env("omni", make_cfg(PredictionCfg("cv")), "C4")
    rng = np.random.default_rng(0)
    used = 0
    for seed in range(5):
        a, b = plain.reset(seed=seed)[0], filled.reset(seed=seed)[0]
        done = False
        while not done:
            assert filled.observation_space.contains(b)
            assert (a[PRED] == 0.0).all()
            used += (b[PRED] < 1.0).any()
            b = b.copy()
            b[PRED] = 0.0
            np.testing.assert_array_equal(a, b)
            action = rng.uniform(-1, 1, 3)
            a, ra, terminated, truncated, _ = plain.step(action)
            b, rb, *_ = filled.step(action)
            assert ra == rb
            done = terminated or truncated
    assert used > 100


def test_predictions_are_reproducible():
    def rollout():
        env = make_env("omni", make_cfg(PredictionCfg("cv")), "C4")
        obs = [env.reset(seed=3)[0].copy()]
        for _ in range(20):
            obs.append(env.step([0.3, 0.1, 0.2])[0].copy())
        return np.array(obs)

    np.testing.assert_array_equal(rollout(), rollout())
