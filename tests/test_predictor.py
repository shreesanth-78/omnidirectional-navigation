"""Tests of the learned predictor and the oracle."""

import dataclasses
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from conftest import N_INPUTS, make_weights  # noqa: E402
from evaluate import evaluate  # noqa: E402
from go2_nav.config import EnvCfg, PredictionCfg  # noqa: E402
from go2_nav.obstacles import RANDOM_TURN, STATIC, STOP_AND_GO  # noqa: E402
from go2_nav.predictor import features, forward, interpolate, learned, oracle, predict_with_std  # noqa: E402
from go2_nav.spaces import HORIZONS, PRED  # noqa: E402
from go2_nav.tracking import HISTORY, Tracker, constant_velocity  # noqa: E402
from go2_nav.wrappers import make_env  # noqa: E402
from train import train  # noqa: E402
from train_predictor import fit  # noqa: E402

def track(angle=0.0, shift=(0.0, 0.0), steps=15):
    """Tracker after following two obstacles, one of them with a gap."""
    tracker = Tracker(PredictionCfg(), 0.1)
    rng = np.random.default_rng(0)
    turn = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    for i in range(steps):
        rows = np.array([[0.08 * i, 0.0], [3.0, 2.0 - 0.05 * i]]) + rng.normal(0, 0.03, (2, 2))
        rows = np.column_stack([rows @ turn.T + shift, [0.3, 0.4], [0, 1]])
        tracker.update(rows[:1] if i in (9, 10) else rows)
    return tracker


def test_network_without_output_is_constant_velocity(weights_file):
    np.savez(weights_file, **make_weights(0.0))
    tracker = track()
    np.testing.assert_allclose(learned(tracker, HORIZONS), constant_velocity(tracker, HORIZONS))


def test_history_holds_the_detections_of_the_last_second():
    tracker = track()
    assert tracker.history.shape == (2, HISTORY, 3)
    assert tracker.history[0, :, 2].all()
    assert (tracker.history[1, :, 2] == 0).nonzero()[0].tolist() == [4, 5]
    inputs, _ = features(tracker)
    assert inputs.shape == (2, N_INPUTS) and np.isfinite(inputs).all()


def test_prediction_turns_and_moves_with_the_scene(weights_file):
    angle, shift = 1.1, np.array([2.0, -1.0])
    turn = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    plain, std = predict_with_std(track())
    moved, moved_std = predict_with_std(track(angle, shift))
    np.testing.assert_allclose(moved, plain @ turn.T + shift, atol=1e-9)
    np.testing.assert_allclose(moved_std, std, atol=1e-9)
    assert std.shape == (len(HORIZONS), 2) and (std > 0).all()
    np.testing.assert_allclose(learned(track(), HORIZONS), plain)


def test_empty_tracker(weights_file):
    assert learned(Tracker(PredictionCfg(), 0.1), HORIZONS).shape == (len(HORIZONS), 0, 2)


def test_fit_learns_a_correction_and_its_uncertainty():
    rng = np.random.default_rng(0)

    def data(n):
        x = rng.normal(size=(n, 5)).astype(np.float32)
        y = np.zeros((n, len(HORIZONS), 2), dtype=np.float32)
        y[..., 0] = x[:, :1] + 0.1 * rng.normal(size=(n, 1))
        y[..., 1] = 0.1 * rng.normal(size=(n, 1))
        return x, y

    valid = data(1000)
    weights, history = fit(data(20_000), valid, epochs=15, seed=0)
    assert history.min() < 0.2 < np.linalg.norm(valid[1], axis=-1).mean()
    _, std = forward(weights, valid[0])
    assert 0.07 < np.median(std) < 0.15


def test_oracle_knows_the_future_of_obstacles_that_ignore_the_robot():
    cfg = dataclasses.replace(EnvCfg(), prediction=PredictionCfg("oracle"))
    env = make_env("omni", cfg, "C4")
    base, rng, checked = env.unwrapped, np.random.default_rng(0), 0
    for seed in range(8):
        env.reset(seed=seed)
        positions, predictions, done = [base.obstacles.pos.copy()], [], False
        while not done:
            predictions.append((env.tracker.truth.copy(), env.predicted.copy()))
            done = any(env.step(rng.uniform(-1, 1, 3))[2:4])
            positions.append(base.obstacles.pos.copy())
        kind = base.obstacles.kind
        for t, (index, predicted) in enumerate(predictions[: max(len(positions) - 10, 0)]):
            free = np.isin(kind[index], (STATIC, RANDOM_TURN, STOP_AND_GO))
            future = interpolate(np.arange(11) * 0.1, np.array(positions[t : t + 11]), HORIZONS)
            np.testing.assert_allclose(predicted[:, free], future[:, index[free]], atol=1e-9)
            checked += free.sum()
    assert checked > 300


@pytest.mark.parametrize("kind", ["nn", "oracle"])
def test_predictors_do_not_change_the_simulation(weights_file, kind):
    envs = [
        make_env("omni", dataclasses.replace(EnvCfg(), prediction=PredictionCfg(k)), "C4")
        for k in ("cv", kind)
    ]
    different = 0
    for seed in range(3):
        obs = [env.reset(seed=seed)[0].copy() for env in envs]
        for _ in range(30):
            different += (obs[0][PRED] != obs[1][PRED]).any()
            for o in obs:
                o[PRED] = 0.0
            np.testing.assert_array_equal(*obs)
            obs = [env.step([0.4, 0.1, 0.2])[0].copy() for env in envs]
    assert different > 30


def test_oracle_is_only_for_evaluation(tmp_path):
    cfg = dataclasses.replace(EnvCfg(), prediction=PredictionCfg("oracle"))
    with pytest.raises(ValueError):
        train("ppo", "omni", 0, 1024, tmp_path, "C0", cfg)


def test_run_remembers_its_predictor(weights_file, tmp_path):
    cfg = dataclasses.replace(EnvCfg(), prediction=PredictionCfg("nn"))
    train("ppo", "omni", 0, 256, tmp_path / "run", "C4", cfg, {"n_steps": 32, "batch_size": 64})
    names = [
        evaluate(tmp_path / "run", "C4", 1, prediction=p)[0]["prediction"]
        for p in ("trained", "cv", "oracle")
    ]
    assert names == ["nn", "cv", "oracle"]
    np.savez(weights_file, **make_weights(0.2, seed=1))
    with pytest.raises(ValueError):
        evaluate(tmp_path / "run", "C4", 1)
