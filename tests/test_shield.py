"""Tests of the safety filter and of its use inside the environment."""

import dataclasses
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from evaluate import hidden_collision  # noqa: E402
from go2_nav import spaces  # noqa: E402
from go2_nav.config import EnvCfg, Limits, PredictionCfg, ShieldCfg  # noqa: E402
from go2_nav.envs import Go2Nav2DEnv  # noqa: E402
from go2_nav.obstacles import RANDOM_TURN, ObstacleField  # noqa: E402
from go2_nav.shield import NORMALS, Shield  # noqa: E402
from go2_nav.wrappers import make_env  # noqa: E402

LIMITS = Limits()
CFG = ShieldCfg(enabled=True)
CLEAR = np.full(spaces.N_SECTORS, 5.0)
AHEAD = 18


def shielded_env(stage="C4", **changes):
    cfg = dataclasses.replace(EnvCfg(), shield=CFG, observe_executed=True, **changes)
    return Go2Nav2DEnv(cfg, stage)


def random_cases(n, seed=0):
    rng = np.random.default_rng(seed)
    for _ in range(n):
        ranges = np.where(rng.random(36) < 0.5, 5.0, rng.uniform(0.35, 2.0, 36))
        yield rng.uniform(LIMITS.low, LIMITS.high), ranges


def test_safe_commands_are_unchanged():
    shield = Shield(CFG, LIMITS)
    for cmd, _ in random_cases(200):
        np.testing.assert_array_equal(shield.filter(cmd, CLEAR), cmd)


def test_approach_speed_is_limited_by_the_range():
    ranges = CLEAR.copy()
    ranges[AHEAD] = 0.8
    safe = Shield(CFG, LIMITS).filter([1.0, 0.0, 0.5], ranges)
    assert safe[0] == pytest.approx(CFG.alpha * (0.8 - CFG.r_safe), abs=0.01)
    assert safe[2] == 0.5


def test_retreats_inside_the_safety_distance():
    ranges = CLEAR.copy()
    ranges[AHEAD] = 0.5
    assert Shield(CFG, LIMITS).filter([1.0, 0.0, 0.0], ranges)[0] < -0.1


def test_never_moves_faster_toward_a_close_obstacle():
    shield = Shield(CFG, LIMITS)
    for cmd, ranges in random_cases(3000):
        safe = shield.filter(cmd, ranges)
        limit = np.maximum(CFG.alpha * (ranges - CFG.r_safe), 0.0)
        assert (NORMALS @ safe[:2] <= limit + 2e-3).all()


def test_result_stays_inside_the_velocity_limits():
    shield = Shield(CFG, LIMITS)
    for cmd, ranges in random_cases(3000, seed=1):
        safe = shield.filter(cmd, ranges)
        assert (safe >= LIMITS.low).all()
        assert (safe <= LIMITS.high).all()
        assert safe[2] == cmd[2]


def test_stands_still_when_surrounded():
    safe = Shield(CFG, LIMITS).filter([1.0, 0.3, 0.0], np.full(36, 0.5))
    assert np.hypot(*safe[:2]) < 0.01


def test_scaling_round_trip():
    for action in np.random.default_rng(0).uniform(-1, 1, (100, 3)):
        cmd = spaces.scale_action(action, LIMITS)
        np.testing.assert_allclose(spaces.unscale_command(cmd, LIMITS), action, atol=1e-12)


def test_observation_contains_the_executed_command():
    env = shielded_env()
    trimmed = 0
    for seed in range(4):
        obs, _ = env.reset(seed=seed)
        assert (obs[spaces.PREV] == 0.0).all()
        done = False
        while not done:
            obs, _, terminated, truncated, info = env.step([1.0, 0.2, 0.0])
            done = terminated or truncated
            executed = spaces.scale_action(obs[spaces.PREV], LIMITS)
            np.testing.assert_allclose(executed, info["cmd"], atol=1e-6)
            assert env.observation_space.contains(obs)
            trimmed += not np.allclose(info["cmd"], info["cmd_raw"], atol=0.05)
    assert trimmed > 0


def test_shield_off_keeps_the_raw_action_in_the_observation():
    env = Go2Nav2DEnv(EnvCfg(), "C1")
    env.reset(seed=0)
    obs, *_, info = env.step([0.01, 0.5, 0.0])
    np.testing.assert_allclose(obs[spaces.PREV], [0.01, 0.5, 0.0], atol=1e-6)
    np.testing.assert_array_equal(info["cmd"], info["cmd_raw"])


def test_intervention_penalty_and_metrics():
    reward = dataclasses.replace(EnvCfg().reward, lam_shield=0.1)
    env = shielded_env("C0", reward=reward)
    env.reset(seed=0)
    env.set_state([5.2, 0.0], 0.0, [0.0, 0.0])
    *_, info = env.step([1.0, 0.0, 0.0])
    trim = np.linalg.norm(info["cmd_raw"] - info["cmd"])
    assert trim > 0.5
    assert info["reward_terms"]["shield"] == pytest.approx(-0.1 * trim, abs=0.006)


def test_no_wall_collision_with_the_shield():
    env = shielded_env("C0")
    env.reset(seed=0)
    env.set_state([0.0, 0.0], 0.0, [-5.0, -5.0])
    for _ in range(100):
        *_, info = env.step([1.0, 0.0, 0.0])
        assert not info["collision"]


def test_hidden_collision_needs_an_obstacle_that_was_seen_and_then_lost():
    pose = np.zeros(3)
    near, far = [1.0, 0.0, 0.0, 0.0, 0.3], [2.0, 0.0, 0.0, 0.0, 0.3]
    beside = [1.0, 2.0, 0.0, 0.0, 0.3]
    hit = np.array([beside, [0.6, 0.0, 0.0, 0.0, 0.3]])
    seen, lost = (pose, np.array([beside, far])), (pose, np.array([near, far]))
    assert not hidden_collision([seen] * 10 + [(pose, hit)], 0.0, 6.0)
    assert hidden_collision([seen] * 10 + [lost] * 3 + [(pose, hit)], 0.0, 6.0)
    assert not hidden_collision([lost] * 10 + [(pose, hit)], 0.0, 6.0)


HORIZON = np.array([0.5])


def toward(x, y, radius=0.3, std=0.0, horizon=HORIZON, **changes):
    """Limits from one obstacle predicted at (x, y) in the body frame."""
    shield = Shield(dataclasses.replace(CFG, **changes), LIMITS)
    centres = np.tile([[[float(x), float(y)]]], (len(horizon), 1, 1))
    return shield.track_limits(centres, np.array([radius]), np.full((len(horizon), 1), std), horizon)


def test_predicted_obstacle_limits_the_approach_before_it_is_measured():
    safe = Shield(CFG, LIMITS).filter([1.0, 0.0, 0.3], CLEAR, toward(1.2, 0.0))
    assert safe[0] == pytest.approx((1.2 - 0.3 - CFG.r_safe) / 0.5, abs=0.01)
    assert safe[2] == 0.3
    far = Shield(CFG, LIMITS).filter([1.0, 0.0, 0.3], CLEAR, toward(4.0, 0.0))
    np.testing.assert_array_equal(far, [1.0, 0.0, 0.3])


def test_uncertain_predictions_get_a_larger_margin():
    shield = Shield(CFG, LIMITS)
    speeds = [
        shield.filter([1.0, 0.0, 0.0], CLEAR, toward(1.3, 0.0, std=std, k_sigma=1.0))[0]
        for std in (0.0, 0.1, 0.2)
    ]
    np.testing.assert_allclose(np.diff(speeds), -0.1 / 0.5, atol=0.01)


def test_robot_leaves_the_predicted_place_of_an_obstacle():
    safe = Shield(CFG, LIMITS).filter([0.0, 0.0, 0.0], CLEAR, toward(0.2, 0.0))
    assert safe[0] < -0.3 and abs(safe[1]) < 1e-3


def test_measured_limits_come_before_predicted_ones():
    shield = Shield(CFG, LIMITS)
    rng = np.random.default_rng(2)
    for cmd, ranges in random_cases(2000, seed=2):
        centres = rng.uniform(-1.5, 1.5, (3, 4, 2))
        limits = shield.track_limits(
            centres, rng.uniform(0.2, 0.45, 4), rng.uniform(0, 0.4, (3, 4)), np.array([0.25, 0.5, 1.0])
        )
        safe = shield.filter(cmd, ranges, limits)
        measured = np.maximum(CFG.alpha * (ranges - CFG.r_safe), 0.0)
        assert (NORMALS @ safe[:2] <= measured + 2e-3).all()
        assert (safe >= LIMITS.low).all() and (safe <= LIMITS.high).all()


def test_no_predicted_obstacle_changes_nothing():
    shield = Shield(CFG, LIMITS)
    empty = shield.track_limits(np.zeros((3, 0, 2)), np.zeros(0), np.zeros((3, 0)), np.array([0.25, 0.5, 1.0]))
    for cmd, ranges in random_cases(200, seed=3):
        np.testing.assert_array_equal(shield.filter(cmd, ranges, empty), shield.filter(cmd, ranges))


def predictive_cfg(kind):
    shield = dataclasses.replace(CFG, predictive=True)
    return dataclasses.replace(EnvCfg(), shield=shield, prediction=PredictionCfg(kind))


def test_predictive_shield_reacts_earlier_in_the_environment():
    """Drive at an obstacle that comes closer and compare the speed of both shields."""
    speeds = {}
    for predictive in (False, True):
        cfg = predictive_cfg("oracle")
        cfg = dataclasses.replace(cfg, shield=dataclasses.replace(cfg.shield, predictive=predictive))
        env = make_env("omni", cfg, "C0")
        env.reset(seed=0)
        field = ObstacleField(
            [[2.5, 0.0]], [0.3], [RANDOM_TURN], [1.0], [np.pi], [0.0], 6.0, np.random.default_rng(0)
        )
        env.unwrapped.set_state([0.0, 0.0], 0.0, [5.0, 0.0], field)
        env.tracker.reset()
        speeds[predictive] = [env.step([1.0, 0.0, 0.0])[4]["cmd"][0] for _ in range(9)]
    assert speeds[False][5] == 1.0
    assert speeds[True][5] < 0.1
    assert speeds[True][0] == 1.0


@pytest.mark.parametrize("kind", ["none", "cv"])
def test_predictive_shield_needs_an_uncertainty(kind):
    with pytest.raises(ValueError):
        env = make_env("omni", predictive_cfg(kind), "C4")
        env.reset(seed=0)
