import dataclasses

import gymnasium as gym
import numpy as np
import pytest

import go2_nav  # noqa: F401  registers the environment
from go2_nav import spaces
from go2_nav.config import EnvCfg, LidarCfg, RewardCfg, load_env_cfg
from go2_nav.curriculum import (
    GATES, HELDOUT_SUITES, STAGES, SUITES, CurriculumCallback, CurriculumManager,
)
from go2_nav.envs import Go2Nav2DEnv
from go2_nav.lidar import Lidar
from go2_nav.obstacles import KINDS, ObstacleField
from go2_nav.wrappers import (
    DEFAULT_ACTION_TABLE, DiffDriveWrapper, DiscreteActionWrapper, FrameStackWrapper,
)

NO_NOISE = LidarCfg(noise=False)


def make_field(rows, kind="static", speed=0.0, turn_rate=0.1, seed=0):
    """Build obstacles from rows of x, y, radius."""
    rows = np.array(rows, dtype=float).reshape(-1, 3)
    n = len(rows)
    return ObstacleField(
        rows[:, :2], rows[:, 2], [KINDS.index(kind)] * n, [speed] * n,
        np.linspace(-3.0, 3.0, n), [turn_rate] * n, 6.0, np.random.default_rng(seed),
    )


def rollout(env, actions, seed):
    obs, _ = env.reset(seed=seed)
    observations, rewards = [obs], []
    for action in actions:
        obs, reward, terminated, truncated, _ = env.step(action)
        observations.append(obs)
        rewards.append(reward)
        if terminated or truncated:
            obs, _ = env.reset()
            observations.append(obs)
    return np.array(observations), np.array(rewards)


# 1. Determinism
@pytest.mark.parametrize("suite", ["C4", "heldout_chaser"])
def test_same_seed_gives_same_episode(suite):
    actions = np.random.default_rng(1).uniform(-1, 1, (200, 3))
    first = rollout(Go2Nav2DEnv(stage=suite), actions, 7)
    second = rollout(Go2Nav2DEnv(stage=suite), actions, 7)
    other = rollout(Go2Nav2DEnv(stage=suite), actions, 8)
    np.testing.assert_array_equal(first[0], second[0])
    np.testing.assert_array_equal(first[1], second[1])
    assert not np.array_equal(first[0][0], other[0][0])


def test_cloned_obstacles_replay_the_future():
    env = Go2Nav2DEnv(stage="C4")
    env.reset(seed=3)
    copy = env.obstacles.clone()
    for field in (env.obstacles, copy):
        for _ in range(50):
            field.step(0.1, env.pos, np.zeros(2), 0.35)
    np.testing.assert_array_equal(env.obstacles.as_array(), copy.as_array())


# 2. Observation contract
@pytest.mark.parametrize("suite", list(SUITES))
def test_observation_contract(suite):
    env = gym.make("Go2Nav2D-v0", stage=suite)
    env.action_space.seed(0)
    obs, _ = env.reset(seed=0)
    for _ in range(150):
        assert obs.shape == (153,) and obs.dtype == np.float32
        assert np.isfinite(obs).all() and env.observation_space.contains(obs)
        assert not obs[spaces.PRED].any()
        obs, _, terminated, truncated, _ = env.step(env.action_space.sample())
        if terminated or truncated:
            obs, _ = env.reset()


# 3. Step contract and termination precedence
def test_step_types_and_end_flags():
    env = Go2Nav2DEnv(EnvCfg(max_steps=60), stage="C4")
    env.action_space.seed(0)
    keys = {
        "success", "collision", "timeout", "clearance", "dist_goal", "cmd",
        "reward_terms", "robot_pose", "goal", "gt_obstacles",
    }
    for seed in range(15):
        env.reset(seed=seed)
        done = False
        while not done:
            obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
            assert isinstance(reward, float)
            assert type(terminated) is bool and type(truncated) is bool
            assert keys <= set(info)
            assert info["gt_obstacles"].shape[1] == 5
            assert terminated == (info["success"] or info["collision"])
            assert truncated == info["timeout"]
            assert info["success"] + info["collision"] + info["timeout"] <= 1
            done = terminated or truncated
            assert ("episode_metrics" in info) == done


def test_collision_beats_success_beats_timeout():
    env = Go2Nav2DEnv(EnvCfg(max_steps=1))
    env.reset(seed=0)
    env.set_state((0, 0), 0.0, (0.1, 0), make_field([[0.3, 0, 0.3]]))
    _, _, terminated, truncated, info = env.step(np.zeros(3))
    assert terminated and not truncated and info["collision"] and not info["success"]
    env.set_state((0, 0), 0.0, (0.1, 0), make_field([]))
    _, _, terminated, truncated, info = env.step(np.zeros(3))
    assert terminated and not truncated and info["success"] and not info["timeout"]
    env.set_state((0, 0), 0.0, (3, 0))
    _, _, terminated, truncated, info = env.step(np.zeros(3))
    assert truncated and not terminated and info["timeout"]


# 4. Limits
def test_huge_actions_respect_limits():
    env = Go2Nav2DEnv()
    limits = env.cfg.limits
    for sign in (1.0, -1.0):
        env.reset(seed=0)
        env.set_state((0, 0), 0.0, (5, 5))
        for _ in range(30):
            before = env.vel
            _, _, terminated, _, info = env.step(sign * np.full(3, 1e6))
            for v in (env.vel, info["cmd"]):
                assert (v >= np.array(limits.low) - 1e-9).all()
                assert (v <= np.array(limits.high) + 1e-9).all()
            assert (np.abs(env.vel - before) <= np.array(limits.acc) * 0.1 + 1e-9).all()
            if terminated:
                break


def test_zero_action_and_deadband_stand_still():
    env = Go2Nav2DEnv()
    env.reset(seed=0)
    start = env.pos.copy()
    for action in (np.zeros(3), np.full(3, 0.04)):
        env.step(action)
    np.testing.assert_array_equal(env.pos, start)
    with pytest.raises(ValueError):
        env.step(np.array([np.nan, 0, 0]))


# 5. LiDAR
def sectors(cfg, pos, yaw, rows):
    rows = np.array(rows, dtype=float).reshape(-1, 3)
    return Lidar(cfg, 6.0).scan(np.array(pos, dtype=float), yaw, rows[:, :2], rows[:, 2])


@pytest.mark.parametrize("yaw", [0.0, 0.7, np.pi / 2, -2.5])
def test_lidar_reads_obstacle_ahead(yaw):
    ahead = 2.0 * np.array([np.cos(yaw), np.sin(yaw)])
    scan = sectors(NO_NOISE, (0, 0), yaw, [[*ahead, 0.5]])
    assert scan[18] == pytest.approx(1.5 / 5, abs=0.002)
    assert scan[0] == 1.0


def test_lidar_reads_walls_sides_and_occlusion():
    scan = sectors(NO_NOISE, (4, 0), 0.0, [])
    assert scan[18] == pytest.approx(2.0 / 5, abs=0.002)
    assert scan[0] == 1.0
    assert sectors(NO_NOISE, (0, 4), 0.0, [])[27] == pytest.approx(2.0 / 5, abs=0.002)
    both = sectors(NO_NOISE, (0, 0), 0.0, [[2, 0, 0.5], [4, 0, 0.5]])
    assert both[18] == pytest.approx(1.5 / 5, abs=0.002)


def test_lidar_blind_wedge_delay_and_noise():
    behind = [[-2, 0, 0.5]]
    assert sectors(NO_NOISE, (0, 0), 0.0, behind)[0] < 0.35
    blind = dataclasses.replace(NO_NOISE, blind_deg=60.0)
    assert sectors(blind, (0, 0), 0.0, behind)[0] == 1.0

    lidar = Lidar(dataclasses.replace(NO_NOISE, delay=2), 6.0)
    empty = (np.zeros((0, 2)), np.zeros(0))
    scans = [lidar.scan(np.array([x, 0.0]), 0.0, *empty)[18] for x in (2.0, 3.0, 4.0, 4.5)]
    np.testing.assert_allclose(scans, [0.8, 0.8, 0.8, 0.6], atol=0.002)

    noisy = Lidar(LidarCfg(), 6.0)
    noisy.reset(np.random.default_rng(0))
    values = [noisy.scan(np.array([4.0, 0.0]), 0.0, *empty)[18] for _ in range(300)]
    assert 0.0 < np.std(values) < 0.02
    assert np.mean(values) == pytest.approx(0.4, abs=0.02)


# 6. Collision
def test_overlap_and_walls_collide():
    env = Go2Nav2DEnv()
    env.reset(seed=0)
    env.set_state((0, 0), 0.0, (5, 0), make_field([[0.5, 0, 0.3]]))
    _, _, terminated, _, info = env.step(np.zeros(3))
    assert terminated and info["collision"] and info["reward_terms"]["collision"] == -10.0
    env.set_state((5.7, 0), 0.0, (0, 0), make_field([]))
    assert env.step(np.zeros(3))[4]["collision"]


# 7. Spawn rules
@pytest.mark.parametrize("suite", ["C1", "C3", "C4", "heldout_chaser", "heldout_erratic"])
def test_spawn_rules(suite):
    env = Go2Nav2DEnv(stage=suite)
    stage, counts = SUITES[suite], set()
    for seed in range(150):
        env.reset(seed=seed)
        field, radius = env.obstacles, env.obstacles.radius
        counts.add(len(field))
        assert 4.0 <= np.linalg.norm(env.goal - env.pos) <= 9.0
        assert np.abs(env.pos).max() <= 5.0 and np.abs(env.goal).max() <= 5.2
        assert ((radius >= 0.2) & (radius <= 0.45)).all()
        assert (np.abs(field.pos).max(axis=1) + radius <= 6.0 + 1e-9).all()
        assert (np.linalg.norm(field.pos - env.pos, axis=1) - radius - 0.35 >= 1.5).all()
        assert (np.linalg.norm(field.pos - env.goal, axis=1) - radius - 0.4 >= 1.0).all()
        for i in range(len(field)):
            for j in range(i):
                gap = np.linalg.norm(field.pos[i] - field.pos[j]) - radius[i] - radius[j]
                assert gap >= 0.3
        assert {KINDS[k] for k in field.kind} <= set(stage.kinds)
    assert max(counts) == stage.n_obstacles[1]


# 8. Shaping
def test_shaping_telescopes():
    env = Go2Nav2DEnv(EnvCfg(max_steps=80))
    env.action_space.seed(2)
    env.reset(seed=2)
    gamma, k_phi = env.cfg.reward.gamma, env.cfg.reward.k_phi
    start, total, steps, done = -k_phi * env.dist, 0.0, 0, False
    while not done:
        _, _, terminated, truncated, info = env.step(env.action_space.sample())
        total += gamma**steps * info["reward_terms"]["shaping"]
        steps += 1
        done = terminated or truncated
    assert total == pytest.approx(gamma**steps * -k_phi * env.dist - start, abs=1e-9)


def test_zero_terminal_potential_only_changes_terminal_step():
    env = Go2Nav2DEnv(EnvCfg(reward=RewardCfg(zero_terminal_potential=True)))
    env.reset(seed=0)
    env.set_state((0, 0), 0.0, (3, 0), make_field([[0.5, 0, 0.3]]))
    assert env.step(np.zeros(3))[4]["reward_terms"]["shaping"] == pytest.approx(1.5)
    env.set_state((0, 0), 0.0, (3, 0), make_field([]))
    shaping = env.step(np.zeros(3))[4]["reward_terms"]["shaping"]
    assert shaping == pytest.approx(0.99 * -1.5 + 1.5)


# 9. Reward terms
def test_reward_terms():
    env = Go2Nav2DEnv(EnvCfg(max_steps=5))
    env.reset(seed=0)
    env.set_state((0, 0), 0.0, (4, 0), make_field([]))
    action = np.array([0.5, 0.0, 0.0])
    for step in range(5):
        _, reward, _, truncated, info = env.step(action)
        terms = info["reward_terms"]
        assert reward == pytest.approx(sum(terms.values()))
        assert terms["goal"] == 0.0 and terms["collision"] == 0.0
        assert terms["smoothness"] == pytest.approx(-0.025 if step == 0 else 0.0)
        assert terms["timeout"] == (-2.0 if step == 4 else 0.0)
        assert truncated == (step == 4)
        assert terms["clearance"] == 0.0
    env.set_state((0, 0), 0.0, (0.2, 0))
    terms = env.step(np.zeros(3))[4]["reward_terms"]
    assert terms["goal"] == 10.0 and terms["timeout"] == 0.0
    env.set_state((0, 0), 0.0, (4, 0), make_field([[0.9, 0, 0.3]]))
    assert env.step(np.zeros(3))[4]["reward_terms"]["clearance"] == pytest.approx(-0.25)


# 10. Wrappers
def test_discrete_wrapper():
    env = DiscreteActionWrapper(Go2Nav2DEnv())
    assert env.action_space.n == 5
    for i, row in enumerate(DEFAULT_ACTION_TABLE):
        env.reset(seed=0)
        env.step(i)
        np.testing.assert_allclose(env.unwrapped.prev_action, row, atol=1e-6)
        np.testing.assert_allclose(env.unwrapped.cmd, [0.5, 0.0, row[2]], atol=1e-6)


def test_diff_drive_wrapper():
    env = DiffDriveWrapper(Go2Nav2DEnv())
    assert env.action_space.shape == (2,)
    for a0 in np.linspace(-1.5, 1.5, 31):
        env.reset(seed=0)
        env.step(np.array([a0, -0.5]))
        vx, vy, wz = env.unwrapped.cmd
        expected = (np.clip(a0, -1, 1) + 1) / 2
        assert vy == 0.0 and wz == pytest.approx(-0.5)
        assert vx == pytest.approx(expected if expected >= 0.3 else 0.0, abs=1e-6)


def test_frame_stack_keeps_recent_observations_in_order():
    plain, stacked = Go2Nav2DEnv(stage="C3"), FrameStackWrapper(Go2Nav2DEnv(stage="C3"), 3)
    first, _ = plain.reset(seed=4)
    obs, _ = stacked.reset(seed=4)
    np.testing.assert_array_equal(obs, np.tile(first, 3))
    history = [first] * 3
    for action in np.random.default_rng(0).uniform(-1, 1, (5, 3)):
        history.append(plain.step(action)[0])
        obs = stacked.step(action)[0]
        np.testing.assert_array_equal(obs, np.concatenate(history[-3:]))
        assert stacked.observation_space.contains(obs)
    np.testing.assert_array_equal(stacked.reset(seed=4)[0], np.tile(first, 3))


# 11. Curriculum
def test_curriculum_is_monotone_and_heldout_is_unseen():
    for a, b in zip(STAGES, STAGES[1:]):
        assert a.n_obstacles[0] <= b.n_obstacles[0] and a.n_obstacles[1] <= b.n_obstacles[1]
        assert a.speed[1] <= b.speed[1]
    for stage in STAGES:
        assert "chaser" not in stage.kinds
        assert stage.turn_rate[1] <= 0.3
    assert "chaser" in HELDOUT_SUITES["heldout_chaser"].kinds
    assert HELDOUT_SUITES["heldout_erratic"].turn_rate == (0.4, 0.6)


def test_promotion_rules():
    manager = CurriculumManager()
    for _ in range(100):
        manager.record("C0", True, False)
    assert not manager.advance(99_999)
    assert manager.advance(1) and manager.stage.name == "C1"
    for _ in range(100):
        manager.record("C0", True, False)
        manager.record("C1", False, True)
    assert not manager.advance(GATES[1].max_steps - 1)
    assert manager.advance(1) and manager.stage.name == "C2"
    manager.index = len(STAGES) - 1
    assert not manager.advance(10**9)


def test_replay_mixes_in_earlier_stages():
    env = Go2Nav2DEnv()
    env.set_stage(STAGES[2], STAGES[:2], 0.2)
    env.reset(seed=0)
    names = []
    for _ in range(1000):
        names.append(env.reset()[1]["stage"])
    assert set(names) == {"C0", "C1", "C2"}
    assert 0.15 < 1.0 - names.count("C2") / len(names) < 0.25


def test_callback_promotes_during_training():
    from stable_baselines3 import PPO
    from stable_baselines3.common.env_util import make_vec_env

    from go2_nav.curriculum import Gate

    gates = (Gate(0, 64), Gate(0, 64), Gate())
    callback = CurriculumCallback(CurriculumManager(STAGES[:3], gates))
    vec = make_vec_env(Go2Nav2DEnv, n_envs=2, seed=0)
    PPO("MlpPolicy", vec, n_steps=64, batch_size=32, n_epochs=1, device="cpu").learn(
        256, callback=callback
    )
    assert callback.manager.stage.name == "C2"
    assert all(stage.name == "C2" for stage in vec.get_attr("_stage"))


# Obstacle behaviours
@pytest.mark.parametrize("kind", KINDS)
def test_obstacles_stay_inside_and_within_speed(kind):
    rng = np.random.default_rng(0)
    rows = np.column_stack([rng.uniform(-5, 5, (8, 2)), np.full(8, 0.3)])
    field = make_field(rows, kind, speed=1.2, turn_rate=0.3)
    start, moved = field.pos.copy(), 0.0
    for _ in range(300):
        before = field.pos
        field.step(0.1, np.zeros(2), np.zeros(2), 0.35)
        moved += np.linalg.norm(field.pos - before, axis=1).min()
        assert np.isfinite(field.as_array()).all()
        assert (np.abs(field.pos) <= 5.7 + 1e-9).all()
        assert (np.linalg.norm(field.vel, axis=1) <= 1.2 + 1e-9).all()
    if kind == "static":
        np.testing.assert_array_equal(field.pos, start)
    else:
        assert moved > 1.0


def test_random_turn_rate_and_angles():
    field = make_field(np.tile([0.0, 0.0, 0.3], (400, 1)), "random_turn", 0.0, turn_rate=0.5)
    turns = []
    for _ in range(100):
        before = field.heading.copy()
        field.step(0.1, np.array([5.0, 5.0]), np.zeros(2), 0.35)
        change = field.heading - before
        turns.extend(np.abs(change[change != 0]))
    turns = np.array(turns)
    assert (turns >= np.pi / 2 - 1e-9).all() and (turns <= np.pi + 1e-9).all()
    assert len(turns) / (400 * 100 * 0.1) == pytest.approx(0.5, abs=0.06)


def test_chaser_closes_in_with_limited_turn_rate():
    field = make_field([[-4, 0, 0.3]], "chaser", speed=1.0)
    robot = np.array([3.0, 0.0])
    for _ in range(60):
        before = field.heading.copy()
        field.step(0.1, robot, np.zeros(2), 0.35)
        assert abs(field.heading - before)[0] <= 0.15 + 1e-9
    assert np.linalg.norm(field.pos[0] - robot) < 3.0


def test_orca_avoids_standing_robot():
    field = make_field([[-3, 0, 0.3]], "orca", speed=1.0)
    field.waypoint = np.array([[3.0, 0.1]])
    closest = np.inf
    for _ in range(80):
        field.step(0.1, np.zeros(2), np.zeros(2), 0.35)
        closest = min(closest, np.linalg.norm(field.pos[0]) - 0.65)
    assert closest > 0.0


def test_yaml_overrides(tmp_path):
    assert load_env_cfg("configs/env_default.yaml") == EnvCfg()
    path = tmp_path / "cfg.yaml"
    path.write_text("lidar:\n  delay: 3\ngoal_dist: [4.0, 5.0]\n", encoding="utf-8")
    cfg = load_env_cfg(path)
    assert cfg.lidar.delay == 3 and cfg.goal_dist == (4.0, 5.0)
    path.write_text("typo: 1\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_env_cfg(path)
