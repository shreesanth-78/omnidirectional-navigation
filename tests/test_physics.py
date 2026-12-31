"""Tests of the walking robot. They are skipped until scripts/fetch_go2.py was run."""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from go2_nav.config import SHIELD_OVERRIDES, EnvCfg, apply_overrides  # noqa: E402
from go2_nav.envs import Go2Nav2DEnv  # noqa: E402
from go2_nav.physics import ASSETS, WalkingGo2, forward  # noqa: E402
from go2_nav.wrappers import make_env  # noqa: E402

pytestmark = pytest.mark.skipif(not (ASSETS / "go2.xml").exists(), reason="Go2 files not downloaded")


@pytest.fixture(scope="module")
def robot():
    return WalkingGo2()


def test_reset_places_the_robot(robot):
    robot.reset([1.5, -2.0], 2.0)
    np.testing.assert_allclose(robot.pos, [1.5, -2.0], atol=1e-9)
    assert robot.yaw == pytest.approx(2.0, abs=1e-6)
    assert not robot.fallen


@pytest.mark.parametrize(
    "command", [(0.8, 0, 0), (-0.5, 0, 0), (0, 0.5, 0), (0, -0.5, 0), (0, 0, 0.8), (0, 0, -0.8)]
)
def test_walks_in_the_commanded_direction(robot, command):
    robot.reset([0.0, 0.0], 0.7)
    robot.walk(command, 1.0)
    velocity = robot.walk(command, 2.0)
    axis = int(np.argmax(np.abs(command)))
    assert not robot.fallen
    assert 0.5 < velocity[axis] / command[axis] < 1.3


def test_velocity_is_in_the_heading_frame(robot):
    robot.reset([0.0, 0.0], np.pi / 2)
    start = robot.pos
    velocity = robot.walk([0.8, 0.0, 0.0], 2.0)
    moved = robot.pos - start
    assert moved[1] > 0.8 and abs(moved[0]) < 0.4
    assert velocity[0] == pytest.approx(moved[1] / 2.0, abs=0.15)


def test_fall_is_detected(robot):
    robot.reset([0.0, 0.0], 0.0)
    robot.data.qpos[3:7] = [0.0, 1.0, 0.0, 0.0]
    robot.mj.mj_forward(robot.model, robot.data)
    assert robot.fallen


def test_network_matches_a_direct_calculation():
    layers = [(np.array([[1.0], [-1.0]]), np.zeros(2)), (np.array([[1.0, 1.0]]), np.array([0.5]))]
    assert forward(layers, np.array([2.0]))[0] == pytest.approx(2.0 + np.expm1(-2.0) + 0.5)


def test_same_scene_in_both_simulators():
    from go2_nav.envs.go2_nav_walking import Go2NavWalkingEnv

    cfg = apply_overrides(EnvCfg(), SHIELD_OVERRIDES)
    flat, walking = Go2Nav2DEnv(cfg, "C4"), Go2NavWalkingEnv(cfg, "C4")
    first, info = flat.reset(seed=3)
    second, other = walking.reset(seed=3)
    np.testing.assert_allclose(first, second, atol=1e-6)
    np.testing.assert_array_equal(info["gt_obstacles"], other["gt_obstacles"])


def test_episode_is_repeatable_and_a_fall_ends_it():
    from go2_nav.envs.go2_nav_walking import Go2NavWalkingEnv

    env = make_env("omni", EnvCfg(), "C0", base=Go2NavWalkingEnv)
    ends = []
    for _ in range(2):
        env.reset(seed=1)
        for _ in range(8):
            obs, _, terminated, _, info = env.step([0.8, 0.0, 0.1])
        ends.append(info["robot_pose"])
        assert env.observation_space.contains(obs) and not terminated
    np.testing.assert_array_equal(*ends)
    env.unwrapped.robot.data.qpos[2] = 0.05
    env.unwrapped.robot.data.qpos[3:7] = [0.0, 1.0, 0.0, 0.0]
    _, _, terminated, _, info = env.step([0.0, 0.0, 0.0])
    assert terminated and not info["success"]


@needs_assets
def test_simulate_command_writes_a_gif(tmp_path, capsys):
    import sys

    from PIL import Image

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import simulate

    simulate.main(["--command", "0.5", "0", "0", "--save", str(tmp_path / "walk.gif")])
    speed = float(capsys.readouterr().out.split("vx ")[1].split()[0])
    assert 0.3 < speed < 0.6
    assert Image.open(tmp_path / "walk.gif").n_frames == 100


def test_simulate_explains_a_missing_model(tmp_path, capsys):
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import simulate

    with pytest.raises(SystemExit):
        simulate.main(["--simulator", "2d", "--run", str(tmp_path)])
    assert "release" in capsys.readouterr().err
