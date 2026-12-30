"""Planar navigation environment for a velocity-controlled Go2."""

import dataclasses
import math

import gymnasium as gym
import numpy as np

from .. import obstacles, spaces
from ..config import EnvCfg, StageCfg
from ..lidar import Lidar
from ..rewards import reward_terms
from ..shield import Shield


# Smallest change of the command in m/s that counts as an intervention.
TRIM_THRESHOLD = 0.01


class Go2Nav2DEnv(gym.Env):
    """Drive a circular robot to a goal among moving obstacles.

    The stage is a StageCfg or the name of a suite from the curriculum module.
    """

    metadata = {"render_modes": []}

    def __init__(self, cfg=None, stage=None):
        self.cfg = cfg or EnvCfg()
        if isinstance(stage, str):
            from ..curriculum import SUITES

            stage = SUITES[stage]
        self.set_stage(stage or self.cfg.stage)
        self.observation_space = spaces.observation_space()
        self.action_space = spaces.action_space()
        self.lidar = Lidar(self.cfg.lidar, self.cfg.half_size)
        limits = self.cfg.limits
        self.shield = Shield(self.cfg.shield, limits)
        # Filled by the prediction wrapper when the shield uses predictions.
        self.predicted_limits = None
        self._vel_scale = np.maximum(np.abs(limits.low), np.abs(limits.high))
        self._acc_step = np.asarray(limits.acc) * self.cfg.dt
        self._alpha = 1.0 - math.exp(-self.cfg.dt / limits.tau)

    def set_stage(self, stage, replay_stages=(), replay_prob=0.0):
        """Choose the stage for later episodes, with optional replay of others."""
        if not isinstance(stage, StageCfg):
            raise TypeError("stage must be a StageCfg")
        self._stage = stage
        self._replay_stages = tuple(replay_stages)
        self._replay_prob = replay_prob

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        streams = np.random.SeedSequence(int(self.np_random.integers(2**62))).spawn(4)
        layout, lidar_rng, motion, self.detection_rng = (np.random.default_rng(s) for s in streams)

        stage = self._stage
        if self._replay_stages and layout.random() < self._replay_prob:
            stage = self._replay_stages[layout.integers(len(self._replay_stages))]
        self.episode_stage = stage

        self.pos, self.goal = self._sample_start_and_goal(layout)
        self.yaw = float(layout.uniform(-np.pi, np.pi))
        self.obstacles = obstacles.spawn(
            dataclasses.replace(self.cfg, stage=stage), self.pos, self.goal, layout, motion
        )
        self.lidar.reset(lidar_rng)
        self._start_episode()
        return self._observe(), self._info()

    def _sample_start_and_goal(self, rng):
        cfg = self.cfg
        start_limit = cfg.half_size - cfg.start_wall_margin
        goal_limit = cfg.half_size - cfg.goal_wall_margin
        while True:
            start = rng.uniform(-start_limit, start_limit, 2)
            goal = rng.uniform(-goal_limit, goal_limit, 2)
            if cfg.goal_dist[0] <= np.hypot(*(goal - start)) <= cfg.goal_dist[1]:
                return start, goal

    def _start_episode(self):
        self.vel = np.zeros(3)
        self.cmd = np.zeros(3)
        self.prev_action = np.zeros(3)
        self._trims = 0
        self._trim_sum = 0.0
        self._cmd_jerk_sum = 0.0
        self.steps = 0
        self.dist = self._goal_distance()
        self.clearance = self._clearance()
        self._path_len = 0.0
        self._jerk_sum = 0.0
        self._return = 0.0
        self._min_clearance = self.clearance

    def set_state(self, pos, yaw, goal, field=None):
        """Place the robot, goal and optionally the obstacles, for tests."""
        self.pos = np.array(pos, dtype=float)
        self.yaw = float(yaw)
        self.goal = np.array(goal, dtype=float)
        if field is not None:
            self.obstacles = field
        self.lidar.history.clear()
        self._start_episode()
        return self._observe()

    def step(self, action):
        cfg = self.cfg
        action = np.asarray(action, dtype=float)
        if action.shape != (3,) or np.isnan(action).any():
            raise ValueError(f"Invalid action: {action}")
        action = np.clip(action, -1.0, 1.0)
        old_cmd = self.cmd
        raw_cmd = spaces.apply_deadband(
            spaces.scale_action(action, cfg.limits), cfg.limits.deadband
        )
        self.cmd, trimmed = raw_cmd, 0.0
        if cfg.shield.enabled:
            safe_cmd = self.shield.filter(
                raw_cmd, self.sectors * cfg.lidar.r_max, self.predicted_limits
            )
            trimmed = float(np.linalg.norm(safe_cmd - raw_cmd))
            self.cmd = spaces.apply_deadband(safe_cmd, cfg.limits.deadband)
        old_pos, old_vel_world = self.pos, self._world_velocity(self.yaw)

        self._move()
        self.obstacles.step(cfg.dt, old_pos, old_vel_world, cfg.robot_radius)

        self.steps += 1
        dist_prev, self.dist = self.dist, self._goal_distance()
        self.clearance = self._clearance()
        collision = self.clearance <= 0.0 or self._fallen()
        success = not collision and self.dist <= cfg.goal_radius
        terminated = collision or success
        timeout = not terminated and self.steps >= cfg.max_steps

        terms = reward_terms(
            cfg.reward, dist_prev, self.dist, self.clearance,
            action, self.prev_action, success, collision, timeout, trimmed,
        )
        reward = float(sum(terms.values()))

        if self.steps > 1:
            self._jerk_sum += float(np.linalg.norm(action - self.prev_action))
            self._cmd_jerk_sum += float(np.linalg.norm(
                spaces.unscale_command(self.cmd, cfg.limits)
                - spaces.unscale_command(old_cmd, cfg.limits)
            ))
        self._trims += trimmed > TRIM_THRESHOLD
        self._trim_sum += trimmed
        self._path_len += float(np.hypot(*(self.pos - old_pos)))
        self._min_clearance = min(self._min_clearance, self.clearance)
        self._return += reward
        self.prev_action = action

        info = self._info(success, collision, timeout, terms)
        info["cmd_raw"] = raw_cmd
        if terminated or timeout:
            info["episode_metrics"] = {
                "success": success,
                "collision": collision,
                "timeout": timeout,
                "steps": self.steps,
                "time": self.steps * cfg.dt,
                "path_len": self._path_len,
                "mean_jerk": self._jerk_sum / max(self.steps - 1, 1),
                "min_clearance": self._min_clearance,
                "return": self._return,
                "cmd_jerk": self._cmd_jerk_sum / max(self.steps - 1, 1),
                "shield_rate": self._trims / self.steps,
                "shield_trim": self._trim_sum / self.steps,
            }
        return self._observe(), reward, terminated, timeout, info

    def _move(self):
        """Follow the command for one step with a first-order lag and limited acceleration."""
        dt = self.cfg.dt
        self.vel = self.vel + np.clip(
            self._alpha * (self.cmd - self.vel), -self._acc_step, self._acc_step
        )
        self.pos = self.pos + self._world_velocity(self.yaw + 0.5 * self.vel[2] * dt) * dt
        self.yaw = spaces.wrap_angle(self.yaw + self.vel[2] * dt)

    def _fallen(self):
        """The robot of the 2D model cannot fall."""
        return False

    def _world_velocity(self, yaw):
        c, s = math.cos(yaw), math.sin(yaw)
        vx, vy = self.vel[0], self.vel[1]
        return np.array([c * vx - s * vy, s * vx + c * vy])

    def _goal_distance(self):
        return float(np.hypot(*(self.goal - self.pos)))

    def _clearance(self):
        """Smallest surface gap to any obstacle or wall, from true positions."""
        gap = self.cfg.half_size - np.abs(self.pos).max()
        if len(self.obstacles):
            rel = self.obstacles.pos - self.pos
            gap = min(gap, (np.hypot(rel[:, 0], rel[:, 1]) - self.obstacles.radius).min())
        return float(gap - self.cfg.robot_radius)

    def _observe(self):
        obs = np.zeros(spaces.OBS_DIM, dtype=np.float32)
        self.sectors = self.lidar.scan(
            self.pos, self.yaw, self.obstacles.pos, self.obstacles.radius
        )
        obs[spaces.LIDAR] = self.sectors
        to_goal = self.goal - self.pos
        error = math.atan2(to_goal[1], to_goal[0]) - self.yaw
        obs[spaces.GOAL] = (
            min(self.dist / spaces.GOAL_DIST_SCALE, 1.0), math.cos(error), math.sin(error)
        )
        obs[spaces.VEL] = np.clip(self.vel / self._vel_scale, -1.0, 1.0)
        if self.cfg.observe_executed:
            obs[spaces.PREV] = spaces.unscale_command(self.cmd, self.cfg.limits)
        else:
            obs[spaces.PREV] = self.prev_action
        return obs

    def _info(self, success=False, collision=False, timeout=False, terms=None):
        return {
            "success": success,
            "collision": collision,
            "timeout": timeout,
            "clearance": self.clearance,
            "dist_goal": self.dist,
            "cmd": self.cmd.copy(),
            "reward_terms": terms or {},
            "robot_pose": np.array([*self.pos, self.yaw]),
            "goal": self.goal.copy(),
            "gt_obstacles": self.obstacles.as_array(),
            "stage": self.episode_stage.name,
        }
