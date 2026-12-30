"""Action wrappers for the two baselines and an observation history wrapper."""

from collections import deque

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .lidar import cast_rays
from .predictor import deviations
from .spaces import HORIZONS, N_SECTORS, PRED
from .tracking import PREDICTORS, Detector, Tracker

# Normalised (vx, vy, wz) actions adapted from the DDRL baseline in Zhu and
# Hayashibe (2023): constant forward speed and five turn rates. Their code uses
# 0.1 m/s, half of the robot's maximum, and 0, 45 and 90 deg/s to each side. Both
# are scaled here to the limits of this robot.
DEFAULT_ACTION_TABLE = (
    (0.5, 0.0, 1.0),
    (0.5, 0.0, 0.5),
    (0.5, 0.0, 0.0),
    (0.5, 0.0, -0.5),
    (0.5, 0.0, -1.0),
)


class DiscreteActionWrapper(gym.ActionWrapper):
    """Choose one of a fixed table of normalised actions (DQN baseline)."""

    def __init__(self, env, table=DEFAULT_ACTION_TABLE):
        super().__init__(env)
        self.table = np.array(table, dtype=np.float32)
        if self.table.ndim != 2 or self.table.shape[1] != 3:
            raise ValueError("The action table needs three columns")
        self.action_space = spaces.Discrete(len(self.table))

    def action(self, action):
        return self.table[int(action)].copy()


class DiffDriveWrapper(gym.ActionWrapper):
    """Forward speed and turn rate only, without sideways or reverse motion."""

    def __init__(self, env, min_forward=0.3):
        super().__init__(env)
        self.action_space = spaces.Box(-1.0, 1.0, (2,), np.float32)
        self.vx_max = env.unwrapped.cfg.limits.high[0]
        self.min_forward = min_forward

    def action(self, action):
        a = np.clip(action, -1.0, 1.0)
        forward = 0.5 * (a[0] + 1.0)
        if forward * self.vx_max < self.min_forward:
            forward = 0.0
        return np.array([forward, 0.0, a[1]], dtype=np.float32)


class PredictionWrapper(gym.ObservationWrapper):
    """Track the obstacles and fill the prediction slots of the observation.

    Predicted circles are drawn into the sectors of the current body frame, one set of
    36 sectors per horizon, encoded like the LiDAR. Walls are left out.
    """

    def __init__(self, env):
        super().__init__(env)
        base = env.unwrapped
        self.cfg = base.cfg.prediction
        self.predict = PREDICTORS[self.cfg.kind]
        self.detector = Detector(self.cfg, base.cfg.lidar)
        self.tracker = Tracker(self.cfg, base.cfg.dt)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.detector.reset(self.env.unwrapped.detection_rng)
        self.tracker.reset()
        return self.observation(obs), info

    def observation(self, observation):
        base = self.env.unwrapped
        pose = np.array([*base.pos, base.yaw])
        self.tracker.update(self.detector.detect(pose, base.obstacles.as_array()))
        r_max = base.cfg.lidar.r_max
        self.predicted = self.predict(self.tracker, HORIZONS, base)
        radius = np.maximum(self.tracker.radius, 0.05)
        sectors = [
            cast_rays(base.pos, base.yaw + base.lidar.ray_angles, centres, radius, np.inf)
            .reshape(N_SECTORS, -1).min(axis=1)
            for centres in self.predicted
        ]
        observation[PRED] = np.minimum(np.concatenate(sectors) / r_max, 1.0)
        if base.cfg.shield.enabled and base.cfg.shield.predictive:
            base.predicted_limits = self._shield_limits(base, radius)
        return observation

    def _shield_limits(self, base, radius):
        """Speed limits toward the predicted obstacles in the body frame."""
        cos, sin = np.cos(base.yaw), np.sin(base.yaw)
        centres = (self.predicted - base.pos) @ np.array([[cos, -sin], [sin, cos]])
        std = deviations(self.tracker, self.cfg.kind)
        return base.shield.track_limits(centres, radius, std, HORIZONS)


class FrameStackWrapper(gym.ObservationWrapper):
    """Join the last observations, oldest first, as an alternative to memory."""

    def __init__(self, env, frames):
        super().__init__(env)
        space = env.observation_space
        self.frames = deque(maxlen=frames)
        self.observation_space = spaces.Box(
            np.tile(space.low, frames), np.tile(space.high, frames), dtype=space.dtype
        )

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.frames.extend([obs] * self.frames.maxlen)
        return np.concatenate(self.frames), info

    def observation(self, observation):
        self.frames.append(observation)
        return np.concatenate(self.frames)


ACTION_MODES = {
    "omni": lambda env: env,
    "diff": DiffDriveWrapper,
    "discrete": DiscreteActionWrapper,
}


def make_env(mode, cfg=None, stage=None, frames=1, base=None):
    """Create the environment with the action interface of a results row.

    base is another class of base environment, such as the walking robot.
    """
    from .envs import Go2Nav2DEnv

    env = (base or Go2Nav2DEnv)(cfg, stage)
    if env.cfg.prediction.kind != "none":
        env = PredictionWrapper(env)
    elif env.cfg.shield.enabled and env.cfg.shield.predictive:
        raise ValueError("The predictive shield needs a predictor")
    env = ACTION_MODES[mode](env)
    return FrameStackWrapper(env, frames) if frames > 1 else env
