"""Action wrappers for the two baselines."""

import gymnasium as gym
import numpy as np
from gymnasium import spaces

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


ACTION_MODES = {
    "omni": lambda env: env,
    "diff": DiffDriveWrapper,
    "discrete": DiscreteActionWrapper,
}


def make_env(mode, cfg=None, stage=None):
    """Create the environment with the action interface of a results row."""
    from .envs import Go2Nav2DEnv

    return ACTION_MODES[mode](Go2Nav2DEnv(cfg, stage))
