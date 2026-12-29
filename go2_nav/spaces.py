"""Observation layout, observation and action spaces, action scaling."""

import numpy as np
from gymnasium import spaces

N_SECTORS = 36
HORIZONS = (0.25, 0.5, 1.0)

LIDAR = slice(0, 36)
PRED = slice(36, 144)
GOAL = slice(144, 147)
VEL = slice(147, 150)
PREV = slice(150, 153)
OBS_DIM = 153

GOAL_DIST_SCALE = 12.0

# Sector 0 points backwards and sector 18 points straight ahead.
SECTOR_ANGLES = -np.pi + np.arange(N_SECTORS) * np.deg2rad(10.0)


def observation_space():
    low = np.full(OBS_DIM, -1.0, dtype=np.float32)
    low[LIDAR] = 0.0
    low[PRED] = 0.0
    low[GOAL.start] = 0.0
    return spaces.Box(low, np.ones(OBS_DIM, dtype=np.float32), dtype=np.float32)


def action_space():
    return spaces.Box(-1.0, 1.0, (3,), np.float32)


def scale_action(action, limits):
    """Map a normalised action to a velocity command, with 0 as standstill."""
    a = np.clip(action, -1.0, 1.0)
    return np.where(a >= 0.0, a * np.asarray(limits.high), -a * np.asarray(limits.low))


def unscale_command(cmd, limits):
    """Inverse of scale_action for commands within the limits."""
    return np.where(cmd >= 0.0, cmd / np.asarray(limits.high), -cmd / np.asarray(limits.low))


def apply_deadband(cmd, deadband):
    return np.where(np.abs(cmd) < deadband, 0.0, cmd)


def wrap_angle(angle):
    return (angle + np.pi) % (2.0 * np.pi) - np.pi
