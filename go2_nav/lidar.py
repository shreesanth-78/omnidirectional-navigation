"""Analytic 2D LiDAR against circular obstacles and the arena walls."""

from collections import deque

import numpy as np

from .spaces import N_SECTORS, SECTOR_ANGLES


def cast_rays(origin, angles, centres, radii, half_size):
    """Return the true distance to the nearest surface along each ray."""
    dx, dy = np.cos(angles), np.sin(angles)
    with np.errstate(divide="ignore", invalid="ignore"):
        tx = np.where(dx != 0.0, (np.copysign(half_size, dx) - origin[0]) / dx, np.inf)
        ty = np.where(dy != 0.0, (np.copysign(half_size, dy) - origin[1]) / dy, np.inf)
    ranges = np.maximum(np.minimum(tx, ty), 0.0)
    if len(radii):
        rel = centres - origin
        along = np.outer(dx, rel[:, 0]) + np.outer(dy, rel[:, 1])
        outside = (rel**2).sum(axis=1) - radii**2
        disc = along**2 - outside
        hit = (disc >= 0.0) & (along > 0.0)
        dist = np.where(hit, along - np.sqrt(np.maximum(disc, 0.0)), np.inf)
        dist = np.where(outside <= 0.0, 0.0, dist)
        ranges = np.minimum(ranges, dist.min(axis=1))
    return ranges


class Lidar:
    """Sector LiDAR with range noise, dropout, a rear blind wedge and delay."""

    def __init__(self, cfg, half_size):
        self.cfg = cfg
        self.half_size = half_size
        offsets = np.deg2rad(np.asarray(cfg.ray_offsets_deg))
        self.ray_angles = (SECTOR_ANGLES[:, None] + offsets[None, :]).ravel()
        behind = np.abs((self.ray_angles % (2.0 * np.pi)) - np.pi)
        self.blind = behind < np.deg2rad(cfg.blind_deg) / 2.0
        self.reset(np.random.default_rng(0))

    def reset(self, rng):
        self.rng = rng
        self.history = deque(maxlen=self.cfg.delay + 1)

    def scan(self, position, yaw, centres, radii):
        """Return the sector values in [0, 1], where 1 means clear."""
        cfg = self.cfg
        ranges = cast_rays(position, yaw + self.ray_angles, centres, radii, self.half_size)
        missed = ranges >= cfg.r_max
        if cfg.noise:
            noise = self.rng.standard_normal(ranges.shape)
            missed |= self.rng.random(ranges.shape) < cfg.dropout
            ranges = ranges + noise * (cfg.sigma_abs + cfg.sigma_rel * ranges)
        ranges = np.where(missed | self.blind, cfg.r_max, np.clip(ranges, 0.0, cfg.r_max))
        sectors = ranges.reshape(N_SECTORS, -1).min(axis=1) / cfg.r_max
        self.history.append(sectors)
        return self.history[0]
