"""Noisy obstacle detections, a Kalman tracker and constant-velocity predictions."""

from collections import deque

import numpy as np

from .predictor import learned, oracle

MAX_SPEED = 1.5
# Steps of detections kept for every track, one second.
HISTORY = 10


def visible(pose, field, blind_deg=0.0):
    """Whether each obstacle centre can be seen from the robot pose (x, y, yaw).

    A centre is hidden behind another obstacle or inside the blind wedge at the back.
    """
    rel = field[:, :2] - pose[:2]
    dist = np.maximum(np.hypot(rel[:, 0], rel[:, 1]), 1e-9)
    unit = rel / dist[:, None]
    along = unit @ rel.T
    across = np.abs(np.outer(unit[:, 1], rel[:, 0]) - np.outer(unit[:, 0], rel[:, 1]))
    blocks = (along > 0.0) & (along < dist[:, None]) & (across < field[:, 4])
    np.fill_diagonal(blocks, False)
    bearing = np.arctan2(unit[:, 1], unit[:, 0]) - pose[2]
    from_back = np.pi - np.abs((bearing + np.pi) % (2.0 * np.pi) - np.pi)
    return ~blocks.any(axis=1) & (from_back >= np.deg2rad(blind_deg) / 2.0)


class Detector:
    """Noisy positions and radii of the obstacles that the robot can see.

    It stands in for a detector working on the scan. Rows are x, y, radius and the true
    index of the obstacle, which is used only to measure errors.
    """

    def __init__(self, cfg, lidar_cfg):
        self.cfg = cfg
        self.r_max = lidar_cfg.r_max
        self.blind_deg = lidar_cfg.blind_deg
        self.delay = lidar_cfg.delay

    def reset(self, rng):
        self.rng = rng
        self.history = deque(maxlen=self.delay + 1)

    def detect(self, pose, field):
        """Detections in the odometry frame, delayed like the LiDAR."""
        noise = self.rng.standard_normal((len(field), 3)) * self.cfg.pos_noise
        found = self.rng.random(len(field)) >= self.cfg.miss_prob
        if len(field):
            found &= np.hypot(*(field[:, :2] - pose[:2]).T) <= self.r_max
            found &= visible(pose, field, self.blind_deg)
        rows = np.column_stack([field[:, [0, 1, 4]] + noise, np.arange(len(field))])
        self.history.append(rows[found])
        return self.history[0]


class Tracker:
    """Constant-velocity Kalman filter for every obstacle.

    Detections are matched to the predicted tracks nearest first. Unmatched tracks coast
    for max_misses steps, so an obstacle that is hidden for a short time is kept.
    """

    def __init__(self, cfg, dt):
        self.cfg = cfg
        self.dt = dt
        q = cfg.accel_noise**2
        self.q_pp, self.q_pv, self.q_vv = q * dt**4 / 4.0, q * dt**3 / 2.0, q * dt**2
        self.reset()

    def reset(self):
        self.pos, self.vel = np.zeros((0, 2)), np.zeros((0, 2))
        self.radius = np.zeros(0)
        self.cov = np.zeros((0, 3))
        self.misses = np.zeros(0, dtype=int)
        self.hits = np.zeros(0, dtype=int)
        self.truth = np.zeros(0, dtype=int)
        self.history = np.zeros((0, HISTORY, 3))

    def __len__(self):
        return len(self.pos)

    def update(self, detections):
        """Advance all tracks by one step and correct them with the detections."""
        dt, r = self.dt, self.cfg.pos_noise**2 + 1e-6
        self.pos = self.pos + self.vel * dt
        pp, pv, vv = self.cov.T
        self.cov = np.column_stack(
            [pp + 2.0 * dt * pv + dt**2 * vv + self.q_pp, pv + dt * vv + self.q_pv, vv + self.q_vv]
        )
        tracks, found = self._match(detections)

        pp, pv, vv = self.cov[tracks].T
        gain_p, gain_v = pp / (pp + r), pv / (pp + r)
        error = detections[found, :2] - self.pos[tracks]
        self.pos[tracks] += gain_p[:, None] * error
        self.vel[tracks] += gain_v[:, None] * error
        self.cov[tracks] = np.column_stack([(1 - gain_p) * pp, (1 - gain_p) * pv, vv - gain_v * pv])
        self.hits[tracks] += 1
        self.radius[tracks] += (detections[found, 2] - self.radius[tracks]) / self.hits[tracks]
        self.truth[tracks] = detections[found, 3].astype(int)
        self.history = np.roll(self.history, -1, axis=1)
        self.history[:, -1] = 0.0
        self.history[tracks, -1, :2] = detections[found, :2]
        self.history[tracks, -1, 2] = 1.0
        self.misses += 1
        self.misses[tracks] = 0

        keep = self.misses <= self.cfg.max_misses
        new = np.delete(detections, found, axis=0)
        n = len(new)
        self.pos = np.vstack([self.pos[keep], new[:, :2]])
        self.vel = np.vstack([self.vel[keep], np.zeros((n, 2))])
        self.radius = np.append(self.radius[keep], new[:, 2])
        self.cov = np.vstack([self.cov[keep], np.tile([r, 0.0, (MAX_SPEED / 2.0) ** 2], (n, 1))])
        self.misses = np.append(self.misses[keep], np.zeros(n, dtype=int))
        self.hits = np.append(self.hits[keep], np.ones(n, dtype=int))
        self.truth = np.append(self.truth[keep], new[:, 3].astype(int))
        history = np.zeros((n, HISTORY, 3))
        history[:, -1] = np.column_stack([new[:, :2], np.ones(n)])
        self.history = np.concatenate([self.history[keep], history])

    def _match(self, detections):
        """Indices of matched tracks and detections, nearest pairs first."""
        if not len(self.pos) or not len(detections):
            return np.zeros(0, dtype=int), np.zeros(0, dtype=int)
        gap = detections[None, :, :2] - self.pos[:, None]
        dist = np.hypot(gap[..., 0], gap[..., 1])
        gate = self.cfg.gate + MAX_SPEED * self.dt * self.misses
        pairs = np.argwhere(dist <= gate[:, None])
        tracks, found = [], []
        for i, j in pairs[np.argsort(dist[pairs[:, 0], pairs[:, 1]], kind="stable")].tolist():
            if i not in tracks and j not in found:
                tracks.append(i)
                found.append(j)
        return np.array(tracks, dtype=int), np.array(found, dtype=int)


def constant_velocity(tracker, horizons, env=None):
    """Predicted positions with shape (horizons, tracks, 2)."""
    return tracker.pos + np.asarray(horizons)[:, None, None] * tracker.vel


def constant_position(tracker, horizons, env=None):
    """Reference that keeps every track where it is."""
    return np.repeat(tracker.pos[None], len(horizons), axis=0)


PREDICTORS = {
    "cv": constant_velocity, "static": constant_position, "nn": learned, "oracle": oracle,
}
