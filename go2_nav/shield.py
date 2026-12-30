"""Safety filter that trims velocity commands toward nearby obstacles."""

import numpy as np

from .spaces import SECTOR_ANGLES

NORMALS = np.column_stack([np.cos(SECTOR_ANGLES), np.sin(SECTOR_ANGLES)])
BOX = np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]])
TOLERANCE = 1e-3


class Shield:
    """Barrier filter on (vx, vy) from the sector ranges of the LiDAR.

    Every sector with range d allows an approach speed of at most alpha * (d - r_safe).
    Inside r_safe this asks for a retreat. If all these limits cannot hold together, the
    filter only forbids moving closer, which standing still always satisfies. The turn
    rate is not changed. Sectors that read clear, such as a blind wedge, give no protection.
    """

    def __init__(self, cfg, limits):
        self.cfg = cfg
        self.normals = np.vstack([NORMALS, BOX])
        self.low, self.high = np.array(limits.low[:2]), np.array(limits.high[:2])
        self.box = np.array([limits.high[0], -limits.low[0], limits.high[1], -limits.low[1]])

    def filter(self, cmd, ranges, predicted=None):
        """Return the trimmed command for sector ranges in metres.

        predicted holds further limits as unit vectors (n, 2) and speeds (n,). They come
        after the measured ones: if both cannot hold, predicted retreats are dropped first
        and then all predicted limits.
        """
        cmd = np.asarray(cmd, dtype=float)
        if predicted is not None and len(predicted[1]):
            normals = np.vstack([self.normals, predicted[0]])
            measured = np.concatenate([self.cfg.alpha * (ranges - self.cfg.r_safe), self.box])
            for speeds in (predicted[1], np.maximum(predicted[1], 0.0)):
                bounds = np.concatenate([measured, speeds])
                velocity = self._project(cmd[:2], bounds, normals)
                if (normals @ velocity - bounds).max() <= TOLERANCE:
                    velocity = np.clip(velocity, self.low, self.high)
                    return np.array([velocity[0], velocity[1], cmd[2]])
        bounds = np.concatenate([self.cfg.alpha * (ranges - self.cfg.r_safe), self.box])
        if (self.normals @ cmd[:2] <= bounds + 1e-9).all():
            return cmd.copy()
        velocity = self._project(cmd[:2], bounds)
        if (self.normals @ velocity - bounds).max() > TOLERANCE:
            bounds = np.maximum(bounds, 0.0)
            velocity = self._project(cmd[:2], bounds)
            approach = self.normals @ velocity
            over = approach > bounds
            if over.any():
                velocity = velocity * (bounds[over] / approach[over]).min()
        velocity = np.clip(velocity, self.low, self.high)
        return np.array([velocity[0], velocity[1], cmd[2]])

    def _project(self, velocity, bounds, normals=None):
        """Project onto the most violated limit until all of them hold."""
        normals = self.normals if normals is None else normals
        for _ in range(self.cfg.iterations):
            excess = normals @ velocity - bounds
            worst = int(excess.argmax())
            if excess[worst] <= 0.1 * TOLERANCE:
                break
            velocity = velocity - excess[worst] * normals[worst]
        return velocity

    def track_limits(self, centres, radius, std, horizons):
        """Limits from predicted obstacle centres (horizons, tracks, 2) in the body frame.

        The robot must not get closer to a predicted obstacle than r_safe plus the margin
        by the time of the prediction. A retreat is asked for at most at full speed.
        """
        dist = np.hypot(centres[..., 0], centres[..., 1])
        normals = centres / np.maximum(dist, 1e-6)[..., None]
        gap = dist - radius - self.cfg.r_safe - self.cfg.k_sigma * std
        speeds = gap / np.asarray(horizons)[:, None]
        normals, speeds = normals.reshape(-1, 2), speeds.ravel()
        fastest = np.where(normals > 0.0, -normals * self.low, -normals * self.high).sum(axis=1)
        return normals, np.maximum(speeds, -fastest)
