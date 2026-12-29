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

    def filter(self, cmd, ranges):
        """Return the trimmed command for sector ranges in metres."""
        cmd = np.asarray(cmd, dtype=float)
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

    def _project(self, velocity, bounds):
        """Project onto the most violated limit until all of them hold."""
        for _ in range(self.cfg.iterations):
            excess = self.normals @ velocity - bounds
            worst = int(excess.argmax())
            if excess[worst] <= 0.1 * TOLERANCE:
                break
            velocity = velocity - excess[worst] * self.normals[worst]
        return velocity
