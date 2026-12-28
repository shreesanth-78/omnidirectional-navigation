"""Moving obstacles: behaviours, wall reflection and spawning.

Every step draws the same number of random values whatever the robot does, so
a clone of the field replays the same random events in the future.
"""

import copy

import numpy as np

KINDS = ("static", "orca", "social_force", "random_turn", "stop_and_go", "chaser")
STATIC, ORCA, SOCIAL_FORCE, RANDOM_TURN, STOP_AND_GO, CHASER = range(len(KINDS))

ORCA_HORIZON = 3.0
ORCA_WEIGHT = 1.0
ORCA_HEADINGS = np.arange(16) * (2.0 * np.pi / 16)
SF_RELAX = 0.5
SF_STRENGTH = 2.0
SF_RANGE = 0.3
MOVE_TIME = (1.0, 3.0)
STOP_TIME = (0.5, 2.0)
CHASER_TURN_RATE = 1.5
WAYPOINT_MARGIN = 0.8
WAYPOINT_REACHED = 0.5


def _lerp(bounds, u):
    return bounds[0] + (bounds[1] - bounds[0]) * u


def _unit(angle):
    return np.stack([np.cos(angle), np.sin(angle)], axis=-1)


class ObstacleField:
    """State of all obstacles in the odometry frame."""

    def __init__(self, pos, radius, kind, speed, heading, turn_rate, half_size, rng):
        self.pos = np.array(pos, dtype=float).reshape(-1, 2)
        n = len(self.pos)
        self.radius = np.array(radius, dtype=float).reshape(n)
        self.kind = np.array(kind, dtype=int).reshape(n)
        self.speed = np.where(self.kind == STATIC, 0.0, np.array(speed, dtype=float).reshape(n))
        self.heading = np.array(heading, dtype=float).reshape(n)
        self.turn_rate = np.array(turn_rate, dtype=float).reshape(n)
        self.half_size = half_size
        self.rng = rng
        self.vel = self.speed[:, None] * _unit(self.heading)
        self.waypoint = self._random_waypoints(rng.random((n, 2)))
        self.moving = np.ones(n, dtype=bool)
        self.timer = _lerp(MOVE_TIME, rng.random(n))

    def __len__(self):
        return len(self.pos)

    def clone(self):
        """Independent copy, including the state of the random stream."""
        return copy.deepcopy(self)

    def as_array(self):
        """Rows of x, y, vx, vy, radius."""
        return np.column_stack([self.pos, self.vel, self.radius])

    def _random_waypoints(self, u):
        return (2.0 * u - 1.0) * (self.half_size - WAYPOINT_MARGIN)

    def step(self, dt, robot_pos, robot_vel, robot_radius):
        """Advance all obstacles, treating the robot as another agent."""
        n = len(self)
        if n == 0:
            return
        u = self.rng.random((n, 4))
        robot_pos = np.asarray(robot_pos, dtype=float)
        robot_vel = np.asarray(robot_vel, dtype=float)

        reached = np.linalg.norm(self.waypoint - self.pos, axis=1) < WAYPOINT_REACHED
        self.waypoint = np.where(reached[:, None], self._random_waypoints(u[:, 2:]), self.waypoint)

        others = (
            np.vstack([self.pos, robot_pos]),
            np.vstack([self.vel, robot_vel]),
            np.append(self.radius, robot_radius),
        )
        vel = self.vel.copy()
        for kind, rule in (
            (ORCA, self._orca),
            (SOCIAL_FORCE, self._social_force),
            (RANDOM_TURN, self._random_turn),
            (STOP_AND_GO, self._stop_and_go),
            (CHASER, self._chaser),
        ):
            idx = np.flatnonzero(self.kind == kind)
            if len(idx):
                vel[idx] = rule(idx, dt, u[idx], others)
        self.vel = vel
        self.pos = self.pos + vel * dt
        self._reflect()

    def _reflect(self):
        limit = (self.half_size - self.radius)[:, None]
        over = np.abs(self.pos) > limit
        if not over.any():
            return
        self.pos = np.clip(self.pos, -limit, limit)
        inward = -np.sign(self.pos)
        self.vel = np.where(over, inward * np.abs(self.vel), self.vel)
        direction = np.where(over, inward * np.abs(_unit(self.heading)), _unit(self.heading))
        turned = over.any(axis=1)
        self.heading = np.where(
            turned, np.arctan2(direction[:, 1], direction[:, 0]), self.heading
        )

    def _to_waypoint(self, idx):
        to = self.waypoint[idx] - self.pos[idx]
        return to / np.maximum(np.linalg.norm(to, axis=1, keepdims=True), 1e-9)

    def _orca(self, idx, dt, u, others):
        """Pick the sampled velocity that best trades progress for safety."""
        pos, vel, radius = others
        direction = self._to_waypoint(idx)
        speed = self.speed[idx]
        base = np.arctan2(direction[:, 1], direction[:, 0])
        dirs = _unit(base[:, None] + ORCA_HEADINGS)
        full = dirs * speed[:, None, None]
        candidates = np.concatenate([full, 0.5 * full, np.zeros((len(idx), 1, 2))], axis=1)
        preferred = full[:, :1]

        rel_p = (pos[None] - self.pos[idx][:, None])[:, None]
        rel_v = candidates[:, :, None] - vel[None, None]
        reach = (radius[None] + self.radius[idx][:, None])[:, None]
        a = (rel_v**2).sum(-1)
        b = (rel_p * rel_v).sum(-1)
        c = (rel_p**2).sum(-1) - reach**2
        disc = b**2 - a * c
        hit = (disc > 0.0) & (b > 0.0)
        ttc = np.where(
            hit, (b - np.sqrt(np.maximum(disc, 0.0))) / np.maximum(a, 1e-9), np.inf
        )
        ttc = np.where((c < 0.0) & (b > 0.0), 0.0, ttc)
        ttc[np.arange(len(idx)), :, idx] = np.inf
        ttc = ttc.min(axis=-1)
        penalty = np.where(ttc < ORCA_HORIZON, ORCA_WEIGHT / np.maximum(ttc, 0.05), 0.0)
        cost = np.linalg.norm(candidates - preferred, axis=-1) + penalty
        return candidates[np.arange(len(idx)), cost.argmin(axis=1)]

    def _social_force(self, idx, dt, u, others):
        pos, _, radius = others
        desired = self._to_waypoint(idx) * self.speed[idx][:, None]
        away = self.pos[idx][:, None] - pos[None]
        dist = np.maximum(np.linalg.norm(away, axis=-1), 1e-6)
        gap = dist - radius[None] - self.radius[idx][:, None]
        strength = SF_STRENGTH * np.exp(np.minimum(-gap / SF_RANGE, 3.0))
        strength[np.arange(len(idx)), idx] = 0.0
        push = (away / dist[..., None] * strength[..., None]).sum(axis=1)
        vel = self.vel[idx] + ((desired - self.vel[idx]) / SF_RELAX + push) * dt
        norm = np.linalg.norm(vel, axis=1)
        return vel * np.minimum(1.0, self.speed[idx] / np.maximum(norm, 1e-9))[:, None]

    def _random_turn(self, idx, dt, u, others):
        turn = u[:, 0] < 1.0 - np.exp(-self.turn_rate[idx] * dt)
        angle = np.pi * (0.5 + 0.5 * u[:, 1]) * np.where(u[:, 2] < 0.5, -1.0, 1.0)
        self.heading[idx] += np.where(turn, angle, 0.0)
        return self.speed[idx][:, None] * _unit(self.heading[idx])

    def _stop_and_go(self, idx, dt, u, others):
        self.timer[idx] -= dt
        switch = self.timer[idx] <= 0.0
        moving = self.moving[idx] ^ switch
        fresh = np.where(moving, _lerp(MOVE_TIME, u[:, 0]), _lerp(STOP_TIME, u[:, 0]))
        self.timer[idx] = np.where(switch, fresh, self.timer[idx])
        self.moving[idx] = moving
        return (self.speed[idx] * moving)[:, None] * _unit(self.heading[idx])

    def _chaser(self, idx, dt, u, others):
        to = others[0][-1] - self.pos[idx]
        error = np.arctan2(to[:, 1], to[:, 0]) - self.heading[idx]
        error = (error + np.pi) % (2.0 * np.pi) - np.pi
        limit = CHASER_TURN_RATE * dt
        self.heading[idx] += np.clip(error, -limit, limit)
        return self.speed[idx][:, None] * _unit(self.heading[idx])


def spawn(cfg, robot_pos, goal, layout_rng, motion_rng):
    """Place the obstacles of the configured stage by rejection sampling.

    Gaps are measured between surfaces, and the goal counts as a circle of the
    goal radius. An obstacle that finds no free place is dropped.
    """
    stage = cfg.stage
    placed, radii = [], []
    for _ in range(int(layout_rng.integers(stage.n_obstacles[0], stage.n_obstacles[1] + 1))):
        radius = layout_rng.uniform(*cfg.obstacle_radius)
        limit = cfg.half_size - radius
        for _ in range(cfg.spawn_tries):
            p = layout_rng.uniform(-limit, limit, 2)
            if np.hypot(*(p - robot_pos)) - radius - cfg.robot_radius < cfg.gap_robot:
                continue
            if np.hypot(*(p - goal)) - radius - cfg.goal_radius < cfg.gap_goal:
                continue
            if any(
                np.hypot(*(p - q)) - radius - r < cfg.gap_obstacle
                for q, r in zip(placed, radii)
            ):
                continue
            placed.append(p)
            radii.append(radius)
            break
    n = len(placed)
    names = [stage.kinds[i] for i in layout_rng.integers(len(stage.kinds), size=n)] if n else []
    return ObstacleField(
        pos=placed,
        radius=radii,
        kind=[KINDS.index(name) for name in names],
        speed=layout_rng.uniform(*stage.speed, size=n),
        heading=layout_rng.uniform(-np.pi, np.pi, size=n),
        turn_rate=layout_rng.uniform(*stage.turn_rate, size=n),
        half_size=cfg.half_size,
        rng=motion_rng,
    )
