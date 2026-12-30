"""Configuration dataclasses for the navigation environment."""

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path

import yaml


@dataclass(frozen=True)
class Limits:
    """Commanded velocity limits in the order (vx, vy, wz).

    These are assumed values. Replace them with the training ranges of the
    frozen locomotion controller once it is chosen.
    """

    low: tuple = (-0.5, -0.5, -1.0)
    high: tuple = (1.0, 0.5, 1.0)
    acc: tuple = (2.0, 2.0, 4.0)
    deadband: float = 0.05
    tau: float = 0.15


@dataclass(frozen=True)
class LidarCfg:
    r_max: float = 5.0
    ray_offsets_deg: tuple = (-3.75, -1.25, 1.25, 3.75)
    noise: bool = True
    sigma_abs: float = 0.01
    sigma_rel: float = 0.01
    dropout: float = 0.02
    blind_deg: float = 0.0
    delay: int = 0


@dataclass(frozen=True)
class RewardCfg:
    gamma: float = 0.99
    k_phi: float = 0.5
    r_goal: float = 10.0
    r_col: float = -10.0
    r_timeout: float = -2.0
    r_step: float = -0.01
    k_clear: float = 1.0
    d_safe: float = 0.5
    lam_smooth: float = 0.05
    zero_terminal_potential: bool = False
    lam_shield: float = 0.0


@dataclass(frozen=True)
class ShieldCfg:
    """Safety filter. r_safe is measured from the robot centre."""

    enabled: bool = False
    r_safe: float = 0.6
    alpha: float = 2.0
    iterations: int = 40
    # Also limit the speed toward predicted obstacles, with a margin of k_sigma standard
    # deviations of the prediction.
    predictive: bool = False
    k_sigma: float = 1.0


@dataclass(frozen=True)
class StageCfg:
    """Obstacle population used for an episode."""

    name: str = "goal_only"
    n_obstacles: tuple = (0, 0)
    speed: tuple = (0.0, 0.0)
    kinds: tuple = ()
    turn_rate: tuple = (0.05, 0.3)


@dataclass(frozen=True)
class PredictionCfg:
    """Detections, tracker and predictor that fill the prediction slots."""

    kind: str = "none"
    pos_noise: float = 0.05
    miss_prob: float = 0.05
    accel_noise: float = 1.0
    gate: float = 0.4
    max_misses: int = 10


@dataclass(frozen=True)
class EnvCfg:
    half_size: float = 6.0
    robot_radius: float = 0.35
    goal_radius: float = 0.4
    dt: float = 0.1
    max_steps: int = 400
    start_wall_margin: float = 1.0
    goal_wall_margin: float = 0.8
    goal_dist: tuple = (4.0, 9.0)
    obstacle_radius: tuple = (0.2, 0.45)
    gap_robot: float = 1.5
    gap_goal: float = 1.0
    gap_obstacle: float = 0.3
    spawn_tries: int = 200
    limits: Limits = field(default_factory=Limits)
    lidar: LidarCfg = field(default_factory=LidarCfg)
    reward: RewardCfg = field(default_factory=RewardCfg)
    shield: ShieldCfg = field(default_factory=ShieldCfg)
    prediction: PredictionCfg = field(default_factory=PredictionCfg)
    # Observe the command that was executed at the last step, after the shield and the
    # deadband, instead of the raw policy action.
    observe_executed: bool = False
    stage: StageCfg = field(default_factory=StageCfg)


# Settings of the shielded rows. The penalty weight makes the mean penalty about 20% of the
# mean progress reward per step, measured with the Phase 3 policies on C4.
SHIELD_OVERRIDES = {
    "shield": {"enabled": True},
    "observe_executed": True,
    "reward": {"lam_shield": 0.45},
}

# Added for the row with the predictive shield. Chosen on training seeds.
PREDICTIVE_SHIELD_OVERRIDES = {"shield": {"predictive": True, "k_sigma": 1.0}}


def apply_overrides(cfg, overrides):
    """Return a copy of a config dataclass with nested overrides applied."""
    names = {f.name for f in dataclasses.fields(cfg)}
    unknown = set(overrides) - names
    if unknown:
        raise ValueError(f"Unknown {type(cfg).__name__} keys: {sorted(unknown)}")
    changes = {}
    for key, value in overrides.items():
        current = getattr(cfg, key)
        if dataclasses.is_dataclass(current):
            value = apply_overrides(current, value or {})
        elif isinstance(value, list):
            value = tuple(value)
        changes[key] = value
    return dataclasses.replace(cfg, **changes)


def load_env_cfg(path):
    """Load an EnvCfg from a yaml file that lists only the changed values."""
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    return apply_overrides(EnvCfg(), data)
