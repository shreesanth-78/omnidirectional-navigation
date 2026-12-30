"""Curriculum stages, evaluation suites and the promotion callback."""

from collections import deque
from dataclasses import dataclass
from typing import Optional

from stable_baselines3.common.callbacks import BaseCallback

from .config import StageCfg

TRAIN_KINDS = ("static", "orca", "social_force", "random_turn", "stop_and_go")

STAGES = (
    StageCfg("C0", (0, 0), (0.0, 0.0), ()),
    StageCfg("C1", (3, 6), (0.0, 0.0), ("static",)),
    StageCfg("C2", (3, 6), (0.3, 0.6), ("static", "orca", "social_force", "stop_and_go")),
    StageCfg("C3", (5, 8), (0.3, 1.0), TRAIN_KINDS, (0.05, 0.2)),
    StageCfg("C4", (8, 12), (0.3, 1.5), TRAIN_KINDS, (0.05, 0.3)),
)

HELDOUT_SUITES = {
    "heldout_chaser": StageCfg(
        "heldout_chaser", (8, 12), (0.3, 1.5), ("chaser", "orca", "social_force")
    ),
    "heldout_erratic": StageCfg(
        "heldout_erratic", (8, 12), (0.3, 1.5), ("random_turn",), (0.4, 0.6)
    ),
}

# Like heldout_erratic, with the same rate of random turns (1/s) for every obstacle.
ERRATIC_SWEEP = {
    f"erratic_{rate:g}": StageCfg(
        f"erratic_{rate:g}", (8, 12), (0.3, 1.5), ("random_turn",), (rate, rate)
    )
    for rate in (0.0, 0.25, 0.5, 1.0, 2.0)
}

SUITES = {**{stage.name: stage for stage in STAGES}, **HELDOUT_SUITES, **ERRATIC_SWEEP}

# Training seeds stay below this value, evaluation seeds start at it.
EVAL_SEED_START = 1_000_000


@dataclass(frozen=True)
class Gate:
    """Promotion rule. A stage without max_steps runs to the end."""

    min_steps: int = 0
    max_steps: Optional[int] = None
    min_success: float = 0.0
    max_collision: float = 1.0


GATES = (
    Gate(100_000, 300_000, 0.95),
    Gate(300_000, 800_000, 0.90, 0.05),
    Gate(500_000, 1_500_000, 0.85, 0.08),
    Gate(750_000, 2_000_000, 0.80, 0.10),
    Gate(),
)


def curriculum_up_to(stage_name):
    """Stages and gates that end at the given stage, which then never ends."""
    last = [stage.name for stage in STAGES].index(stage_name)
    return STAGES[: last + 1], GATES[:last] + (Gate(),)


class CurriculumManager:
    """Decides when to move on to the next stage."""

    def __init__(self, stages=STAGES, gates=GATES, window=100):
        if len(stages) != len(gates):
            raise ValueError("Every stage needs a gate")
        self.stages = stages
        self.gates = gates
        self.index = 0
        self.steps = 0
        self.total_steps = 0
        self.results = deque(maxlen=window)
        self.promotions = []

    @property
    def stage(self):
        return self.stages[self.index]

    @property
    def earlier_stages(self):
        return self.stages[: self.index]

    def record(self, stage_name, success, collision):
        """Count a finished episode. Replays of earlier stages are ignored."""
        if stage_name == self.stage.name:
            self.results.append((bool(success), bool(collision)))

    def advance(self, n_steps):
        """Add environment steps and return True if the stage changed."""
        self.steps += n_steps
        self.total_steps += n_steps
        gate = self.gates[self.index]
        if gate.max_steps is None:
            return False
        passed = self._passed(gate)
        if self.steps < gate.max_steps and not passed:
            return False
        self.promotions.append(
            {"stage": self.stage.name, "total_steps": self.total_steps, "gate_passed": passed}
        )
        self.index += 1
        self.steps = 0
        self.results.clear()
        return True

    def _passed(self, gate):
        if self.steps < gate.min_steps or len(self.results) < self.results.maxlen:
            return False
        success, collision = (sum(column) / len(self.results) for column in zip(*self.results))
        return success >= gate.min_success and collision <= gate.max_collision


class CurriculumCallback(BaseCallback):
    """Feeds episode results to the manager and sets the stage of all envs.

    A new stage takes effect in each environment at its next reset.
    """

    def __init__(self, manager=None, replay_prob=0.2, verbose=0):
        super().__init__(verbose)
        self.manager = manager or CurriculumManager()
        self.replay_prob = replay_prob

    def _push_stage(self):
        self.training_env.env_method(
            "set_stage", self.manager.stage, self.manager.earlier_stages, self.replay_prob
        )

    def _on_training_start(self):
        self._push_stage()

    def _on_step(self):
        for done, info in zip(self.locals["dones"], self.locals["infos"]):
            if done:
                metrics = info["episode_metrics"]
                self.manager.record(info["stage"], metrics["success"], metrics["collision"])
        if self.manager.advance(self.training_env.num_envs):
            self._push_stage()
        self.logger.record("curriculum/stage", self.manager.index)
        return True
