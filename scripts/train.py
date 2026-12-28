"""Train a navigation policy with the curriculum.

Example: python scripts/train.py --algo ppo --mode diff --seed 0 --steps 1500000
"""

import argparse
import csv
import dataclasses
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
from stable_baselines3 import DQN, PPO  # noqa: E402
from stable_baselines3.common.callbacks import BaseCallback, CallbackList  # noqa: E402
from stable_baselines3.common.logger import configure  # noqa: E402
from stable_baselines3.common.vec_env import DummyVecEnv, VecMonitor  # noqa: E402

from go2_nav.config import EnvCfg, load_env_cfg  # noqa: E402
from go2_nav.curriculum import (  # noqa: E402
    EVAL_SEED_START, STAGES, CurriculumCallback, CurriculumManager, curriculum_up_to,
)
from go2_nav.wrappers import ACTION_MODES, make_env  # noqa: E402

N_ENVS = 8
NETWORK = [256, 256]
ALGORITHMS = {"dqn": DQN, "ppo": PPO}
HYPERPARAMETERS = {
    "dqn": dict(
        learning_rate=3e-4, buffer_size=200_000, learning_starts=10_000, batch_size=128,
        train_freq=1, gradient_steps=2, target_update_interval=5_000,
        exploration_fraction=0.2, exploration_final_eps=0.05,
        policy_kwargs=dict(net_arch=NETWORK),
    ),
    "ppo": dict(
        learning_rate=3e-4, n_steps=1024, batch_size=512, n_epochs=10, gae_lambda=0.95,
        clip_range=0.2, ent_coef=0.005,
        policy_kwargs=dict(net_arch=NETWORK, log_std_init=-0.5),
    ),
}


class EpisodeLog(BaseCallback):
    """Write one csv row per finished training episode."""

    FIELDS = ("total_steps", "stage", "success", "collision", "timeout", "steps", "return")

    def __init__(self, path):
        super().__init__()
        self.path = path

    def _on_training_start(self):
        self.file = open(self.path, "w", newline="", encoding="utf-8")
        self.writer = csv.writer(self.file)
        self.writer.writerow(self.FIELDS)

    def _on_step(self):
        for done, info in zip(self.locals["dones"], self.locals["infos"]):
            if done:
                m = info["episode_metrics"]
                self.writer.writerow(
                    [self.num_timesteps, info["stage"]]
                    + [int(m[k]) for k in ("success", "collision", "timeout", "steps")]
                    + [round(m["return"], 4)]
                )
        return True

    def _on_training_end(self):
        self.file.close()


def git_state():
    def git(*args):
        return subprocess.run(
            ["git", *args], cwd=ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()

    return {"commit": git("rev-parse", "HEAD"), "uncommitted_changes": bool(git("status", "--porcelain"))}


def train(algo, mode, seed, steps, out, last_stage="C2", cfg=None, hyperparameters=None):
    """Train one policy, save it with its settings and return the model."""
    if not 0 <= seed < EVAL_SEED_START - N_ENVS:
        raise ValueError("The training seed overlaps the evaluation seeds")
    cfg = cfg or EnvCfg()
    settings = {**HYPERPARAMETERS[algo], "gamma": cfg.reward.gamma, **(hyperparameters or {})}
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    record = {
        "algo": algo, "mode": mode, "seed": seed, "steps": steps, "last_stage": last_stage,
        "n_envs": N_ENVS, "hyperparameters": settings, "env": dataclasses.asdict(cfg),
        "git": git_state(), "torch": torch.__version__,
    }
    (out / "config.json").write_text(json.dumps(record, indent=2), encoding="utf-8")

    torch.set_num_threads(2)
    env = VecMonitor(DummyVecEnv([lambda: make_env(mode, cfg)] * N_ENVS))
    model = ALGORITHMS[algo]("MlpPolicy", env, seed=seed, device="cpu", **settings)
    model.set_logger(configure(str(out), ["csv", "tensorboard"]))
    manager = CurriculumManager(*curriculum_up_to(last_stage))
    start = time.time()
    model.learn(
        steps, callback=CallbackList([CurriculumCallback(manager), EpisodeLog(out / "episodes.csv")])
    )
    model.save(out / "model")
    summary = {
        "seconds": round(time.time() - start, 1),
        "final_stage": manager.stage.name,
        "promotions": manager.promotions,
    }
    (out / "training.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    env.close()
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--algo", choices=ALGORITHMS, required=True)
    parser.add_argument("--mode", choices=ACTION_MODES, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=1_500_000)
    parser.add_argument("--last-stage", choices=[s.name for s in STAGES], default="C2")
    parser.add_argument("--config", type=Path, help="yaml file with environment overrides")
    parser.add_argument("--out", type=Path, help="default: runs/<algo>_<mode>_seed<seed>")
    args = parser.parse_args()
    out = args.out or ROOT / "runs" / f"{args.algo}_{args.mode}_seed{args.seed}"
    cfg = load_env_cfg(args.config) if args.config else None
    train(args.algo, args.mode, args.seed, args.steps, out, args.last_stage, cfg)
    print((out / "training.json").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
