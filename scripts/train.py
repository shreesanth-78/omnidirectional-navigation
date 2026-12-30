"""Train a navigation policy with the curriculum.

Example: python scripts/train.py --algo ppo --mode diff --seed 0 --steps 1500000
Every run writes a checkpoint regularly. Add --resume to continue an interrupted run,
which gives the same model as a run without the interruption.
"""

import argparse
import csv
import dataclasses
import io
import json
import os
import pickle
import random
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from sb3_contrib import RecurrentPPO  # noqa: E402
from stable_baselines3 import DQN, PPO  # noqa: E402
from stable_baselines3.common.callbacks import BaseCallback, CallbackList  # noqa: E402
from stable_baselines3.common.logger import configure  # noqa: E402
from stable_baselines3.common.vec_env import DummyVecEnv, VecMonitor  # noqa: E402

from go2_nav.config import PREDICTIVE_SHIELD_OVERRIDES, SHIELD_OVERRIDES, EnvCfg, apply_overrides, load_env_cfg  # noqa: E402
from go2_nav.curriculum import (  # noqa: E402
    EVAL_SEED_START, STAGES, CurriculumCallback, CurriculumManager, Gate, curriculum_up_to,
)
from go2_nav.policies import FastLstmPolicy  # noqa: E402
from go2_nav.power import disable_power_throttling, keep_awake  # noqa: E402
from go2_nav.predictor import fingerprint  # noqa: E402
from go2_nav.wrappers import ACTION_MODES, make_env  # noqa: E402

N_ENVS = 8
NETWORK = [256, 256]
CHECKPOINT_EVERY = 100_000
ALGORITHMS = {"dqn": DQN, "ppo": PPO, "recurrent_ppo": RecurrentPPO}
POLICIES = {"dqn": "MlpPolicy", "ppo": "MlpPolicy", "recurrent_ppo": FastLstmPolicy}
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
    "recurrent_ppo": dict(
        learning_rate=3e-4, n_steps=1024, batch_size=512, n_epochs=10, gae_lambda=0.95,
        clip_range=0.2, ent_coef=0.005,
        policy_kwargs=dict(net_arch=NETWORK, log_std_init=-0.5, lstm_hidden_size=128),
    ),
}


class EpisodeLog(BaseCallback):
    """Write one csv row per finished training episode."""

    FIELDS = ("total_steps", "stage", "success", "collision", "timeout", "steps", "return")

    def __init__(self, path, keep_bytes=0):
        super().__init__()
        self.path = path
        self.keep_bytes = keep_bytes

    def _on_training_start(self):
        """Start a new file, or drop the rows written after the checkpoint."""
        self.file = open(self.path, "a", newline="", encoding="utf-8")
        self.file.truncate(self.keep_bytes)
        self.writer = csv.writer(self.file)
        if not self.keep_bytes:
            self.writer.writerow(self.FIELDS)

    def size(self):
        self.file.flush()
        return os.path.getsize(self.path)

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


class Checkpoint(BaseCallback):
    """Save everything needed to continue a run exactly.

    The state is taken between two rollouts. The rollout buffer of PPO is empty then. The
    replay buffer of DQN is saved with the rest.
    """

    def __init__(self, path, every, manager, episode_log):
        super().__init__()
        self.path = path
        self.every = every
        self.manager = manager
        self.episode_log = episode_log

    def _on_training_start(self):
        self.last = self.num_timesteps

    def _on_step(self):
        return True

    def _on_rollout_start(self):
        if self.num_timesteps - self.last < self.every:
            return
        self.last = self.num_timesteps
        model = io.BytesIO()
        self.model.save(model)
        state = {
            "model": model.getvalue(),
            "env": pickle.dumps(self.training_env.unwrapped.envs),
            "monitor": (self.training_env.episode_returns, self.training_env.episode_lengths),
            "manager": self.manager,
            "episode_log_bytes": self.episode_log.size(),
            "lstm": getattr(self.model, "_last_lstm_states", None),
            "replay": getattr(self.model, "replay_buffer", None),
            "exploration": self.model.action_space.np_random.bit_generator.state,
            "random": (random.getstate(), np.random.get_state(), torch.get_rng_state()),
            "random_gpu": torch.cuda.get_rng_state() if self.model.device.type == "cuda" else None,
        }
        partial = self.path.with_suffix(".partial")
        with open(partial, "wb") as file:
            pickle.dump(state, file, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(partial, self.path)


def git_state():
    def git(*args):
        return subprocess.run(
            ["git", *args], cwd=ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()

    return {"commit": git("rev-parse", "HEAD"), "uncommitted_changes": bool(git("status", "--porcelain"))}


def make_vec_env(mode, cfg, stage, frames):
    return VecMonitor(DummyVecEnv([lambda: make_env(mode, cfg, stage, frames)] * N_ENVS))


def train(algo, mode, seed, steps, out, last_stage="C2", cfg=None, hyperparameters=None,
          curriculum=True, resume=False, checkpoint_every=CHECKPOINT_EVERY, frames=1,
          device="cpu"):
    """Train one policy, save it with its settings and return the model.

    Without the curriculum the whole run uses the last stage.
    """
    if not 0 <= seed < EVAL_SEED_START - N_ENVS:
        raise ValueError("The training seed overlaps the evaluation seeds")
    cfg = cfg or EnvCfg()
    if cfg.prediction.kind == "oracle":
        raise ValueError("The oracle knows the future and is only for evaluation")
    settings = {**HYPERPARAMETERS[algo], "gamma": cfg.reward.gamma, **(hyperparameters or {})}
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    checkpoint_path = out / "checkpoint.pkl"
    record = {
        "algo": algo, "mode": mode, "frames": frames, "seed": seed, "steps": steps, "last_stage": last_stage,
        "curriculum": curriculum, "shaping": cfg.reward.k_phi != 0.0,
        "n_envs": N_ENVS, "device": device, "hyperparameters": settings,
        "env": dataclasses.asdict(cfg),
        "git": git_state(), "torch": torch.__version__,
    }
    if cfg.prediction.kind == "nn":
        record["predictor"] = fingerprint()
    record = json.loads(json.dumps(record))
    resume = resume and checkpoint_path.exists()
    if resume:
        old = json.loads((out / "config.json").read_text(encoding="utf-8"))
        changed = [k for k in record if k != "git" and record[k] != old.get(k)]
        if changed:
            raise ValueError(f"Cannot resume, settings differ: {changed}")
        old.setdefault("resumed_at_git", []).append(record["git"])
        record = old
    (out / "config.json").write_text(json.dumps(record, indent=2), encoding="utf-8")

    torch.set_num_threads(2)
    stages, gates = curriculum_up_to(last_stage)
    if not curriculum:
        stages, gates = stages[-1:], (Gate(),)
    env = make_vec_env(mode, cfg, stages[0], frames)
    if resume:
        # The checkpoint is a pickle written by this script. Never load one from elsewhere.
        state = pickle.loads(checkpoint_path.read_bytes())
        env.unwrapped.envs = pickle.loads(state["env"])
        model = ALGORITHMS[algo].load(
            io.BytesIO(state["model"]), env=env, device=device, force_reset=False
        )
        manager = state["manager"]
        log = EpisodeLog(out / "episodes.csv", state["episode_log_bytes"])
        log_dir = out / f"resumed_{model.num_timesteps}"
    else:
        model = ALGORITHMS[algo](POLICIES[algo], env, seed=seed, device=device, **settings)
        manager = CurriculumManager(stages, gates)
        log = EpisodeLog(out / "episodes.csv")
        log_dir = out
    model.set_logger(configure(str(log_dir), ["csv", "tensorboard"]))
    callbacks = [
        CurriculumCallback(manager), log, Checkpoint(checkpoint_path, checkpoint_every, manager, log)
    ]
    if resume:
        env.episode_returns, env.episode_lengths = state["monitor"]
        if state["lstm"] is not None:
            model._last_lstm_states = state["lstm"]
        if state.get("replay") is not None:
            model.replay_buffer = state["replay"]
            # Loading seeds the random actions of DQN again.
            model.action_space.np_random.bit_generator.state = state["exploration"]
        python_state, numpy_state, torch_state = state["random"]
        random.setstate(python_state)
        np.random.set_state(numpy_state)
        torch.set_rng_state(torch_state)
        if state["random_gpu"] is not None:
            torch.cuda.set_rng_state(state["random_gpu"])
    start, first_step = time.time(), model.num_timesteps
    model.learn(
        steps - first_step, callback=CallbackList(callbacks), reset_num_timesteps=not resume
    )
    model.save(out / "model")
    summary = {
        "seconds": round(time.time() - start, 1),
        "resumed_from_step": first_step,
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
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--frames", type=int, default=1, help="observations joined as input")
    parser.add_argument("--no-curriculum", action="store_true", help="train on the last stage only")
    parser.add_argument("--no-shaping", action="store_true", help="remove the shaping reward")
    parser.add_argument("--shield", action="store_true", help="train with the safety shield")
    parser.add_argument("--predictive-shield", action="store_true", help="shield that also uses predictions")
    parser.add_argument("--prediction", choices=("cv", "nn"), help="fill the prediction slots")
    parser.add_argument("--resume", action="store_true", help="continue from the checkpoint, if any")
    parser.add_argument("--config", type=Path, help="yaml file with environment overrides")
    parser.add_argument("--out", type=Path, help="default: runs/<algo>_<mode>_seed<seed>")
    args = parser.parse_args()
    disable_power_throttling()
    keep_awake()
    out = args.out or ROOT / "runs" / f"{args.algo}_{args.mode}_seed{args.seed}"
    cfg = load_env_cfg(args.config) if args.config else EnvCfg()
    if args.no_shaping:
        cfg = apply_overrides(cfg, {"reward": {"k_phi": 0.0}})
    if args.shield or args.predictive_shield:
        cfg = apply_overrides(cfg, SHIELD_OVERRIDES)
    if args.predictive_shield:
        cfg = apply_overrides(cfg, PREDICTIVE_SHIELD_OVERRIDES)
    if args.prediction:
        cfg = apply_overrides(cfg, {"prediction": {"kind": args.prediction}})
    train(
        args.algo, args.mode, args.seed, args.steps, out, args.last_stage, cfg,
        curriculum=not args.no_curriculum, resume=args.resume, frames=args.frames,
        device=args.device,
    )
    print((out / "training.json").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
