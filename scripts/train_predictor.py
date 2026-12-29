"""Train the obstacle predictor on tracks of the training obstacles.

Trained policies drive through stages C2 to C4 with training seeds. The held-out obstacle
kinds are never used. The network predicts a correction to constant velocity and a
standard deviation for every horizon.
"""

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from go2_nav.config import EnvCfg, apply_overrides  # noqa: E402
from go2_nav.curriculum import EVAL_SEED_START, SUITES  # noqa: E402
from go2_nav.power import disable_power_throttling, keep_awake  # noqa: E402
from go2_nav.predictor import WEIGHTS, features, interpolate  # noqa: E402
from go2_nav.spaces import HORIZONS  # noqa: E402
from go2_nav.wrappers import make_env  # noqa: E402

FIRST_SEED = 600_000


def collect(run, suite, seeds):
    """Inputs and targets in the frame of each track, for all steps with a full future."""
    import torch
    from stable_baselines3 import PPO

    torch.set_num_threads(1)
    record = json.loads((Path(run) / "config.json").read_text(encoding="utf-8"))
    cfg = apply_overrides(EnvCfg(), record["env"])
    if cfg.prediction.kind != "cv":
        raise ValueError("The driving policy must use constant-velocity predictions")
    model = PPO.load(Path(run) / "model", device="cpu")
    env = make_env(record["mode"], cfg, SUITES[suite])
    base, dt = env.unwrapped, cfg.dt
    ahead = int(np.ceil(max(HORIZONS) / dt - 1e-9))
    inputs, targets = [], []
    for seed in seeds:
        assert seed < EVAL_SEED_START
        obs, _ = env.reset(seed=seed)
        truth, steps, done = [base.obstacles.pos.copy()], [], False
        while not done:
            t = env.tracker
            steps.append((*features(t), t.pos.copy(), t.vel.copy(), t.truth.copy()))
            obs, _, terminated, truncated, _ = env.step(model.predict(obs, deterministic=True)[0])
            truth.append(base.obstacles.pos.copy())
            done = terminated or truncated
        truth = np.array(truth)
        for i, (x, frame, pos, vel, index) in enumerate(steps[: max(len(truth) - ahead, 0)]):
            future = interpolate(np.arange(ahead + 1) * dt, truth[i : i + ahead + 1, index], HORIZONS)
            gap = future - pos - np.asarray(HORIZONS)[:, None, None] * vel
            cos, sin = frame.T
            along = cos * gap[..., 0] + sin * gap[..., 1]
            across = cos * gap[..., 1] - sin * gap[..., 0]
            inputs.append(x)
            targets.append(np.stack([along, across], axis=-1).transpose(1, 0, 2))
    return np.concatenate(inputs).astype(np.float32), np.concatenate(targets).astype(np.float32)


def fit(train, valid, epochs, seed, hidden=64):
    """Return the weights with the best validation error and the training history."""
    import torch
    from torch import nn

    torch.manual_seed(seed)
    torch.set_num_threads(4)
    x, y = (torch.from_numpy(a) for a in train)
    vx, vy = (torch.from_numpy(a) for a in valid)
    mean, scale = x.mean(0), x.std(0).clamp_min(1e-3)
    x, vx = (x - mean) / scale, (vx - mean) / scale
    n = len(HORIZONS)
    net = nn.Sequential(
        nn.Linear(x.shape[1], hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
        nn.Linear(hidden, 3 * n),
    )
    nn.init.zeros_(net[-1].weight)
    nn.init.zeros_(net[-1].bias)
    batch = 2048
    optimiser = torch.optim.Adam(net.parameters(), 1e-3)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, epochs * (len(x) // batch))
    best, history = (np.inf, None), []
    for epoch in range(epochs):
        order = torch.randperm(len(x))
        for i in range(len(x) // batch):
            pick = order[i * batch : (i + 1) * batch]
            out = net(x[pick])
            log_std = out[:, 2 * n :].clamp(-5, 2)
            square = ((out[:, : 2 * n].reshape(-1, n, 2) - y[pick]) ** 2).sum(-1)
            # Gaussian likelihood, weighted so that uncertain samples still teach the mean.
            loss = 0.5 * square * torch.exp(-2 * log_std) + 2 * log_std
            loss = (loss * torch.exp(log_std).detach()).mean()
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            schedule.step()
        with torch.no_grad():
            out = net(vx)
            error = torch.linalg.norm(out[:, : 2 * n].reshape(-1, n, 2) - vy, dim=-1).mean(0).numpy()
        history.append(error)
        if error.mean() < best[0]:
            layers = [net[i] for i in (0, 2, 4)]
            weights = {"mean": mean.numpy(), "scale": scale.numpy()}
            for i, layer in enumerate(layers):
                weights[f"w{i}"] = layer.weight.detach().numpy().copy()
                weights[f"b{i}"] = layer.bias.detach().numpy().copy()
            best = (error.mean(), weights)
    return best[1], np.array(history)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", nargs="+", type=Path, help="policies that drive the robot")
    parser.add_argument("--episodes", type=int, default=600, help="per stage")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--data", type=Path, default=ROOT / "runs" / "predictor_data.npz")
    parser.add_argument("--out", type=Path, default=WEIGHTS)
    args = parser.parse_args()
    disable_power_throttling()
    keep_awake()

    if not args.data.exists():
        jobs = []
        for s, suite in enumerate(("C2", "C3", "C4")):
            first = FIRST_SEED + 10_000 * s
            for part in np.array_split(np.arange(first, first + args.episodes), 10):
                jobs.append((args.runs[len(jobs) % len(args.runs)], suite, part.tolist()))
        with ProcessPoolExecutor(args.workers, initializer=disable_power_throttling) as pool:
            parts = list(pool.map(collect, *zip(*jobs)))
        # The last of the ten parts of every stage is kept for validation.
        sets = {"train": [p for i, p in enumerate(parts) if i % 10 != 9], "valid": parts[9::10]}
        args.data.parent.mkdir(parents=True, exist_ok=True)
        arrays = {
            f"{name}_{k}": np.concatenate([p[i] for p in chosen])
            for name, chosen in sets.items() for i, k in enumerate("xy")
        }
        np.savez(args.data, **arrays)
    data = np.load(args.data)
    train, valid = ((data[f"{n}_x"], data[f"{n}_y"]) for n in ("train", "valid"))
    weights, history = fit(train, valid, args.epochs, args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, **weights)
    straight = np.linalg.norm(valid[1], axis=-1).mean(axis=0)
    print("samples", len(train[0]), "for training,", len(valid[0]), "for validation")
    print("mean distance at", HORIZONS, "s")
    print("constant velocity", straight.round(4))
    print("network          ", history[history.mean(1).argmin()].round(4), "epoch", history.mean(1).argmin() + 1)


if __name__ == "__main__":
    main()
