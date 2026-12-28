"""Check the environment: speed, random-policy episodes and an episode plot."""

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from go2_nav.envs import Go2Nav2DEnv  # noqa: E402

SUITE_NAMES = ("C0", "C1", "C2", "C3", "C4", "heldout_chaser", "heldout_erratic")


def measure_speed(suite, seconds):
    """Steps per second of one environment, resets included."""
    env = Go2Nav2DEnv(stage=suite)
    env.action_space.seed(0)
    env.reset(seed=0)
    steps, start = 0, time.perf_counter()
    while time.perf_counter() - start < seconds:
        _, _, terminated, truncated, _ = env.step(env.action_space.sample())
        steps += 1
        if terminated or truncated:
            env.reset()
    return steps / (time.perf_counter() - start)


def run_random_episode(job):
    """Run one episode and return (suite, outcome, steps). Raises on bad values."""
    suite, seed = job
    env = Go2Nav2DEnv(stage=suite)
    env.action_space.seed(seed)
    obs, _ = env.reset(seed=seed)
    while True:
        if not env.observation_space.contains(obs) or not np.isfinite(obs).all():
            raise ValueError(f"Bad observation in {suite}, seed {seed}")
        obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
        values = [reward, *info["reward_terms"].values()]
        if not np.isfinite(values).all() or not np.isfinite(info["gt_obstacles"]).all():
            raise ValueError(f"Bad reward or state in {suite}, seed {seed}")
        if terminated or truncated:
            if not env.observation_space.contains(obs):
                raise ValueError(f"Bad final observation in {suite}, seed {seed}")
            outcome = next(k for k in ("success", "collision", "timeout") if info[k])
            return suite, outcome, info["episode_metrics"]["steps"]


def drive_to_goal(env):
    """Simple controller that heads for the goal and ignores obstacles."""
    x, y, yaw = *env.pos, env.yaw
    error = np.arctan2(env.goal[1] - y, env.goal[0] - x) - yaw
    turn = (error + np.pi) % (2 * np.pi) - np.pi
    return np.array([np.cos(error), np.sin(error), np.clip(turn, -1, 1)])


def plot_episode(suite, path):
    """Plot the first successful episode of the simple controller."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle

    from go2_nav.obstacles import KINDS

    env = Go2Nav2DEnv(stage=suite)
    for seed in range(200):
        env.reset(seed=seed)
        robot, tracks, done = [env.pos], [env.obstacles.pos], False
        while not done:
            _, _, terminated, truncated, info = env.step(drive_to_goal(env))
            robot.append(env.pos)
            tracks.append(env.obstacles.pos)
            done = terminated or truncated
        if info["success"]:
            break
    else:
        raise RuntimeError("No successful episode to plot")

    blue, orange, aqua = "#257de0", "#f47230", "#00b894"
    ink, muted = "#191919", "#666666"
    robot, tracks = np.array(robot), np.array(tracks)
    fig, ax = plt.subplots(figsize=(7, 7.4), dpi=150)
    for i in range(tracks.shape[1]):
        ax.plot(*tracks[:, i].T, color=orange, lw=2, alpha=0.45)
        ax.add_patch(Circle(tracks[-1, i], env.obstacles.radius[i], fc=orange, ec="white", lw=1.5))
        x, y = tracks[-1, i]
        offset = tracks[-1] - tracks[-1, i]
        crowded = ((np.abs(offset[:, 0]) < 1.5) & (offset[:, 1] > 0) & (offset[:, 1] < 1.2)).any()
        above = y < 5.0 and not crowded
        ax.annotate(
            KINDS[env.obstacles.kind[i]].replace("_", " "),
            (x, y + (1 if above else -1) * (env.obstacles.radius[i] + 0.08)),
            ha="center", va="bottom" if above else "top", fontsize=8, color=muted,
        )
    ax.add_patch(Circle(env.goal, env.cfg.goal_radius, fc=aqua, alpha=0.35, ec=aqua, lw=2))
    ax.plot(*robot.T, color=blue, lw=2)
    ax.add_patch(Circle(robot[-1], env.cfg.robot_radius, fc=blue, ec="white", lw=1.5))
    ax.plot(*robot[0], "o", ms=8, mfc="white", mec=blue, mew=2)
    ax.annotate("start", robot[0], (8, 8), textcoords="offset points", fontsize=9, color=ink)
    handles = [
        plt.Line2D([], [], color=blue, lw=2, marker="o", ms=8, label="robot path and end"),
        plt.Line2D([], [], color=orange, lw=2, marker="o", ms=8, label="obstacle path and end"),
        plt.Line2D([], [], color=aqua, lw=0, marker="o", ms=10, alpha=0.6, label="goal"),
    ]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=3,
              frameon=False, fontsize=9, labelcolor=muted)
    half = env.cfg.half_size
    ax.set(xlim=(-half, half), ylim=(-half, half), aspect="equal", xlabel="x (m)", ylabel="y (m)")
    ax.set_title(
        f"One episode in stage {suite}: goal reached in {info['episode_metrics']['time']:.1f} s\n"
        f"simple drive-to-goal controller, seed {seed}", loc="left", fontsize=11, color=ink,
    )
    ax.grid(color="#e6e6e6", lw=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(colors=muted, labelsize=8)
    for spine in ax.spines.values():
        spine.set_color(muted)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--speed-seconds", type=float, default=2.0)
    parser.add_argument("--plot", type=Path, default=ROOT / "docs/figures/phase_01_episode.png")
    args = parser.parse_args()

    print("Speed, one environment, one process")
    for suite in SUITE_NAMES:
        print(f"  {suite:16s} {measure_speed(suite, args.speed_seconds):7.0f} steps/s", flush=True)

    plot_episode("C3", args.plot)
    print(f"Saved {args.plot}")

    jobs = [(SUITE_NAMES[i % len(SUITE_NAMES)], i) for i in range(args.episodes)]
    with ProcessPoolExecutor(args.workers) as pool:
        results = list(pool.map(run_random_episode, jobs, chunksize=10))
    print(f"{len(results)} random-policy episodes, {sum(r[2] for r in results)} steps, no errors")
    for suite in SUITE_NAMES:
        outcomes = [r[1] for r in results if r[0] == suite]
        counts = {k: outcomes.count(k) for k in ("success", "collision", "timeout")}
        print(f"  {suite:16s} {counts}")


if __name__ == "__main__":
    main()
