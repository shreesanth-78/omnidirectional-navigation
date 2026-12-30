"""Draw the figures of the README from the result tables and a trained policy.

The tables are in docs/results. The episode and the sensor view need the trained runs of
Phase 7, which are not in git. The walking robot also needs scripts/fetch_go2.py. Example: python scripts/make_figures.py --only results
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402
from matplotlib.patches import Circle, FancyBboxPatch, Wedge  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from go2_nav.config import EnvCfg, apply_overrides  # noqa: E402
from go2_nav.curriculum import EVAL_SEED_START, SUITES  # noqa: E402
from go2_nav.spaces import HORIZONS, LIDAR, SECTOR_ANGLES  # noqa: E402
from go2_nav.wrappers import make_env  # noqa: E402

FIGURES = ROOT / "docs" / "figures"
RESULTS = ROOT / "docs" / "results"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
ROBOT = "#0f4a96"


def read_table(phase, name):
    with open(RESULTS / phase / f"{name}.csv", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def draw_architecture(path):
    fig, ax = plt.subplots(figsize=(15.8, 7.6), dpi=120)
    ax.set(xlim=(0, 15.8), ylim=(0, 7.6))
    ax.axis("off")
    fills = {"sense": "#cce3fd", "predict": "#ffe1d1", "decide": "#c9f1e8", "world": "#efefef"}
    edges = {"sense": BLUE, "predict": ORANGE, "decide": "#008f73", "world": MUTED}

    def box(x, y, w, h, title, text, group, dashed=False):
        ax.add_patch(
            FancyBboxPatch(
                (x, y), w, h, boxstyle="round,pad=0,rounding_size=0.12", fc=fills[group],
                ec=edges[group], lw=1.6, ls="--" if dashed else "-", zorder=2,
            )
        )
        ax.text(x + w / 2, y + h - 0.22, title, ha="center", va="top", fontsize=11.5,
                weight="bold", color=INK, zorder=3)
        ax.text(x + w / 2, y + h - 0.55, text, ha="center", va="top", fontsize=9.2, color=INK,
                linespacing=1.35, zorder=3)

    def arrow(points, label=None, at=None, dashed=False):
        points = np.array(points, dtype=float)
        style = dict(color=INK if not dashed else MUTED, lw=1.6, ls="--" if dashed else "-")
        ax.plot(*points[:-1].T, zorder=1, solid_capstyle="butt", **style)
        ax.annotate(
            "", points[-1], points[-2], zorder=1,
            arrowprops=dict(arrowstyle="-|>", shrinkA=0, shrinkB=0, mutation_scale=15, **style),
        )
        if label:
            ax.text(*at, label, fontsize=9, color=MUTED, ha="center", va="center", zorder=4,
                    bbox=dict(fc="white", ec="none", pad=1.5))

    box(0.2, 2.35, 2.1, 3.9, "World", "2D arena, 12 x 12 m\n\nup to 12 obstacles:\nstatic, avoiding,\nturning, stopping,\nchasing (test only)\n\nstep 0.1 s", "world")
    box(3.0, 5.15, 2.2, 1.1, "LiDAR", "36 sectors, 5 m\nnoise and dropout", "sense")
    box(3.0, 3.6, 1.6, 1.1, "Detections", "noise, misses,\nocclusion", "predict")
    box(5.0, 3.6, 1.5, 1.1, "Tracker", "Kalman filter\nper obstacle", "predict")
    box(6.9, 3.45, 1.85, 1.4, "Predictor", "constant velocity\nor small network\n0.25, 0.5, 1.0 s", "predict")
    box(3.0, 2.2, 2.2, 1.1, "Robot state", "goal, velocity,\nlast command", "sense")
    box(9.3, 2.35, 1.65, 3.9, "Observation", "153 values\n\nLiDAR 36\n\npredicted\n3 x 36\n\ngoal 3\nvelocity 3\ncommand 3", "sense")
    box(11.5, 3.45, 1.75, 1.4, "PPO policy", "neural network,\nchooses the speeds\nvx, vy, wz", "decide")
    box(13.8, 3.45, 1.85, 1.4, "Safety shield", "trims commands\ntoward close and\npredicted obstacles", "decide")
    box(11.5, 0.35, 4.15, 1.2, "Robot", "training: velocity model with lag and limits\ncheck: walking Go2 in MuJoCo", "world")
    box(5.0, 0.35, 3.75, 1.4, "Training only", "reward: goal, progress,\nclearance, smooth motion\ncurriculum C0 to C4, easy to hard", "world", dashed=True)

    arrow([(2.3, 5.7), (3.0, 5.7)])
    arrow([(2.3, 4.15), (3.0, 4.15)])
    arrow([(2.3, 2.75), (3.0, 2.75)])
    arrow([(4.6, 4.15), (5.0, 4.15)])
    arrow([(6.5, 4.15), (6.9, 4.15)])
    arrow([(8.75, 4.15), (9.3, 4.15)])
    arrow([(5.2, 5.7), (9.3, 5.7)])
    arrow([(5.2, 2.75), (9.3, 2.75)])
    arrow([(10.95, 4.15), (11.5, 4.15)])
    arrow([(13.25, 4.15), (13.8, 4.15)])
    arrow([(4.1, 6.25), (4.1, 6.85), (14.72, 6.85), (14.72, 4.85)],
          "measured distances for the shield", (9.4, 6.85))
    arrow([(7.82, 4.85), (7.82, 6.52), (14.2, 6.52), (14.2, 4.85)],
          "predicted positions and uncertainty", (12.4, 6.52))
    arrow([(14.72, 3.45), (14.72, 1.55)], "safe command", (14.72, 2.5))
    arrow([(11.5, 0.95), (10.4, 0.95), (10.4, 0.12), (1.25, 0.12), (1.25, 2.35)],
          "robot moves, obstacles react", (3.0, 0.12))
    arrow([(8.75, 1.4), (9.9, 1.4), (9.9, 1.95), (12.37, 1.95), (12.37, 3.45)], dashed=True)
    ax.text(0.2, 7.35, "How the system works, one loop every 0.1 s", fontsize=14, weight="bold",
            color=INK, va="center")
    fig.savefig(path, bbox_inches="tight", facecolor="white")


ROWS = (
    ("Omnidirectional PPO", "phase_03", "full", None),
    ("+ safety shield", "phase_05", "shield", None),
    ("+ constant-velocity prediction", "phase_06", "cv", None),
    ("+ learned prediction", "phase_07", "nn", "nn"),
    ("+ predictive shield", "phase_08", "pshield", "nn"),
    ("true future (oracle, test only)", "phase_07", "nn", "oracle"),
)
PANELS = (
    ("C4", "Dense traffic (C4)"),
    ("heldout_erratic", "Erratic obstacles\n(not in training)"),
    ("heldout_chaser", "Chasing obstacles\n(not in training)"),
)


def draw_results(path):
    """Success of every main row, bars with 95% intervals."""
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.9), dpi=130, sharey=True)
    for ax, (suite, title) in zip(axes, PANELS):
        for i, (_, phase, variant, prediction) in enumerate(ROWS):
            row = next(
                r for r in read_table(phase, "by_variant")
                if r["variant"] == variant and r["suite"] == suite
                and r.get("sensor", "nominal") == "nominal"
                and (phase != "phase_05" or r["shield"] == "on")
                and (phase != "phase_08" or r["shield"] == "predictive")
                and (prediction is None or r["prediction"] == prediction)
            )
            mean, low, high = (100 * float(row[f"success{k}"]) for k in ("", "_low", "_high"))
            reference = prediction == "oracle"
            ax.barh(i, mean, height=0.56, color="#b8b8b8" if reference else BLUE)
            ax.plot([low, high], [i, i], color=INK, lw=1.4)
            ax.text(max(high, mean) + 2, i, f"{mean:.0f}%", va="center", fontsize=10, color=INK)
        ax.set_title(title, loc="left", fontsize=11, color=INK)
        ax.set(xlim=(0, 112), xticks=[0, 25, 50, 75, 100], yticks=range(len(ROWS)))
        ax.set_yticklabels([r[0] for r in ROWS], fontsize=10, color=INK)
        ax.tick_params(length=0, labelcolor=MUTED, axis="x", labelsize=9)
        ax.grid(axis="x", color=GRID, lw=0.7)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "bottom"]].set_visible(False)
        ax.spines["left"].set_color(MUTED)
    axes[0].invert_yaxis()
    fig.supxlabel("Episodes that reach the goal (%), three training seeds, lines show 95% intervals",
                  fontsize=9.5, color=MUTED)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", facecolor="white")


def draw_prediction_error(path):
    names = (("static", "obstacle stands still", ORANGE), ("cv", "constant velocity", BLUE),
             ("nn", "learned predictor", AQUA))
    rows = [r for r in read_table("phase_07", "prediction_error")
            if r["suite"] == "C4" and r["group"] == "all"]
    fig, ax = plt.subplots(figsize=(7.4, 4), dpi=130)
    # The two lower lines end close together, so their labels are moved apart.
    shift = {"cv": 6, "nn": -6}
    for name, label, color in names:
        values = []
        for horizon in HORIZONS:
            picked = [r for r in rows if r["predictor"] == name and float(r["horizon"]) == horizon]
            weights = [int(r["predictions"]) for r in picked]
            values.append(np.average([float(r["fde"]) for r in picked], weights=weights))
        ax.plot(HORIZONS, values, color=color, lw=2, marker="o", ms=8, mec="white", mew=1.5)
        ax.annotate(f"{label}, {values[-1]:.2f} m", (HORIZONS[-1], values[-1]), (10, shift.get(name, 0)),
                    textcoords="offset points", va="center", fontsize=9.5, color=INK)
    ax.set(xlim=(0.2, 1.5), ylim=(0, None), xticks=HORIZONS)
    ax.set_xlabel("How far ahead (s)", color=MUTED)
    ax.set_ylabel("Mean position error (m)", color=MUTED)
    ax.set_title("Error of the predicted obstacle position on C4", loc="left", fontsize=11,
                 color=INK)
    ax.grid(axis="y", color=GRID, lw=0.7)
    ax.tick_params(colors=MUTED, length=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(MUTED)
    fig.savefig(path, bbox_inches="tight", facecolor="white")


def record_episode(run, suite, seed):
    """States of one episode driven by a trained policy."""
    from stable_baselines3 import PPO

    record = json.loads((run / "config.json").read_text(encoding="utf-8"))
    env = make_env(record["mode"], apply_overrides(EnvCfg(), record["env"]), SUITES[suite])
    model = PPO.load(run / "model", device="cpu")
    base = env.unwrapped
    obs, _ = env.reset(seed=seed)
    frames, done = [], False
    while True:
        frames.append(
            dict(
                pos=base.pos.copy(), yaw=base.yaw, obstacles=base.obstacles.pos.copy(),
                predicted=env.predicted.copy(), track_radius=env.tracker.radius.copy(),
                lidar=obs[LIDAR].copy() * base.cfg.lidar.r_max,
            )
        )
        if done:
            break
        obs, _, terminated, truncated, info = env.step(model.predict(obs, deterministic=True)[0])
        done = terminated or truncated
    return base, frames, info


def setup_arena(ax, base):
    half = base.cfg.half_size
    ax.set(xlim=(-half, half), ylim=(-half, half), aspect="equal", xticks=[], yticks=[])
    for spine in ax.spines.values():
        spine.set_color(MUTED)
        spine.set_linewidth(1.5)


def draw_scene(ax, base, frames, i, horizons=(2,)):
    frame = frames[i]
    ax.add_patch(Circle(base.goal, base.cfg.goal_radius, fc=AQUA, alpha=0.4, ec=AQUA, lw=2))
    for h in horizons:
        for centre, radius in zip(frame["predicted"][h], frame["track_radius"]):
            ax.add_patch(Circle(centre, max(radius, 0.05), fc="none", ec=ORANGE, lw=1.3, ls=":"))
    for centre, radius in zip(frame["obstacles"], base.obstacles.radius):
        ax.add_patch(Circle(centre, radius, fc=ORANGE, ec="white", lw=1))
    ax.plot(*np.array([f["pos"] for f in frames[: i + 1]]).T, color=BLUE, lw=2)
    ax.add_patch(Circle(frame["pos"], base.cfg.robot_radius, fc=ROBOT, ec="white", lw=1.2, zorder=3))
    tip = frame["pos"] + 0.32 * np.array([np.cos(frame["yaw"]), np.sin(frame["yaw"])])
    ax.plot(*np.array([frame["pos"], tip]).T, color="white", lw=2, zorder=4)


def scene_legend(ax, extra=()):
    def dot(**kwargs):
        return plt.Line2D([], [], lw=0, marker="o", ms=9, **kwargs)

    handles = [
        dot(color=ROBOT, label="robot"), dot(color=ORANGE, label="obstacle"),
        dot(mfc="none", mec=ORANGE, label="predicted, 1 s ahead"),
        dot(color=AQUA, alpha=0.6, label="goal"), *extra,
    ]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=len(handles),
              frameon=False, fontsize=8, labelcolor=MUTED, handletextpad=0.2, columnspacing=1.2)


def draw_episode(path, run, seed):
    """Animation of one episode in stage C4."""
    base, frames, info = record_episode(run, "C4", seed)
    outcome = next(k for k in ("success", "collision", "timeout") if info[k])
    print(f"episode with seed {seed}: {outcome}, {len(frames) - 1} steps")
    fig, ax = plt.subplots(figsize=(5.6, 6.1), dpi=80)
    order = [*range(len(frames)), *[len(frames) - 1] * 12]

    def update(i):
        ax.clear()
        setup_arena(ax, base)
        draw_scene(ax, base, frames, i)
        scene_legend(ax)
        ax.set_title(f"Trained policy in dense traffic, {i * base.cfg.dt:.1f} s", loc="left",
                     fontsize=10, color=INK)

    fig.tight_layout()
    FuncAnimation(fig, update, frames=order).save(path, writer=PillowWriter(fps=10))


def draw_sensors(path, run, seed, step):
    """What the robot measures and predicts at one moment."""
    base, frames, _ = record_episode(run, "C4", seed)
    frame = frames[min(step, len(frames) - 1)]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 6.1), dpi=110)
    for ax in axes:
        setup_arena(ax, base)
    for angle, reach in zip(np.rad2deg(SECTOR_ANGLES + frame["yaw"]), frame["lidar"]):
        axes[0].add_patch(
            Wedge(frame["pos"], reach, angle - 5, angle + 5, fc="#cce3fd", ec="white", lw=0.8)
        )
    draw_scene(axes[0], base, frames, min(step, len(frames) - 1), horizons=())
    draw_scene(axes[1], base, frames, min(step, len(frames) - 1), horizons=(0, 1, 2))
    axes[0].set_title("Measured: distance in 36 directions, up to 5 m", loc="left", fontsize=11,
                      color=INK)
    axes[1].set_title("Predicted: tracked obstacles 0.25, 0.5 and 1 s ahead", loc="left",
                      fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", facecolor="white")


def draw_walking(path, run, seed):
    """Animation of the walking Go2 in MuJoCo. Cylinders are obstacles, the disc is the goal."""
    import mujoco
    from PIL import Image
    from stable_baselines3 import PPO

    from go2_nav.envs.go2_nav_walking import Go2NavWalkingEnv

    record = json.loads((run / "config.json").read_text(encoding="utf-8"))
    cfg = apply_overrides(EnvCfg(), record["env"])
    env = make_env(record["mode"], cfg, SUITES["C4"], base=Go2NavWalkingEnv)
    model = PPO.load(run / "model", device="cpu")
    base = env.unwrapped
    base.robot.model.vis.headlight.ambient[:] = 0.45
    base.robot.model.vis.headlight.diffuse[:] = 0.35
    base.robot.model.light_type[:] = mujoco.mjtLightType.mjLIGHT_DIRECTIONAL
    base.robot.model.light_diffuse[:] = 0.4
    renderer = mujoco.Renderer(base.robot.model, 340, 480)
    camera = mujoco.MjvCamera()
    camera.distance, camera.elevation = 4.0, -35.0
    obs, _ = env.reset(seed=seed)
    # Look along the way to the goal.
    camera.azimuth = float(np.rad2deg(np.arctan2(*(base.goal - base.pos)[::-1])))
    camera.lookat[:] = [*base.pos, 0.2]
    images, done = [], False

    def cylinder(pos, radius, height, color):
        scene = renderer.scene
        mujoco.mjv_initGeom(
            scene.geoms[scene.ngeom], mujoco.mjtGeom.mjGEOM_CYLINDER,
            np.array([radius, height / 2, 0.0]), np.array([*pos, height / 2]),
            np.eye(3).ravel(), np.array(color, dtype=np.float32),
        )
        scene.ngeom += 1

    while not done:
        obs, _, terminated, truncated, info = env.step(model.predict(obs, deterministic=True)[0])
        done = terminated or truncated
        camera.lookat[:2] += 0.2 * (base.pos - camera.lookat[:2])
        renderer.update_scene(base.robot.data, camera)
        cylinder(base.goal, base.cfg.goal_radius, 0.01, (0.0, 0.72, 0.58, 1.0))
        for pos, radius in zip(base.obstacles.pos, base.obstacles.radius):
            cylinder(pos, radius, 0.9, (0.96, 0.45, 0.19, 1.0))
        images.append(Image.fromarray(renderer.render()).quantize(48))
    outcome = next(k for k in ("success", "collision", "timeout") if info[k])
    print(f"walking episode with seed {seed}: {outcome}, {len(images)} steps")
    images += [images[-1]] * 10
    images[0].save(path, save_all=True, append_images=images[1:], duration=100, loop=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    names = ("architecture", "results", "prediction_error", "episode", "sensors", "walking")
    parser.add_argument("--only", nargs="+", choices=names, default=names)
    parser.add_argument("--run", type=Path, default=ROOT / "runs" / "phase_07" / "nn_seed0")
    parser.add_argument("--seed", type=int, default=EVAL_SEED_START, help="episode to draw")
    parser.add_argument("--step", type=int, default=20, help="moment of the sensor view")
    args = parser.parse_args()
    FIGURES.mkdir(parents=True, exist_ok=True)
    if "architecture" in args.only:
        draw_architecture(FIGURES / "architecture.png")
    if "results" in args.only:
        draw_results(FIGURES / "results.png")
    if "prediction_error" in args.only:
        draw_prediction_error(FIGURES / "prediction_error.png")
    if "episode" in args.only:
        draw_episode(FIGURES / "episode.gif", args.run, args.seed)
    if "sensors" in args.only:
        draw_sensors(FIGURES / "sensors.png", args.run, args.seed, args.step)
    if "walking" in args.only:
        draw_walking(FIGURES / "walking.gif", args.run, args.seed)


if __name__ == "__main__":
    main()
