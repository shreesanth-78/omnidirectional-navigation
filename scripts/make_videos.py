"""Make the demo videos that show several versions in the same test episode.

Every version starts in the same scene with the same obstacles. The episodes were picked from
the tables to show strengths and weaknesses, so they say nothing about how often
something happens. For that see docs/results/phase_10/tables.md.

Example: python scripts/make_videos.py --only comparison
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import matplotlib.pyplot as plt  # noqa: E402
from evaluate import SENSORS  # noqa: E402
from evaluate_all import run_folder  # noqa: E402
from make_figures import INK, MUTED, draw_scene, record_episode, scene_legend, setup_arena  # noqa: E402
from make_results import NAMES  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402

VIDEOS = ROOT / "docs" / "videos"
# Title, suite, sensor condition, episode seed and rows of the ablation.
SCENES = {
    "comparison": ("Dense traffic, normal sensors", "C4", "nominal", 1_000_035, (2, 3, 9)),
    "delay": ("Dense traffic, sensors 0.3 s late", "C4", "delay_3", 1_000_144, (5, 7, 9)),
    "chasers": ("Chasing obstacles, still unsolved", "heldout_chaser", "nominal", 1_000_017, (5, 7, 9)),
}
OUTCOMES = {"success": "goal reached", "collision": "collision", "timeout": "out of time"}


def make_video(path, runs, title, suite, sensor, seed, rows):
    episodes = [record_episode(run_folder(runs, row, 0), suite, seed, SENSORS[sensor]) for row in rows]
    results = [next(text for key, text in OUTCOMES.items() if info[key]) for *_, info in episodes]
    print(f"{path.name}: " + ", ".join(f"row {row} {text}" for row, text in zip(rows, results)))
    length = max(len(frames) for _, frames, _ in episodes)
    fig, axes = plt.subplots(1, len(rows), figsize=(12, 4.9), dpi=80)
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.09, top=0.83, wspace=0.03)

    def update(i):
        for ax, row, (base, frames, _), result in zip(axes, rows, episodes, results):
            ax.clear()
            setup_arena(ax, base)
            step = min(i, len(frames) - 1)
            draw_scene(ax, base, frames, step)
            state = f"{result} after {step * base.cfg.dt:.1f} s" if step == len(frames) - 1 else "driving"
            name = NAMES[row].lstrip("+ ")
            ax.set_title(f"{name[0].upper()}{name[1:]}: {state}",
                         loc="left", fontsize=10, color=INK)
        scene_legend(axes[len(rows) // 2])
        fig.suptitle(f"{title}, {i * episodes[0][0].cfg.dt:.1f} s", x=0.01, ha="left", fontsize=13, color=MUTED)

    order = [*range(length), *[length - 1] * 20]
    path.parent.mkdir(parents=True, exist_ok=True)
    FuncAnimation(fig, update, frames=order).save(path, writer=PillowWriter(fps=10))
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", nargs="+", choices=SCENES, default=list(SCENES))
    parser.add_argument("--runs", type=Path, default=ROOT / "runs")
    parser.add_argument("--out", type=Path, default=VIDEOS)
    args = parser.parse_args()
    for name in args.only:
        make_video(args.out / f"{name}.gif", args.runs, *SCENES[name])


if __name__ == "__main__":
    main()
