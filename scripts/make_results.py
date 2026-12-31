"""Make the final tables and plots from the evaluation of all nine rows.

Reads docs/results/phase_10, written by scripts/evaluate_all.py. Writes tables.md and
comparisons.csv there and the plots results.png and sweeps.png to docs/figures.

Example: python scripts/make_results.py
"""

import argparse
import csv
import gzip
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "docs" / "results" / "phase_10"
FIGURES = ROOT / "docs" / "figures"
BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00b894", "#8c8c8c"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
NAMES = {
    1: "DQN, five fixed commands", 2: "PPO without sideways motion", 3: "Omnidirectional PPO",
    4: "+ LSTM memory", 5: "+ safety shield", 6: "+ constant-velocity prediction",
    7: "+ learned prediction", 8: "true future (oracle, test only)", 9: "+ predictive shield",
}
PANELS = (
    ("C4", "Dense traffic (C4)"),
    ("heldout_erratic", "Erratic obstacles\n(not in training)"),
    ("heldout_chaser", "Chasing obstacles\n(not in training)"),
)
MAIN = ("C1", "C2", "C3", "C4", "heldout_erratic", "heldout_chaser")
# Title, axis label, and the value, suite and sensor condition of every point.
SWEEPS = {
    "noise": ("Sensor noise", "times the normal noise", (
        (1, "C4", "nominal"), (3, "C4", "noise_3"), (6, "C4", "noise_6"), (10, "C4", "noise_10"))),
    "blind": ("Blind area at the back", "degrees", (
        (0, "C4", "nominal"), (90, "C4", "blind_90"), (180, "C4", "blind_180"), (270, "C4", "blind_270"))),
    "delay": ("Sensor delay", "seconds", (
        (0.0, "C4", "nominal"), (0.1, "C4", "delay_1"), (0.3, "C4", "delay_3"), (0.5, "C4", "delay_5"))),
    "erratic": ("Erratic obstacles", "random turns per second", tuple(
        (rate, f"erratic_{rate:g}", "nominal") for rate in (0.0, 0.25, 0.5, 1.0, 2.0))),
}
# Pairs of rows, the second one is subtracted. Rows 7 and 8 share the same policies.
PAIRS = ((2, 1), (3, 2), (4, 3), (5, 3), (6, 5), (7, 5), (7, 6), (8, 7), (9, 7))
SAME_POLICIES = {(8, 7)}
COMPARED = ("success", "collision")


def load(folder):
    with open(folder / "by_variant.csv", newline="", encoding="utf-8") as file:
        means = {(int(r["row"]), r["suite"], r["sensor"]): r for r in csv.DictReader(file)}
    episodes = {}
    with gzip.open(folder / "episodes.csv.gz", "rt", newline="", encoding="utf-8") as file:
        for r in csv.DictReader(file):
            runs = episodes.setdefault((int(r["row"]), r["suite"], r["sensor"]), {})
            runs.setdefault(int(r["train_seed"]), []).append(
                (int(r["eval_seed"]), *(float(r[k]) for k in COMPARED))
            )
    # One array per condition: training seed, episode in a fixed order, metric.
    return means, {
        key: np.array([sorted(runs[s]) for s in sorted(runs)])[:, :, 1:] for key, runs in episodes.items()
    }


def difference(a, b, same_policies=False, samples=2000):
    """Mean difference with a 95% interval that resamples training seeds and episodes.

    Both versions use the same resampled episodes. Training seeds are paired only if the two
    versions are the same policies.
    """
    rng = np.random.default_rng(0)
    n_seeds, n_episodes = a.shape[:2]
    draws = np.empty((samples, a.shape[2]))
    for i in range(samples):
        first = rng.integers(n_seeds, size=n_seeds)[:, None]
        second = first if same_policies else rng.integers(n_seeds, size=n_seeds)[:, None]
        episode = rng.integers(n_episodes, size=(n_seeds, n_episodes))
        draws[i] = (a[first, episode] - b[second, episode]).mean((0, 1))
    low, high = np.percentile(draws, [2.5, 97.5], axis=0)
    return (a - b).mean((0, 1)), low, high


def compare(episodes):
    rows = []
    for new, old in PAIRS:
        for suite, sensor in sorted({key[1:] for key in episodes}):
            a, b = episodes[new, suite, sensor], episodes[old, suite, sensor]
            result = difference(a, b, (new, old) in SAME_POLICIES)
            row = {"row": new, "minus_row": old, "suite": suite, "sensor": sensor}
            for j, metric in enumerate(COMPARED):
                mean, low, high = (float(part[j]) for part in result)
                row |= {metric: round(mean, 4), f"{metric}_low": round(low, 4), f"{metric}_high": round(high, 4)}
                row[f"{metric}_clear"] = int(low > 0 or high < 0)
            rows.append(row)
    return rows


def percent(row, metric="success"):
    mean, low, high = (100 * float(row[f"{metric}{end}"]) for end in ("", "_low", "_high"))
    return f"{mean:.1f} ({low:.1f} to {high:.1f})"


def table(head, lines):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
                     + ["| " + " | ".join(map(str, line)) + " |" for line in lines]) + "\n"


def write_tables(path, means, comparisons):
    seeds = {int(r["seeds"]) for r in means.values()}
    text = [
        "# Tables of Phase 10\n",
        "Made by `scripts/make_results.py`, do not edit. Percent of episodes with a 95% interval "
        f"that resamples training seeds and episodes. Training seeds per row: {min(seeds)}.\n",
    ]
    for metric, title in (("success", "Success"), ("collision", "Collisions")):
        text += [f"## {title}, normal sensors\n", table(
            ("Row", "Version", *MAIN),
            [(i, NAMES[i], *(percent(means[i, s, "nominal"], metric) for s in MAIN)) for i in NAMES],
        )]
    for sensor in ("delay_3", "blind_90"):
        text += [f"## Success, sensors {sensor}\n", table(
            ("Row", "Version", *(s for s, _ in PANELS)),
            [(i, NAMES[i], *(percent(means[i, s, sensor]) for s, _ in PANELS)) for i in NAMES],
        )]
    for title, unit, points in SWEEPS.values():
        text += [f"## Sweep: {title.lower()} ({unit}), success\n", table(
            ("Row", "Version", *(f"{p[0]:g}" for p in points)),
            [(i, NAMES[i], *(percent(means[(i, *p[1:])]) for p in points)) for i in NAMES],
        )]
    text += ["## Behaviour on C4, normal sensors\n", table(
        ("Row", "Version", "Time (s)", "Path (m)", "Clearance (m)", "Worst 10% (m)", "Corrected steps (%)", "Timeouts (%)", "Hidden collisions (%)"),
        [(i, NAMES[i], *(f"{f * float(means[i, 'C4', 'nominal'][k]):.{d}f}" for k, f, d in (
            ("time", 1, 1), ("path_len", 1, 1), ("min_clearance", 1, 2), ("worst10_clearance", 1, 3),
            ("shield_rate", 100, 1), ("timeout", 100, 1), ("hidden_collision", 100, 1)))) for i in NAMES],
    )]
    text += ["## Differences in success (points)\n", "Bold: the interval does not include 0.\n"]
    head = [(s, "nominal") for s, _ in PANELS] + [(s, "delay_3") for s, _ in PANELS]
    found = {(r["row"], r["minus_row"], r["suite"], r["sensor"]): r for r in comparisons}

    def cell(r):
        value = f"{100 * r['success']:+.1f} ({100 * r['success_low']:+.1f} to {100 * r['success_high']:+.1f})"
        return f"**{value}**" if r["success_clear"] else value

    text.append(table(("Rows", *(f"{s}, {c}" for s, c in head)),
                      [(f"{a} minus {b}", *(cell(found[a, b, s, c]) for s, c in head)) for a, b in PAIRS]))
    path.write_text("\n".join(text), encoding="utf-8", newline="\n")


def style(ax):
    ax.set_axisbelow(True)
    ax.tick_params(length=0, labelcolor=MUTED, labelsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(MUTED)


def draw_results(path, means):
    """Success of every row, bars with 95% intervals."""
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.9), dpi=130, sharey=True)
    for ax, (suite, title) in zip(axes, PANELS):
        for i, row in enumerate(NAMES):
            r = means[row, suite, "nominal"]
            mean, low, high = (100 * float(r[f"success{k}"]) for k in ("", "_low", "_high"))
            ax.barh(i, mean, height=0.56, color="#b8b8b8" if row in (1, 2, 8) else BLUE)
            ax.plot([low, high], [i, i], color=INK, lw=1.4)
            ax.text(max(high, mean) + 2, i, f"{mean:.0f}%", va="center", fontsize=10, color=INK)
        ax.set_title(title, loc="left", fontsize=11, color=INK)
        style(ax)
        ax.set(xlim=(0, 112), xticks=[0, 25, 50, 75, 100], yticks=range(len(NAMES)))
        ax.set_yticklabels(NAMES.values(), fontsize=10, color=INK)
        ax.grid(axis="x", color=GRID, lw=0.7)
        ax.spines["bottom"].set_visible(False)
    axes[0].invert_yaxis()
    fig.supxlabel("Episodes that reach the goal (%), five training seeds, lines show 95% intervals. "
                  "Grey: baselines and oracle", fontsize=9.5, color=MUTED)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def draw_sweeps(path, means):
    """Success against each disturbance for four rows."""
    lines = {3: (GREY, "s"), 5: (ORANGE, "^"), 7: (BLUE, "o"), 9: (AQUA, "D")}
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.9), dpi=130, sharey=True)
    for ax, (title, unit, points) in zip(axes, SWEEPS.values()):
        x = [p[0] for p in points]
        width = 0.012 * (x[-1] - x[0])
        for k, (row, (color, marker)) in enumerate(lines.items()):
            picked = [means[(row, *p[1:])] for p in points]
            y, low, high = ([100 * float(r[f"success{e}"]) for r in picked] for e in ("", "_low", "_high"))
            at = [v + (k - 1.5) * width for v in x]
            ax.vlines(at, low, high, color=color, lw=1.2, alpha=0.6)
            ax.plot(at, y, color=color, lw=2, marker=marker, ms=7, mec="white", mew=1.2, label=NAMES[row])
        ax.set_title(title, loc="left", fontsize=11, color=INK)
        ax.set_xlabel(unit, color=MUTED, fontsize=9.5)
        ax.set(xticks=x, ylim=(45, 101))
        ax.set_xticklabels([f"{v:g}" for v in x])
        style(ax)
        ax.grid(axis="y", color=GRID, lw=0.7)
    axes[0].set_ylabel("Episodes that reach the goal (%)", color=MUTED, fontsize=9.5)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, fontsize=10, bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tables", type=Path, default=TABLES)
    parser.add_argument("--figures", type=Path, default=FIGURES)
    args = parser.parse_args()
    means, episodes = load(args.tables)
    comparisons = compare(episodes)
    with open(args.tables / "comparisons.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, comparisons[0].keys())
        writer.writeheader()
        writer.writerows(comparisons)
    write_tables(args.tables / "tables.md", means, comparisons)
    args.figures.mkdir(parents=True, exist_ok=True)
    draw_results(args.figures / "results.png", means)
    draw_sweeps(args.figures / "sweeps.png", means)


if __name__ == "__main__":
    main()
