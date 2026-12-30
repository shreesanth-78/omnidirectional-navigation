"""Evaluate all nine rows of the ablation with five seeds and run the sweeps.

Every job is stored on its own, so the same command continues after an interruption. The
tables are written to docs/results/phase_10 once all jobs are done.

Example: python scripts/evaluate_all.py --workers 4
"""

import argparse
import csv
import gzip
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from evaluate import METRICS, aggregate, evaluate, summarise, write_csv  # noqa: E402

from go2_nav.curriculum import ERRATIC_SWEEP  # noqa: E402
from go2_nav.power import disable_power_throttling, keep_awake  # noqa: E402

SEEDS = range(5)
# Row number: run name, folder of seeds 0 to 2, prediction used in the evaluation.
ROWS = {
    1: ("dqn", "phase_10", "trained"),
    2: ("diff", "phase_10", "trained"),
    3: ("full", "phase_03", "trained"),
    4: ("lstm", "phase_04", "trained"),
    5: ("shield", "phase_05", "trained"),
    6: ("cv", "phase_06", "trained"),
    7: ("nn", "phase_07", "trained"),
    8: ("nn", "phase_07", "oracle"),
    9: ("pshield", "phase_08", "trained"),
}
HELDOUT = ("heldout_erratic", "heldout_chaser")
# Suites and sensor conditions of the main table and of the sweeps.
CONDITIONS = (
    [(suite, "nominal") for suite in ("C4", *HELDOUT, "C1", "C2", "C3")]
    + [(suite, sensor) for sensor in ("delay_3", "blind_90") for suite in ("C4", *HELDOUT)]
    + [("C4", s) for s in ("noise_3", "noise_6", "noise_10", "blind_180", "blind_270", "delay_1", "delay_5")]
    + [(suite, "nominal") for suite in ERRATIC_SWEEP]
)


def run_folder(runs, row, seed):
    name, phase, _ = ROWS[row]
    return runs / (phase if seed < 3 else "phase_10") / f"{name}_seed{seed}"


def evaluate_job(run, part, row, suite, sensor, prediction, episodes):
    """Evaluate one policy under one condition and store the episodes."""
    rows = [{"row": row, **r} for r in evaluate(run, suite, episodes, sensor, prediction=prediction)]
    partial = part.with_suffix(".partial")
    write_csv(partial, rows)
    os.replace(partial, part)
    return part.stem


def read_part(path):
    text = ("run", "algo", "mode", "suite", "sensor", "shield", "prediction")
    with open(path, newline="", encoding="utf-8") as file:
        rows = [{k: v if k in text else float(v) for k, v in r.items()} for r in csv.DictReader(file)]
    for row in rows:
        for key in ("row", "train_seed", "eval_seed"):
            row[key] = int(row[key])
    return rows


def write_tables(groups, out):
    """Write all episodes, one line per run and one line per row of the ablation."""
    out.mkdir(parents=True, exist_ok=True)
    per_run, per_row = [], []
    fields = ("row", "train_seed", "suite", "sensor", "eval_seed", *METRICS, "latency_ms")
    with gzip.open(out / "episodes.csv.gz", "wt", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fields, extrasaction="ignore")
        writer.writeheader()
        for (row, _, _), parts in groups.items():
            runs = [read_part(part) for part in parts]
            for rows in runs:
                writer.writerows(rows)
                per_run.append({"row": row, **summarise(rows)})
            per_row.append({"row": row, **aggregate([r for rows in runs for r in rows])})
    write_csv(out / "summary.csv", per_run)
    write_csv(out / "by_variant.csv", per_row)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", type=Path, default=ROOT / "runs")
    parser.add_argument("--rows", nargs="+", type=int, choices=ROWS, default=list(ROWS))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--conditions", type=int, help="only the first conditions, for a quick test")
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--parts", type=Path, help="default: <runs>/phase_10_evaluation")
    parser.add_argument("--out", type=Path, default=ROOT / "docs" / "results" / "phase_10")
    args = parser.parse_args()
    keep_awake()
    parts = args.parts or args.runs / "phase_10_evaluation"
    parts.mkdir(parents=True, exist_ok=True)

    jobs, groups = [], {}
    for suite, sensor in CONDITIONS[: args.conditions]:
        for row in args.rows:
            for seed in args.seeds:
                part = parts / f"row{row}_seed{seed}_{suite}_{sensor}_{args.episodes}.csv"
                groups.setdefault((row, suite, sensor), []).append(part)
                if not part.exists():
                    run = run_folder(args.runs, row, seed)
                    jobs.append((run, part, row, suite, sensor, ROWS[row][2], args.episodes))
    print(f"{len(jobs)} jobs to do", flush=True)
    with ProcessPoolExecutor(args.workers, initializer=disable_power_throttling) as pool:
        futures = [pool.submit(evaluate_job, *job) for job in jobs]
        for i, future in enumerate(as_completed(futures), 1):
            print(f"{i}/{len(jobs)} {future.result()}", flush=True)
    write_tables(groups, args.out)


if __name__ == "__main__":
    main()
