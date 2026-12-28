import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from evaluate import bootstrap_ci, evaluate, summarise, write_csv  # noqa: E402
from train import train  # noqa: E402

from go2_nav.curriculum import EVAL_SEED_START, curriculum_up_to  # noqa: E402

SHORT = {
    "dqn": dict(learning_starts=200, batch_size=32),
    "ppo": dict(n_steps=64, batch_size=64, n_epochs=2),
}


@pytest.mark.parametrize("algo, mode", [("dqn", "discrete"), ("ppo", "diff")])
def test_training_and_evaluation_are_reproducible(tmp_path, algo, mode):
    models, tables = [], []
    for name in ("a", "b"):
        run = tmp_path / name
        models.append(train(algo, mode, 3, 1024, run, "C0", hyperparameters=SHORT[algo]))
        rows = evaluate(run, "C1", 4)
        tables.append([{k: v for k, v in r.items() if k not in ("run", "latency_ms")} for r in rows])
    for a, b in zip(models[0].policy.parameters(), models[1].policy.parameters()):
        assert (a == b).all()
    assert tables[0] == tables[1]
    assert [r["eval_seed"] for r in tables[0]] == [EVAL_SEED_START + i for i in range(4)]

    record = json.loads((run / "config.json").read_text())
    assert record["seed"] == 3 and len(record["git"]["commit"]) == 40
    assert record["hyperparameters"]["gamma"] == record["env"]["reward"]["gamma"]

    write_csv(tmp_path / "summary.csv", [summarise(rows)])
    row = next(csv.DictReader(open(tmp_path / "summary.csv")))
    total = sum(float(row[k]) for k in ("success", "collision", "timeout"))
    assert total == pytest.approx(1.0, abs=1e-3)


def test_training_seed_cannot_be_an_evaluation_seed(tmp_path):
    with pytest.raises(ValueError):
        train("ppo", "diff", EVAL_SEED_START, 10, tmp_path)


def test_bootstrap_interval_contains_mean():
    values = np.random.default_rng(0).random(200)
    low, high = bootstrap_ci(values)
    assert low < values.mean() < high and high - low < 0.12


def test_last_stage_has_no_gate():
    stages, gates = curriculum_up_to("C2")
    assert [s.name for s in stages] == ["C0", "C1", "C2"]
    assert gates[-1].max_steps is None and gates[0].max_steps == 300_000
