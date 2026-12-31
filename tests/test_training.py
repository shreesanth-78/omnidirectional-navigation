import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from sb3_contrib.common.recurrent.policies import RecurrentActorCriticPolicy

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from evaluate import METRICS, aggregate, bootstrap_ci, evaluate, summarise, write_csv  # noqa: E402
from train import train  # noqa: E402

from go2_nav.config import SHIELD_OVERRIDES, EnvCfg, apply_overrides  # noqa: E402
from go2_nav.curriculum import EVAL_SEED_START, curriculum_up_to  # noqa: E402
from go2_nav.policies import FastLstmPolicy  # noqa: E402
from go2_nav.power import disable_power_throttling  # noqa: E402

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


@pytest.mark.parametrize(
    "algo, frames, device, overrides",
    [
        ("ppo", 1, "cpu", {}), ("dqn", 1, "cpu", {}), ("ppo", 3, "cpu", {}), ("recurrent_ppo", 1, "cpu", {}),
        ("ppo", 1, "cpu", {**SHIELD_OVERRIDES, "prediction": {"kind": "cv"}}),
        (
            "ppo", 1, "cpu",
            {**SHIELD_OVERRIDES, "prediction": {"kind": "nn"},
             "shield": {"enabled": True, "predictive": True}},
        ),
        pytest.param(
            "recurrent_ppo", 1, "cuda", {},
            marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU"),
        ),
    ],
)
def test_resumed_run_equals_uninterrupted_run(tmp_path, weights_file, algo, frames, device, overrides):
    cfg = apply_overrides(EnvCfg(), overrides)

    def run(name, **kwargs):
        return train(
            algo, "discrete" if algo == "dqn" else "omni", 5, 4096, tmp_path / name, "C4", cfg,
            hyperparameters=SHORT["dqn" if algo == "dqn" else "ppo"],
            checkpoint_every=2500, frames=frames, device=device, **kwargs,
        )

    whole = run("whole")
    run("cut")
    for name in ("model.zip", "training.json"):
        (tmp_path / "cut" / name).unlink()
    resumed = run("cut", resume=True)
    summary = json.loads((tmp_path / "cut" / "training.json").read_text())
    assert 0 < summary["resumed_from_step"] < 4096
    assert resumed.num_timesteps == whole.num_timesteps
    for a, b in zip(whole.policy.parameters(), resumed.policy.parameters()):
        assert (a == b).all()
    logs = [(tmp_path / name / "episodes.csv").read_text() for name in ("whole", "cut")]
    assert logs[0] == logs[1]
    with pytest.raises(ValueError):
        run("cut", resume=True, curriculum=False)
    for sensor in ("nominal", "blind_90", "delay_3"):
        rows = [evaluate(tmp_path / name, "C1", 2, sensor) for name in ("whole", "cut")]
        assert [r["return"] for r in rows[0]] == [r["return"] for r in rows[1]]


def test_fast_lstm_pass_matches_library():
    torch.manual_seed(0)
    lstm = torch.nn.LSTM(6, 8)
    features = torch.randn(5 * 20, 6)
    for inner_start in (False, True):
        starts = torch.zeros(5, 20)
        starts[[0, 2, 3], 0] = 1.0
        starts[1, 7] = float(inner_start)
        states = (torch.randn(1, 5, 8), torch.randn(1, 5, 8))
        slow = RecurrentActorCriticPolicy._process_sequence(features, states, starts.flatten(), lstm)
        fast = FastLstmPolicy._process_sequence(features, states, starts.flatten(), lstm)
        for a, b in zip((slow[0], *slow[1]), (fast[0], *fast[1])):
            torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-5)


def test_power_throttling_is_disabled_on_windows():
    assert disable_power_throttling() == (sys.platform == "win32")


def test_ablation_switches(tmp_path):
    cfg = apply_overrides(EnvCfg(), {"reward": {"k_phi": 0.0}})
    train("ppo", "omni", 0, 1024, tmp_path, "C4", cfg, SHORT["ppo"], curriculum=False)
    record = json.loads((tmp_path / "config.json").read_text())
    assert record["shaping"] is False and record["curriculum"] is False
    stages = {row["stage"] for row in csv.DictReader(open(tmp_path / "episodes.csv"))}
    assert stages <= {"C4"}


def test_training_seed_cannot_be_an_evaluation_seed(tmp_path):
    with pytest.raises(ValueError):
        train("ppo", "diff", EVAL_SEED_START, 10, tmp_path)


def test_bootstrap_interval_contains_mean():
    values = np.random.default_rng(0).random(200)
    low, high = bootstrap_ci(values)
    assert low < values.mean() < high and high - low < 0.12


def test_aggregate_averages_over_seeds():
    rng = np.random.default_rng(0)
    rows = [
        {
            "run": f"full_seed{seed}", "algo": "ppo", "mode": "omni", "suite": "C4",
            "sensor": "nominal", "shield": "off", "prediction": "none", "train_seed": seed, "latency_ms": 1.0,
            **{k: float(rng.random() < rate) for k in METRICS},
        }
        for seed, rate in enumerate((0.2, 0.5, 0.8))
        for _ in range(100)
    ]
    out = aggregate(rows, samples=300)
    assert out["variant"] == "full" and out["seeds"] == 3
    assert out["success"] == pytest.approx(np.mean([row["success"] for row in rows]))
    assert out["success_low"] < 0.4 and out["success_high"] > 0.6
    assert out["success_seed_min"] < 0.35 and out["success_seed_max"] > 0.65


def test_last_stage_has_no_gate():
    stages, gates = curriculum_up_to("C2")
    assert [s.name for s in stages] == ["C0", "C1", "C2"]
    assert gates[-1].max_steps is None and gates[0].max_steps == 300_000
