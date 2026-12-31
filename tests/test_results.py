import csv
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import evaluate_all  # noqa: E402
import make_results  # noqa: E402
import package_models  # noqa: E402
import run_ablation  # noqa: E402
from evaluate import SENSORS  # noqa: E402

from go2_nav.config import EnvCfg, apply_overrides  # noqa: E402
from go2_nav.curriculum import SUITES  # noqa: E402


def test_every_row_has_five_seeds_after_phase_10():
    new = {(v, s) for v in run_ablation.PHASES["phase_10"] for s in run_ablation.default_seeds("phase_10", v)}
    assert len(new) == 22
    for name, phase, _ in evaluate_all.ROWS.values():
        old = set() if phase == "phase_10" else {(name, s) for s in run_ablation.default_seeds(phase, name)}
        assert {s for v, s in new | old if v == name} == set(evaluate_all.SEEDS)
    folder = evaluate_all.run_folder(Path("runs"), 8, 2)
    assert folder == Path("runs/phase_07/nn_seed2")
    assert evaluate_all.run_folder(Path("runs"), 8, 3) == Path("runs/phase_10/nn_seed3")


def test_sweep_conditions_exist_and_normal_noise_is_the_default():
    assert len(set(evaluate_all.CONDITIONS)) == len(evaluate_all.CONDITIONS)
    for suite, sensor in evaluate_all.CONDITIONS:
        assert suite in SUITES
        apply_overrides(EnvCfg(), SENSORS[sensor])
    points = {p[1:] for _, _, sweep in make_results.SWEEPS.values() for p in sweep}
    assert points <= set(evaluate_all.CONDITIONS)
    cfg, noisy = EnvCfg(), apply_overrides(EnvCfg(), SENSORS["noise_3"])
    assert noisy.lidar.sigma_abs == pytest.approx(3 * cfg.lidar.sigma_abs)
    assert noisy.lidar.sigma_rel == pytest.approx(3 * cfg.lidar.sigma_rel)
    assert noisy.prediction.pos_noise == pytest.approx(3 * cfg.prediction.pos_noise)


def test_difference_of_equal_and_of_shifted_results():
    a = (np.random.default_rng(0).random((5, 100, 2)) < 0.6).astype(float)
    mean, low, high = make_results.difference(a, a, same_policies=True, samples=200)
    assert not mean.any() and not low.any() and not high.any()
    mean, low, high = make_results.difference(a + 0.5, a, samples=200)
    assert mean == pytest.approx([0.5, 0.5])
    assert (low < mean).all() and (mean < high).all() and (low > 0).all()


def test_published_tables_are_complete():
    with open(make_results.TABLES / "by_variant.csv", newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    found = {(int(r["row"]), r["suite"], r["sensor"]) for r in rows}
    assert found == {(row, *c) for row in evaluate_all.ROWS for c in evaluate_all.CONDITIONS}
    assert {(r["seeds"]) for r in rows} == {"5"}


def test_model_archive_keeps_the_project_folders(tmp_path):
    for row in evaluate_all.ROWS:
        for seed in evaluate_all.SEEDS:
            folder = evaluate_all.run_folder(tmp_path / "runs", row, seed)
            folder.mkdir(parents=True, exist_ok=True)
            for name in package_models.FILES:
                (folder / name).write_text(f"{folder.name} {name}")
    (tmp_path / "predictor.npz").write_text("weights")
    out = tmp_path / "models.zip"
    package_models.package(tmp_path / "runs", tmp_path / "predictor.npz", out)
    with zipfile.ZipFile(out) as archive:
        names = set(archive.namelist())
        assert archive.read("runs/phase_10/nn_seed4/model.zip") == b"nn_seed4 model.zip"
    # Eight trained rows with five seeds each. Row 8 uses the policies of row 7.
    assert len(names) == 40 * len(package_models.FILES) + 1
    assert "checkpoints/predictor.npz" in names and "runs/phase_03/full_seed0/config.json" in names
