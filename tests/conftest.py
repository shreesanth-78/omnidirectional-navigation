"""Shared test helpers."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from go2_nav import predictor  # noqa: E402
from go2_nav.power import disable_power_throttling  # noqa: E402
from go2_nav.spaces import HORIZONS  # noqa: E402
from go2_nav.tracking import HISTORY  # noqa: E402

# Without this, Windows slows the tests down while the screen is off.
disable_power_throttling()

N_INPUTS = 3 * HISTORY + 4


def make_weights(scale, seed=0):
    rng = np.random.default_rng(seed)
    sizes = [N_INPUTS, 16, 16, 3 * len(HORIZONS)]
    weights = {"mean": np.zeros(N_INPUTS), "scale": np.ones(N_INPUTS)}
    for i in range(3):
        weights[f"w{i}"] = scale * rng.normal(size=(sizes[i + 1], sizes[i]))
        weights[f"b{i}"] = scale * rng.normal(size=sizes[i + 1])
    return weights


@pytest.fixture
def weights_file(tmp_path, monkeypatch):
    """Use small random weights, so that the tests do not need a trained network."""
    path = tmp_path / "predictor.npz"
    np.savez(path, **make_weights(0.2))
    monkeypatch.setattr(predictor, "WEIGHTS", path)
    predictor.load_weights.cache_clear()
    yield path
    predictor.load_weights.cache_clear()
