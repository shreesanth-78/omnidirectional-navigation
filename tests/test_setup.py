import gymnasium
import numpy
import sb3_contrib
import stable_baselines3
import torch


def test_required_packages_import():
    for package in (numpy, gymnasium, stable_baselines3, sb3_contrib, torch):
        assert package.__version__
        print(f"{package.__name__} {package.__version__}")
    print("CUDA available:", torch.cuda.is_available())


def test_simulate_finds_the_project_python(tmp_path):
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from simulate import project_python

    assert project_python(tmp_path, "other") is None
    python = tmp_path / "omni_nav" / "Scripts" / "python.exe"
    python.parent.mkdir(parents=True)
    python.touch()
    assert project_python(tmp_path, "other") == python
    assert project_python(tmp_path, tmp_path / "omni_nav") is None
