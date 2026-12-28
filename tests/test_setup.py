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
