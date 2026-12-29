# Learning Omnidirectional Navigation for the Unitree Go2 in Dynamic Environments

This project trains a reinforcement learning policy that steers a Unitree Go2 robot to a goal among moving obstacles. A high-level PPO policy reads noisy 2D LiDAR, the goal position, the current velocity and predicted obstacle motion, and outputs continuous body-frame velocity commands (vx, vy, wz). A safety shield trims unsafe commands before a frozen, pre-trained locomotion controller turns them into joint targets. The components are planned and evaluated step by step against DQN and differential-drive PPO baselines. See [docs/PROJECT_PLAN.md](docs/PROJECT_PLAN.md) for the full plan. Phases 0 to 6 (setup, simulator, baselines, omnidirectional PPO, recurrent memory, safety shield and obstacle prediction) are complete; see [docs/env_notes.md](docs/env_notes.md) for the simulator, [docs/baseline_results.md](docs/baseline_results.md) for the baseline results, [docs/phase_03_results.md](docs/phase_03_results.md) for the effect of shaping and curriculum, [docs/phase_04_results.md](docs/phase_04_results.md) for the effect of memory, [docs/phase_05_results.md](docs/phase_05_results.md) for the safety shield and [docs/phase_06_results.md](docs/phase_06_results.md) for obstacle prediction.

## Install

Run these commands in PowerShell from the project folder:

```powershell
python -m venv omni_nav
.\omni_nav\Scripts\Activate.ps1
pip install -r requirements.txt
```

Check the setup:

```powershell
pytest -s
```
