# Baseline results (Phase 2)

Rows 1 and 2 of the ablation table, trained on stages C0 to C2.

- One training seed (seed 0) per baseline and 1.5 M environment steps each. Differences
  between the two rows could therefore be due to the training seed. The final table
  needs at least 5 seeds.
- 200 evaluation episodes per stage with fixed seeds from 1,000,000, deterministic policy.
- Trained at commit `b126a24`. Full tables: [summary.csv](results/phase_02/summary.csv)
  and [episodes.csv](results/phase_02/episodes.csv).
- **The DQN action table is a placeholder.** It has not been checked against the baseline
  paper. If the real action set differs, DQN has to be retrained.

| Baseline | Stage | Success (95% interval) | Collision | Timeout | Time (s) | Path (m) | Mean clearance (m) | Worst 10% clearance (m) | Jerk |
|---|---|---|---|---|---|---|---|---|---|
| DQN | C0 | 1.000 | 0.000 | 0.000 | 11.3 | 6.70 | 1.42 | 0.37 | 0.051 |
| DQN | C1 | 1.000 | 0.000 | 0.000 | 11.6 | 6.88 | 1.07 | 0.34 | 0.081 |
| DQN | C2 | 0.980 (0.960 to 0.995) | 0.015 | 0.005 | 12.8 | 7.58 | 0.79 | 0.10 | 0.107 |
| PPO (v, w) | C0 | 1.000 | 0.000 | 0.000 | 6.9 | 6.03 | 1.57 | 0.72 | 0.032 |
| PPO (v, w) | C1 | 0.990 (0.975 to 1.000) | 0.010 | 0.000 | 6.9 | 6.05 | 1.11 | 0.21 | 0.045 |
| PPO (v, w) | C2 | 0.950 (0.920 to 0.980) | 0.050 | 0.000 | 6.9 | 6.02 | 0.91 | 0.00 | 0.048 |

Clearance is the smallest gap in an episode, averaged over episodes. Time and path
length include failed episodes. Where all 200 episodes succeed the bootstrap interval has
no width, but a true failure rate of up to about 1.5% is still compatible with the data.

## Reading the numbers

- Both baselines pass the target of 0.9 success on the static stage C1.
- PPO reaches the goal in a little over half the time. DQN is limited to a constant
  0.6 m/s by its action table, while PPO can drive at up to 1.0 m/s.
- DQN collides less on C2 in this run (3 of 200 against 10 of 200), at lower speed. One
  training seed is not enough to call this a real difference.
- Median time for one policy decision on the CPU is below 0.6 ms for both.

## Training

| Baseline | End of C0 | End of C1 |
|---|---|---|
| DQN | 300,000 steps, forced at the maximum | 600,000 steps, gate passed |
| PPO (v, w) | 100,000 steps, gate passed | 400,000 steps, gate passed |

The first episode of each of the 8 environments is logged under the stage name
`goal_only`, because it starts before the curriculum is set. It is identical to C0.

## Reproduce

```powershell
python scripts/train.py --algo dqn --mode discrete --seed 0 --steps 1500000
python scripts/train.py --algo ppo --mode diff --seed 0 --steps 1500000
python scripts/evaluate.py runs/dqn_discrete_seed0 runs/ppo_diff_seed0 --episodes 200 --out docs/results/phase_02
```

A test trains each baseline twice for a short run and checks that weights and evaluation
results are identical. Evaluating the full PPO model twice also gave identical episodes.
The full training runs were not repeated.
