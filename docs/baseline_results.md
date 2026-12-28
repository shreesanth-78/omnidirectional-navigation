# Baseline results (Phase 2)

Rows 1 and 2 of the ablation table, trained on stages C0 to C2.

- One training seed (seed 0) per baseline and 1.5 M environment steps each. Differences
  between the two rows could therefore be due to the training seed. The final table
  needs at least 5 seeds.
- 200 evaluation episodes per stage with fixed seeds from 1,000,000, deterministic policy.
- DQN was trained at commit `04dd08c` and PPO at `b126a24`. Full tables: [summary.csv](results/phase_02/summary.csv)
  and [episodes.csv](results/phase_02/episodes.csv).
- The DQN action table is adapted from DDRL, a comparison baseline in Zhu and Hayashibe
  (IEEE Transactions on Industrial Electronics, 2023). It is not their proposed method,
  which picks one of five forward speeds and steers toward waypoints from a map planner.
  The paper describes DDRL as a constant forward speed with discrete turn rates. The
  values come from the authors' code: 0.1 m/s, half of their maximum, and 0, 45 and
  90 deg/s to each side. Scaled to our limits this is 0.5 m/s and 0, 0.5 and 1.0 rad/s.
  Their code uses a double DQN, this row uses the standard DQN of Stable-Baselines3.

| Baseline | Stage | Success (95% interval) | Collision | Timeout | Time (s) | Path (m) | Mean clearance (m) | Worst 10% clearance (m) | Jerk |
|---|---|---|---|---|---|---|---|---|---|
| DQN | C0 | 1.000 | 0.000 | 0.000 | 13.2 | 6.53 | 1.44 | 0.55 | 0.068 |
| DQN | C1 | 0.990 (0.975 to 1.000) | 0.005 | 0.005 | 13.8 | 6.86 | 1.09 | 0.43 | 0.087 |
| DQN | C2 | 0.960 (0.930 to 0.985) | 0.025 | 0.015 | 15.6 | 7.72 | 0.78 | 0.05 | 0.103 |
| PPO (v, w) | C0 | 1.000 | 0.000 | 0.000 | 6.9 | 6.03 | 1.57 | 0.72 | 0.032 |
| PPO (v, w) | C1 | 0.990 (0.975 to 1.000) | 0.010 | 0.000 | 6.9 | 6.05 | 1.11 | 0.21 | 0.045 |
| PPO (v, w) | C2 | 0.950 (0.920 to 0.980) | 0.050 | 0.000 | 6.9 | 6.02 | 0.91 | 0.00 | 0.048 |

Clearance is the smallest gap in an episode, averaged over episodes. Time and path
length include failed episodes. Where all 200 episodes succeed the bootstrap interval has
no width, but a true failure rate of up to about 1.5% is still compatible with the data.

## Reading the numbers

- Both baselines pass the target of 0.9 success on the static stage C1.
- PPO reaches the goal in about half the time. DQN is limited to a constant 0.5 m/s by
  its action table, while PPO can drive at up to 1.0 m/s.
- Success on C2 is about the same for both. DQN collides less in this run (5 of 200
  against 10 of 200) but sometimes runs out of time (3 of 200). One training seed is not
  enough to call these real differences.
- DQN changes its command more from step to step, with about twice the jerk of PPO on C2.
- An earlier DQN run at a constant 0.6 m/s, before the table was checked against the
  paper, reached 1.000 on C1 and 0.980 on C2. The intervals on C2 overlap. Those results
  are kept under the tag `phase-02-done`.
- Median time for one policy decision on the CPU is below 0.6 ms for both.

## Training

| Baseline | End of C0 | End of C1 |
|---|---|---|
| DQN | 300,000 steps, forced at the maximum (gate not passed) | 600,000 steps, gate passed |
| PPO (v, w) | 100,000 steps, gate passed | 400,000 steps, gate passed |

The first episode of each of the 8 environments is logged under the stage name
`goal_only`, because it starts before the curriculum is set. It is identical to C0.

## Reproduce

```powershell
python scripts/train.py --algo dqn --mode discrete --seed 0 --steps 1500000 --out runs/dqn_ddrl_seed0
python scripts/train.py --algo ppo --mode diff --seed 0 --steps 1500000
python scripts/evaluate.py runs/dqn_ddrl_seed0 runs/ppo_diff_seed0 --episodes 200 --out docs/results/phase_02
```

A test trains each baseline twice for a short run and checks that weights and evaluation
results are identical. Evaluating the full PPO model twice also gave identical episodes.
The full training runs were not repeated.
