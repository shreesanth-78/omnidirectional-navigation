# Omnidirectional PPO, shaping and curriculum (Phase 3)

Row 3 of the ablation table: PPO on continuous (vx, vy, wz) commands, with and without
reward shaping and with and without the C0 to C4 curriculum.

- Three training seeds (0, 1, 2) per variant and 3 million environment steps each. The
  default budget is 5 million. It was reduced so that 12 runs fit on one laptop. All
  variants share the same budget and hyperparameters.
- Without the curriculum, training starts on C4 at once.
- 200 evaluation episodes per run and suite with fixed seeds from 1,000,000,
  deterministic policy, no shield.
- Trained at commit `8ea8cd5`, evaluated at `3416802`. Full tables:
  [by_variant.csv](results/phase_03/by_variant.csv),
  [summary.csv](results/phase_03/summary.csv) and
  [episodes.csv](results/phase_03/episodes.csv).

## Success

Mean over three training seeds. The 95% interval resamples seeds and then episodes. With
three seeds it is only a rough guide.

| Suite | Full | No shaping | No curriculum | Neither |
|---|---|---|---|---|
| C1 | 0.990 (0.982 to 0.997) | 0.987 (0.968 to 0.998) | 0.963 (0.947 to 0.977) | 0.088 (0.000 to 0.162) |
| C2 | 0.987 (0.972 to 1.000) | 0.987 (0.972 to 1.000) | 0.988 (0.973 to 1.000) | 0.133 (0.005 to 0.227) |
| C3 | 0.887 (0.862 to 0.912) | 0.903 (0.873 to 0.928) | 0.903 (0.857 to 0.945) | 0.150 (0.012 to 0.255) |
| C4 | 0.793 (0.750 to 0.833) | 0.773 (0.733 to 0.813) | 0.803 (0.752 to 0.853) | 0.133 (0.007 to 0.240) |
| heldout_erratic | 0.683 (0.643 to 0.720) | 0.700 (0.660 to 0.737) | 0.683 (0.637 to 0.730) | 0.110 (0.000 to 0.195) |
| heldout_chaser | 0.302 (0.265 to 0.342) | 0.310 (0.272 to 0.350) | 0.300 (0.250 to 0.352) | 0.032 (0.007 to 0.057) |

`heldout_chaser` adds obstacles that steer toward the robot, which training never
contains. `heldout_erratic` uses the random-turn obstacles of training with a higher turn
rate (0.4 to 0.6 instead of at most 0.3).

## Details on C4

| Variant | Success of seeds 0, 1, 2 | Collision | Timeout | Time (s) | Path (m) | Mean clearance (m) | Jerk |
|---|---|---|---|---|---|---|---|
| Full | 0.765, 0.820, 0.795 | 0.207 | 0.000 | 6.4 | 6.18 | 0.41 | 0.214 |
| No shaping | 0.750, 0.775, 0.795 | 0.227 | 0.000 | 6.3 | 6.10 | 0.41 | 0.172 |
| No curriculum | 0.810, 0.845, 0.755 | 0.195 | 0.002 | 7.6 | 7.02 | 0.41 | 0.172 |
| Neither | 0.155, 0.240, 0.005 | 0.338 | 0.528 | 29.7 | 24.81 | 0.16 | 0.193 |

Clearance is the smallest gap in an episode, averaged over episodes. Time and path length
include failed episodes.

## Training

| Variant | Entered C4 at (million steps) | 70% success on C4 at (million steps) |
|---|---|---|
| Full | 1.67, 1.65, 1.68 | 1.71, 1.70, 1.72 |
| No shaping | 1.77, 1.72, 1.74 | 1.81, 1.76, 1.78 |
| No curriculum | from the start | 1.13, 1.33, 2.71 |
| Neither | from the start | never |

Values are for seeds 0, 1 and 2. The second column is the first step at which the last
500 training episodes on C4 reached 70% success. All runs with the curriculum passed the
gates of C0 to C3, none was promoted by the step limit.

## Reading the numbers

- At least one of shaping and curriculum is needed. With neither, the policy mostly runs
  out of time or collides, on every suite.
- Either one alone is enough. The three other variants have overlapping intervals on
  every suite except for a small deficit of "no curriculum" on C1. This data does not
  show that combining shaping and curriculum improves the final success rate.
- The curriculum may make training more regular. Without it one seed needed more than
  twice as many steps as the other two to reach 70% on C4. Three seeds are a hint only.
- "No curriculum" takes longer paths and about one second more per episode on C4. "Full"
  changes its commands more from step to step than the other two.
- Almost all remaining failures of these three variants are collisions: about 20% on C4,
  30% on `heldout_erratic` and 70% on `heldout_chaser`.
- Chasers are the clearest weakness. They move at up to 1.5 m/s and the robot at up to
  1.0 m/s, so some of these episodes may not be solvable. How many is not known.

## Limits

- The Phase 2 baselines were trained only up to C2, for 1.5 million steps and one seed.
  Their numbers cannot be compared directly with this row. A fair comparison needs
  baselines trained on C4 with the same budget and seeds.
- The final table needs at least 5 seeds.
- The velocity limits are assumed until the frozen Go2 controller is chosen.
- Latency in the CSV files was measured with six evaluations in parallel and the screen
  partly off, so it should not be used.

## Reproduce

```powershell
python scripts/run_ablation.py phase_03
python scripts/evaluate.py (Get-ChildItem runs/phase_03 -Directory).FullName --suites C1 C2 C3 C4 heldout_chaser heldout_erratic --workers 6 --out docs/results/phase_03
```
