# Safety shield (Phase 5)

Row 5 of the ablation table: the omnidirectional PPO of Phase 3 trained with a safety
shield. It builds on row 3 and not on the LSTM of row 4, because memory showed no benefit
in Phase 4.

- The shield limits the approach speed toward every LiDAR sector to
  alpha * (range - r_safe), with alpha = 2 per second and r_safe = 0.6 m from the robot
  centre. Closer than r_safe it asks for a retreat. The turn rate is not changed.
- If the limits contradict each other, it only forbids moving closer.
- Training adds a penalty of 0.45 times the size of each correction. The weight was set
  so that the mean penalty is about 20% of the mean progress reward per step, measured
  with the Phase 3 policies.
- The observation contains the command that was executed at the last step, after the shield
  and the deadband, instead of the raw policy action.

Three training seeds, 3 million steps each, with the curriculum, rewards and other
settings of Phase 3. Evaluation uses 200 fixed seeds per run and suite and the
deterministic policy. Trained and evaluated at commit `be60b42`. Full tables:
[by_variant.csv](results/phase_05/by_variant.csv),
[summary.csv](results/phase_05/summary.csv) and [episodes.csv](results/phase_05/episodes.csv).

## Collision rate with nominal sensors

Mean over three training seeds. The 95% interval resamples seeds and then episodes. With
three seeds it is only a rough guide.

| Suite | Phase 3, no shield | Phase 3, shield added | Trained with shield, on | Trained with shield, off |
|---|---|---|---|---|
| C1 | 0.010 (0.003 to 0.018) | 0.000 | 0.000 | 0.028 (0.005 to 0.055) |
| C2 | 0.013 (0.000 to 0.028) | 0.002 (0.000 to 0.007) | 0.003 (0.000 to 0.010) | 0.028 (0.010 to 0.053) |
| C3 | 0.113 (0.088 to 0.138) | 0.052 (0.032 to 0.073) | 0.052 (0.033 to 0.072) | 0.150 (0.120 to 0.182) |
| C4 | 0.207 (0.167 to 0.250) | 0.157 (0.125 to 0.190) | 0.137 (0.110 to 0.165) | 0.242 (0.205 to 0.278) |
| heldout_erratic | 0.317 (0.280 to 0.357) | 0.253 (0.212 to 0.297) | 0.210 (0.178 to 0.243) | 0.322 (0.283 to 0.365) |
| heldout_chaser | 0.698 (0.658 to 0.735) | 0.710 (0.670 to 0.748) | 0.717 (0.670 to 0.762) | 0.715 (0.662 to 0.765) |

Almost all other episodes succeed. Timeouts are at most 0.3% on every suite.

## Success on C4

| Sensors | Phase 3, no shield | Phase 3, shield added | Trained with shield, on | Trained with shield, off |
|---|---|---|---|---|
| nominal | 0.793 (0.750 to 0.833) | 0.843 (0.810 to 0.875) | 0.863 (0.835 to 0.890) | 0.758 (0.722 to 0.795) |
| blind_90 | 0.775 (0.735 to 0.813) | 0.837 (0.805 to 0.867) | 0.848 (0.808 to 0.883) | 0.742 (0.698 to 0.782) |
| delay_3 | 0.723 (0.687 to 0.760) | 0.733 (0.697 to 0.768) | 0.755 (0.718 to 0.788) | 0.683 (0.645 to 0.722) |

The blind wedge and the delay are applied only at evaluation and affect policy and shield.

## Differences in collision rate on C4

95% intervals resample training seeds and the shared evaluation episodes. An interval that
contains 0 shows no clear difference.

| Comparison | nominal | blind_90 | delay_3 |
|---|---|---|---|
| Trained with shield: on minus off | -0.105 (-0.148 to -0.065) | -0.107 (-0.170 to -0.050) | -0.072 (-0.108 to -0.035) |
| Trained with shield, on, minus Phase 3 | -0.070 (-0.122 to -0.018) | -0.073 (-0.132 to -0.015) | -0.032 (-0.078 to 0.013) |
| Phase 3: shield added minus none | -0.050 (-0.090 to -0.013) | -0.062 (-0.107 to -0.017) | -0.010 (-0.037 to 0.017) |
| Trained with shield, on, minus Phase 3 with shield added | -0.020 (-0.067 to 0.023) | -0.012 (-0.062 to 0.038) | -0.022 (-0.065 to 0.025) |

## Cost of the shield on C4

| | Phase 3, no shield | Trained with shield, on |
|---|---|---|
| Steps with a correction | none | 9.2% |
| Time (s) | 6.4 | 7.0 |
| Path (m) | 6.18 | 6.58 |
| Jerk of the executed command | 0.214 | 0.201 |

## Reading the numbers

- The exit gate is met: with the shield on, the collision rate is lower than with it off
  on every suite except `heldout_chaser`, where there is no clear difference.
- Compared with Phase 3, collisions on C4 fall by about a third, and success rises from
  0.793 to 0.863. There are no collisions with static obstacles (C1) in 600 episodes.
- Most of the gain comes from the shield itself. Adding it to the finished Phase 3
  policies already gives a large part. Training with it has slightly better means, but the
  difference to that is not clear with three seeds.
- The policy trained with the shield relies on it. With the shield off its mean collision
  rate is higher than in Phase 3, although this difference is not clear either.
- The shield does not help against chasers. It limits only the motion of the robot, and
  chasers can be faster (1.5 against 1.0 m/s).
- With delayed LiDAR the shield helps less, because it reacts to old ranges.

## Is the LSTM needed?

The plan swaps in the LSTM only if one of two limits is passed on C4.

| Check on C4, trained with shield, on | Limit | nominal | blind_90 | delay_3 |
|---|---|---|---|---|
| Timeouts | 5% | 0.0% | 0.0% | 0.0% |
| Collisions with an obstacle that was seen before and hidden in the last 0.5 s | 5% | 0.0% | 2.8% | 0.0% |

No limit is passed, so the policy without memory is kept. One case outside the C4 rule is
worth watching: with a blind wedge, 17% of the `heldout_chaser` episodes end in such a
hidden collision. If a real sensor has a blind area, this is where memory could matter.
Phase 4 showed no benefit of the LSTM there, but without the shield.

An obstacle counts as hidden when its centre is behind another obstacle or inside the
blind wedge in at least one of the last five steps.

## Limits

- Three training seeds. The final table needs at least 5.
- The Phase 3 policies with the shield added still observe their raw action, as in their
  training.
- One set of shield settings was trained. A small trial with other values on separate seeds
  showed no clear difference.
- The shield assumes that the robot follows its commands and uses the assumed velocity limits.

## Reproduce

```powershell
python scripts/run_ablation.py phase_03 --variants full
python scripts/run_ablation.py phase_05
python scripts/evaluate.py (Get-ChildItem runs/phase_03/full_seed*, runs/phase_05/* -Directory).FullName --suites C1 C2 C3 C4 heldout_chaser heldout_erratic --sensors nominal blind_90 delay_3 --shields on off --workers 6 --out docs/results/phase_05
```

The stored tables were produced with one call per sensor condition and then joined. The
results of the Phase 3 policies without the shield are identical to the earlier ones.
