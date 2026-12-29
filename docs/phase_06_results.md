# Obstacle tracking and constant-velocity prediction (Phase 6)

Row 6 of the ablation table: the shielded policy of Phase 5 (row 5, without memory) with
predicted obstacle positions as input. The shield itself still uses only the LiDAR.

- **Detections** are simulated: true obstacle positions and radii with 0.05 m noise, a 5%
  miss rate and a range of 5 m. Unlike the plan, obstacles behind another obstacle or in a
  blind wedge are not detected, so the tracker cannot see through things. With delayed
  LiDAR the detections are delayed too.
- **Tracker**: a constant-velocity Kalman filter per obstacle. Detections are matched to
  the predicted tracks nearest first. A track without detections is kept for 1 s.
- **Prediction**: every track keeps its velocity for 0.25, 0.5 and 1.0 s. The predicted
  circles are drawn into 36 sectors per horizon in the current body frame, encoded like
  the LiDAR but without walls.
- The process noise of the filter (1.0 m/s²) was chosen on C4 with training seeds.

Three training seeds, 3 million steps each. The prediction input is the only difference to
Phase 5. Evaluation uses 200 fixed seeds per run and suite, the deterministic policy and
the shield. Trained and evaluated at commit `546b604`. Full tables:
[by_variant.csv](results/phase_06/by_variant.csv),
[summary.csv](results/phase_06/summary.csv), [episodes.csv](results/phase_06/episodes.csv)
and [prediction_error.csv](results/phase_06/prediction_error.csv).

## Prediction error

FDE is the distance between predicted and true position at the horizon, ADE the mean
distance over all steps up to it, in metres. Measured while the three policies of this
phase drive, 200 episodes per policy and suite. "Standing still" is the same tracker
without the velocity. A prediction counts only if the episode lasts for another second.

| Suite | Predictor | ADE 0.25 s | ADE 0.5 s | ADE 1.0 s | FDE 0.25 s | FDE 0.5 s | FDE 1.0 s |
|---|---|---|---|---|---|---|---|
| C2 | constant velocity | 0.075 | 0.093 | 0.137 | 0.085 | 0.126 | 0.219 |
| C2 | standing still | 0.084 | 0.118 | 0.192 | 0.102 | 0.176 | 0.325 |
| C3 | constant velocity | 0.084 | 0.108 | 0.165 | 0.097 | 0.150 | 0.274 |
| C3 | standing still | 0.114 | 0.165 | 0.276 | 0.142 | 0.254 | 0.474 |
| C4 | constant velocity | 0.115 | 0.150 | 0.237 | 0.133 | 0.212 | 0.405 |
| C4 | standing still | 0.168 | 0.243 | 0.401 | 0.210 | 0.371 | 0.682 |
| heldout_erratic | constant velocity | 0.193 | 0.254 | 0.400 | 0.224 | 0.359 | 0.679 |
| heldout_erratic | standing still | 0.244 | 0.333 | 0.511 | 0.296 | 0.485 | 0.816 |
| heldout_chaser | constant velocity | 0.114 | 0.151 | 0.245 | 0.133 | 0.217 | 0.425 |
| heldout_chaser | standing still | 0.186 | 0.280 | 0.482 | 0.239 | 0.442 | 0.842 |

FDE at 1.0 s on C4 by obstacle kind:

| Predictor | static | orca | social_force | random_turn | stop_and_go |
|---|---|---|---|---|---|
| Constant velocity | 0.174 | 0.417 | 0.383 | 0.504 | 0.520 |
| Standing still | 0.049 | 0.865 | 0.834 | 0.906 | 0.582 |

## Success

Mean over three training seeds. The 95% interval resamples seeds and then episodes. With
three seeds it is only a rough guide.

| Sensors | Suite | Phase 3 | Phase 5, shield | Phase 6, shield and prediction |
|---|---|---|---|---|
| nominal | C3 | 0.887 (0.862 to 0.912) | 0.947 (0.928 to 0.965) | 0.988 (0.977 to 0.998) |
| nominal | C4 | 0.793 (0.750 to 0.833) | 0.863 (0.835 to 0.890) | 0.938 (0.908 to 0.967) |
| nominal | heldout_erratic | 0.683 (0.643 to 0.720) | 0.790 (0.757 to 0.822) | 0.868 (0.837 to 0.897) |
| nominal | heldout_chaser | 0.302 (0.265 to 0.342) | 0.283 (0.238 to 0.330) | 0.275 (0.235 to 0.320) |
| blind_90 | C4 | 0.775 (0.735 to 0.813) | 0.848 (0.808 to 0.883) | 0.933 (0.908 to 0.955) |
| blind_90 | heldout_erratic | 0.688 (0.645 to 0.730) | 0.770 (0.732 to 0.810) | 0.847 (0.803 to 0.883) |
| blind_90 | heldout_chaser | 0.282 (0.230 to 0.338) | 0.292 (0.253 to 0.333) | 0.278 (0.235 to 0.322) |
| delay_3 | C4 | 0.723 (0.687 to 0.760) | 0.755 (0.718 to 0.788) | 0.868 (0.835 to 0.898) |
| delay_3 | heldout_erratic | 0.607 (0.565 to 0.648) | 0.635 (0.590 to 0.673) | 0.767 (0.713 to 0.823) |
| delay_3 | heldout_chaser | 0.263 (0.227 to 0.300) | 0.247 (0.195 to 0.298) | 0.272 (0.228 to 0.323) |

On C1 and C2 success is at least 0.998 for every sensor condition. Almost all failures are
collisions, timeouts are at most 0.2%.

## Difference in collision rate to Phase 5

95% intervals resample training seeds and the shared evaluation episodes. An interval that
contains 0 shows no clear difference.

| Suite | nominal | blind_90 | delay_3 |
|---|---|---|---|
| C3 | -0.040 (-0.070 to -0.013) | -0.028 (-0.055 to -0.003) | -0.097 (-0.142 to -0.055) |
| C4 | -0.075 (-0.125 to -0.027) | -0.085 (-0.137 to -0.035) | -0.113 (-0.172 to -0.060) |
| heldout_erratic | -0.078 (-0.128 to -0.023) | -0.077 (-0.140 to -0.017) | -0.132 (-0.207 to -0.063) |
| heldout_chaser | 0.008 (-0.042 to 0.062) | 0.013 (-0.035 to 0.062) | -0.025 (-0.087 to 0.033) |

## Behaviour on C4 with nominal sensors

| | Phase 3 | Phase 5 | Phase 6 |
|---|---|---|---|
| Collision rate | 0.207 | 0.137 | 0.062 |
| Time (s) | 6.4 | 7.0 | 7.8 |
| Path (m) | 6.18 | 6.58 | 7.48 |
| Mean clearance (m) | 0.41 | 0.42 | 0.51 |
| Steps with a shield correction | none | 9.2% | 5.3% |
| Jerk of the executed command | 0.214 | 0.201 | 0.168 |

## Reading the numbers

- The exit gate is met: errors are reported per horizon, the wrapper is tested, and three
  seeds are trained with predicted inputs.
- Predictions more than halve the collisions on C4 compared with the shield alone, from
  0.137 to 0.062. The gain is also clear on `heldout_erratic`, with a blind wedge and with
  delay.
- The policy avoids obstacles earlier: it takes longer paths, keeps more distance and
  needs the shield less often.
- Predictions do not help against chasers. Their motion is predicted about as well as
  other motion, so the prediction error does not explain it. Chasers follow the robot and
  can be faster, and training contains none. This data does not show which reason counts.
- Constant velocity is worse than standing still for static obstacles, because noise looks
  like slow motion. It also gains little for stop-and-go and has its largest errors on
  sudden turns. These are the cases for the learned predictor of Phase 7.

## Is the LSTM needed?

| Check on C4 | Limit | nominal | blind_90 | delay_3 |
|---|---|---|---|---|
| Timeouts | 5% | 0.0% | 0.0% | 0.0% |
| Collisions with an obstacle that was seen before and hidden in the last 0.5 s | 5% | 0.0% | 1.2% | 0.0% |

No limit is passed, so the policy without memory is kept. Outside the C4 rule, 24.5% of the
`heldout_chaser` episodes with a blind wedge end in such a hidden collision (17.2% in
Phase 5). The tracker keeps hidden obstacles for 1 s, which does not solve this case.

## Limits

- The detections come from the true positions, not from the LiDAR scan. There are no false
  detections and no confusion with walls, so a real detector will do worse. Clustering the
  scan points (stage 2 of the plan) was not done.
- Three training seeds. The final table needs at least 5.
- The LiDAR delay is not compensated in the prediction.

## Reproduce

```powershell
python scripts/run_ablation.py phase_06
python scripts/evaluate.py (Get-ChildItem runs/phase_06 -Directory).FullName --suites C1 C2 C3 C4 heldout_chaser heldout_erratic --sensors nominal blind_90 delay_3 --workers 6 --out docs/results/phase_06
python scripts/evaluate_prediction.py runs/phase_06/cv_seed0 --suites C2 C3 C4 heldout_chaser heldout_erratic --episodes 200 --out runs/prediction_seed0.csv
```

The last command was run for all three seeds and the tables were joined. The policy tables
were produced with one call per sensor condition and then joined.
