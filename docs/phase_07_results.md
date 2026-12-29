# Learned predictor and oracle (Phase 7)

Rows 7 and 8 of the ablation table. Row 7 is the policy of Phase 6 with a learned
predictor instead of constant velocity. Row 8 gives the same policies the true future.

- **Learned predictor**: a network with two hidden layers of 64 units that runs once per
  tracked obstacle. Its input is one second of detections relative to the track, which of
  them were missed, speed, radius, age and time since the last detection, all in a frame
  along the estimated velocity. It outputs a correction to constant velocity and a
  standard deviation for 0.25, 0.5 and 1.0 s.
- **Data**: 389,767 training and 45,387 validation samples from 1,800 episodes on C2 to C4
  with training seeds, driven by the Phase 6 policies. The held-out behaviours were not
  used. The network was frozen before the policies were trained.
- **Network size**: 128 and 256 units lowered the validation error by only about 1.5%, so
  the smallest of the three was kept.
- **Oracle**: a copy of the obstacles and of their random stream is simulated 1 s ahead. The
  robot is assumed to keep its current velocity, so obstacles that react to it can differ
  slightly. Only tracked obstacles are shown. Training with the oracle is blocked.

Three training seeds, 3 million steps each. The predictor is the only difference to
Phase 6. Evaluation uses 200 fixed seeds per run and suite, the deterministic policy and
the shield. Policies were trained and evaluated at commit `1e7ccf8`, with predictor
weights `c6f4f0694de5ed24`. Full tables: [by_variant.csv](results/phase_07/by_variant.csv),
[summary.csv](results/phase_07/summary.csv), [episodes.csv](results/phase_07/episodes.csv)
and [prediction_error.csv](results/phase_07/prediction_error.csv).

## Prediction error

Mean distance between predicted and true position in metres, while the three policies of
this phase drive, 200 episodes per policy and suite.

| Suite | Predictor | ADE 0.25 s | ADE 0.5 s | ADE 1.0 s | FDE 0.25 s | FDE 0.5 s | FDE 1.0 s |
|---|---|---|---|---|---|---|---|
| C3 | constant velocity | 0.084 | 0.108 | 0.165 | 0.097 | 0.149 | 0.273 |
| C3 | learned | 0.076 | 0.096 | 0.146 | 0.086 | 0.131 | 0.241 |
| C4 | constant velocity | 0.114 | 0.149 | 0.236 | 0.132 | 0.211 | 0.402 |
| C4 | learned | 0.106 | 0.138 | 0.220 | 0.122 | 0.195 | 0.375 |
| heldout_erratic | constant velocity | 0.195 | 0.256 | 0.403 | 0.226 | 0.362 | 0.684 |
| heldout_erratic | learned | 0.180 | 0.234 | 0.366 | 0.206 | 0.330 | 0.615 |
| heldout_chaser | constant velocity | 0.114 | 0.152 | 0.246 | 0.133 | 0.218 | 0.427 |
| heldout_chaser | learned | 0.113 | 0.151 | 0.247 | 0.133 | 0.218 | 0.432 |

The error of the oracle is at most 0.017 m on every suite.

![Prediction error on C4](figures/prediction_error.png)

FDE at 1.0 s on C4 by situation. A sudden change is a velocity jump of more than 0.3 m/s
in one step, such as a reversal, a stop, a start or a bounce off a wall.

| Situation | Constant velocity | Learned |
|---|---|---|
| Sudden change within the next second | 0.661 | 0.552 |
| Sudden change in the last 0.5 s | 0.779 | 0.669 |
| No sudden change | 0.251 | 0.267 |
| stop_and_go | 0.526 | 0.457 |
| random_turn | 0.505 | 0.499 |
| static | 0.175 | 0.089 |
| orca | 0.407 | 0.406 |
| social_force | 0.379 | 0.384 |

## Success

Mean over three training seeds with a 95% interval that resamples seeds and episodes.

| Sensors | Suite | Row 6, constant velocity | Row 7, learned |
|---|---|---|---|
| nominal | C3 | 0.988 (0.977 to 0.998) | 0.985 (0.973 to 0.995) |
| nominal | C4 | 0.938 (0.908 to 0.967) | 0.945 (0.923 to 0.965) |
| nominal | heldout_erratic | 0.868 (0.837 to 0.897) | 0.875 (0.838 to 0.907) |
| nominal | heldout_chaser | 0.275 (0.235 to 0.320) | 0.327 (0.290 to 0.367) |
| blind_90 | C4 | 0.933 (0.908 to 0.955) | 0.943 (0.922 to 0.962) |
| blind_90 | heldout_erratic | 0.847 (0.803 to 0.883) | 0.877 (0.848 to 0.903) |
| blind_90 | heldout_chaser | 0.278 (0.235 to 0.322) | 0.330 (0.287 to 0.378) |
| delay_3 | C4 | 0.868 (0.835 to 0.898) | 0.887 (0.855 to 0.917) |
| delay_3 | heldout_erratic | 0.767 (0.713 to 0.823) | 0.758 (0.718 to 0.795) |
| delay_3 | heldout_chaser | 0.272 (0.228 to 0.323) | 0.298 (0.262 to 0.338) |

Difference in collision rate, learned minus constant velocity:

| Suite | nominal | blind_90 | delay_3 |
|---|---|---|---|
| C3 | 0.003 (-0.015 to 0.023) | 0.000 (-0.018 to 0.018) | 0.003 (-0.023 to 0.028) |
| C4 | -0.007 (-0.043 to 0.032) | -0.010 (-0.045 to 0.023) | -0.018 (-0.067 to 0.028) |
| heldout_erratic | -0.007 (-0.053 to 0.038) | -0.030 (-0.080 to 0.020) | 0.008 (-0.053 to 0.078) |
| heldout_chaser | -0.052 (-0.100 to -0.008) | -0.052 (-0.103 to -0.003) | -0.027 (-0.078 to 0.027) |

On C4 with nominal sensors an episode takes 7.4 s instead of 7.8 s, the path is 7.08 m
instead of 7.48 m, and the shield corrects 5.0% instead of 5.3% of the steps.

## Same policy, other predictions

Collision rate with nominal sensors when only the prediction input changes. Row 8 is the
oracle column.

| Policy trained with | Suite | Constant velocity | Learned | Oracle |
|---|---|---|---|---|
| learned | C4 | 0.075 | 0.055 | 0.058 |
| learned | heldout_erratic | 0.132 | 0.125 | 0.083 |
| learned | heldout_chaser | 0.688 | 0.673 | 0.663 |
| constant velocity | C4 | 0.062 | 0.058 | 0.060 |
| constant velocity | heldout_erratic | 0.132 | 0.122 | 0.100 |
| constant velocity | heldout_chaser | 0.725 | 0.723 | 0.702 |

Oracle minus the prediction used in training, with the same policies and episodes:

| Policy trained with | C4 | heldout_erratic | heldout_chaser |
|---|---|---|---|
| learned | 0.003 (-0.020 to 0.027) | -0.042 (-0.085 to 0.003) | -0.010 (-0.045 to 0.023) |
| constant velocity | -0.002 (-0.032 to 0.027) | -0.032 (-0.070 to 0.005) | -0.023 (-0.057 to 0.007) |

## Reading the numbers

- The exit gate is met. The learned predictor has a 7% lower error than constant velocity on
  C4 and 10% on `heldout_erratic` at 1.0 s, 13% on stop-and-go and 16% before sudden
  changes. It is slightly worse for steady motion and equal on chasers.
- Better predictions did not give a clearly better policy on C3, C4 or `heldout_erratic`.
- Fewer collisions with chasers are the only difference whose interval excludes 0, and
  only just, in two of three sensor conditions. Giving the Phase 6 policies the learned
  predictions does not lower their collisions with chasers, so the difference comes from
  the trained policies and not from better predictions. With three seeds and twelve
  comparisons it may be chance.
- The true future does not help on C4 either, so prediction error is not what limits these
  policies there. On `heldout_erratic` both sets of policies collide less with the oracle,
  but the intervals just include 0.
- The policies were not trained with the oracle. One that was might use it better, so row 8
  is a reference and not a strict upper bound.
- Two thirds of the chaser episodes end in a collision even with the true future. Chasers
  can be faster than the robot and are not in training.

## Is the LSTM needed?

No. On C4 there are no timeouts, and collisions with obstacles that were seen before and
hidden in the last 0.5 s are at most 1.5% (blind wedge). Both limits are 5%.

## Limits

- The errors are heavy-tailed. On validation data 88% of the errors lie within two predicted
  standard deviations (86% expected), but only about 95% within three (99% expected).
  Phase 8 must take this into account when it turns the uncertainty into a safety margin.
- The network does not see walls, so it cannot foresee bounces.
- Detections still come from the true positions, as in Phase 6. Three training seeds.

## Reproduce

The predictor weights are not in git. The first command collects the data and trains them.

```powershell
python scripts/train_predictor.py runs/phase_06/cv_seed0 runs/phase_06/cv_seed1 runs/phase_06/cv_seed2
python scripts/run_ablation.py phase_07
python scripts/evaluate.py (Get-ChildItem runs/phase_07 -Directory).FullName --suites C1 C2 C3 C4 heldout_chaser heldout_erratic --sensors nominal blind_90 delay_3 --workers 6 --out runs/eval_nn
python scripts/evaluate.py (Get-ChildItem runs/phase_07 -Directory).FullName --suites C2 C3 C4 heldout_chaser heldout_erratic --predictions cv oracle --workers 6 --out runs/eval_nn_swapped
python scripts/evaluate.py (Get-ChildItem runs/phase_06 -Directory).FullName --suites C2 C3 C4 heldout_chaser heldout_erratic --predictions nn oracle --workers 6 --out runs/eval_cv_swapped
python scripts/evaluate_prediction.py runs/phase_07/nn_seed0 --suites C2 C3 C4 heldout_chaser heldout_erratic --episodes 200 --out runs/prediction_seed0.csv
```

The last command was run for all three seeds. The tables were then joined.
