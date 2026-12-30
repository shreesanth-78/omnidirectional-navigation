# Predictive shield (Phase 8)

Row 9 of the ablation table: the policy of row 7 (learned prediction) with a shield that also
uses the predicted positions of the obstacles and their uncertainty.

## The shield

The shield of Phase 5 limits the speed toward every LiDAR sector. The new shield keeps these
limits and adds one for each tracked obstacle $j$ and each horizon $h$ of 0.25, 0.5 and 1.0 s:

```math
u_{jh} \cdot (v_x, v_y) \le \frac{\lVert \hat{p}_{jh} \rVert - R_j - r_{\text{safe}} - k\,\sigma_{jh}}{h}
```

Here $\hat{p}_{jh}$ is the predicted centre relative to the robot, $u_{jh}$ the unit vector
toward it, $R_j$ the radius and $\sigma_{jh}$ the standard deviation that the predictor
reports. The robot may not come closer to the predicted obstacle than $r_{\text{safe}}$
plus the margin by the time of the prediction. A negative limit asks for a retreat, at most at
full speed. If not all limits can hold, predicted retreats are dropped first, then all
predicted limits. The measured LiDAR limits always come first.

**Difference from the plan.** The plan used predicted sectors. An obstacle that is predicted
on top of the robot sets all sectors to zero, so there is no direction left to escape. With
the policies of Phase 7 on training seeds this gave 7 to 10% collisions on C4, against 6.7%
for the old shield and 4 to 6% with limits per obstacle (300 episodes each).

**Choice of k.** Policies of Phase 7, C4, 900 episodes with training seeds from 820,000:

| Shield | Collision | Time (s) | Min. clearance (m) | Corrected steps |
|---|---|---|---|---|
| Phase 5 shield | 0.078 | 7.6 | 0.516 | 4.7% |
| predictive, k = 0 | 0.053 | 8.3 | 0.557 | 13.8% |
| predictive, k = 0.5 | 0.057 | 8.6 | 0.568 | 16.7% |
| predictive, k = 1 (used) | 0.046 | 9.0 | 0.591 | 19.8% |
| predictive, k = 2 | 0.053 | 9.9 | 0.621 | 27.9% |
| fixed margin, about the mean deviation | 0.048 | 9.0 | 0.582 | 19.5% |

The differences between the predictive versions are small. A margin that follows the
uncertainty was not clearly better than a fixed one.

**Calibration.** On validation data 88 to 90% of the errors in a random direction are below one
standard deviation (84% expected) and 97% below two (98% expected). When the predictor
reports a larger deviation, its errors are larger. The fallback of the plan was not needed.

## Training and evaluation

Three training seeds with 3 million steps each, trained at commit `9e7c712` with predictor
weights `c6f4f0694de5ed24`. The shield is the only difference to Phase 7. Evaluation uses 200
fixed seeds per run and suite and the deterministic policy, at the next commit, which only
adds the evaluation option without margin. Full tables:
[by_variant.csv](results/phase_08/by_variant.csv), [summary.csv](results/phase_08/summary.csv)
and [episodes.csv](results/phase_08/episodes.csv).

## Success

Mean over three training seeds with a 95% interval that resamples seeds and episodes.

| Sensors | Suite | Row 5, shield | Row 7, learned prediction | Row 9, predictive shield |
|---|---|---|---|---|
| nominal | C3 | 0.947 (0.928 to 0.965) | 0.985 (0.973 to 0.995) | 0.990 (0.978 to 0.998) |
| nominal | C4 | 0.863 (0.835 to 0.890) | 0.945 (0.923 to 0.963) | 0.947 (0.928 to 0.965) |
| nominal | heldout_erratic | 0.790 (0.757 to 0.822) | 0.875 (0.840 to 0.905) | 0.900 (0.853 to 0.950) |
| nominal | heldout_chaser | 0.283 (0.240 to 0.330) | 0.327 (0.288 to 0.367) | 0.233 (0.197 to 0.273) |
| blind_90 | C4 | 0.848 (0.808 to 0.885) | 0.943 (0.922 to 0.962) | 0.942 (0.918 to 0.962) |
| blind_90 | heldout_erratic | 0.770 (0.730 to 0.808) | 0.877 (0.847 to 0.903) | 0.883 (0.842 to 0.922) |
| blind_90 | heldout_chaser | 0.292 (0.253 to 0.333) | 0.330 (0.288 to 0.377) | 0.238 (0.198 to 0.280) |
| delay_3 | C4 | 0.755 (0.718 to 0.790) | 0.887 (0.857 to 0.917) | 0.935 (0.912 to 0.957) |
| delay_3 | heldout_erratic | 0.635 (0.592 to 0.675) | 0.758 (0.718 to 0.795) | 0.857 (0.817 to 0.895) |
| delay_3 | heldout_chaser | 0.247 (0.197 to 0.297) | 0.298 (0.260 to 0.338) | 0.255 (0.215 to 0.297) |

Difference in collision rate, row 9 minus row 7:

| Suite | nominal | blind_90 | delay_3 |
|---|---|---|---|
| C3 | -0.007 (-0.020 to 0.007) | -0.005 (-0.020 to 0.010) | -0.017 (-0.033 to 0.000) |
| C4 | -0.002 (-0.028 to 0.023) | 0.002 (-0.025 to 0.028) | **-0.048 (-0.083 to -0.013)** |
| heldout_erratic | -0.025 (-0.083 to 0.028) | -0.007 (-0.052 to 0.037) | **-0.098 (-0.148 to -0.048)** |
| heldout_chaser | **0.093 (0.058 to 0.128)** | **0.090 (0.050 to 0.137)** | **0.040 (0.005 to 0.075)** |

## Intervention rate and clearance (exit gate)

Nominal sensors, all episodes.

| Suite | Row | Corrected steps | Mean min. clearance (m) | Worst 10% (m) | Time (s) | Path (m) |
|---|---|---|---|---|---|---|
| C4 | 5 | 9.2% | 0.418 | -0.034 | 7.0 | 6.6 |
| C4 | 7 | 5.0% | 0.528 | -0.009 | 7.4 | 7.1 |
| C4 | 9 | 18.9% | 0.579 | 0.017 | 9.0 | 7.8 |
| heldout_erratic | 5 | 8.0% | 0.467 | -0.057 | 6.7 | 6.3 |
| heldout_erratic | 7 | 4.7% | 0.556 | -0.040 | 7.4 | 7.0 |
| heldout_erratic | 9 | 19.1% | 0.608 | -0.016 | 8.9 | 7.6 |

On C4, row 9 minus row 5 is 9.7 points (8.0 to 11.5) more corrected steps, 0.161 m (0.123
to 0.200) more clearance and 2.1 s (1.3 to 2.9) more time.

## Same policy, other shield

Collision rate when only the shield changes. This separates the shield from the retraining.

| Sensors | Policies | Suite | Phase 5 shield | Predictive, no margin | Predictive | Predictive minus Phase 5 shield |
|---|---|---|---|---|---|---|
| nominal | row 9 | C4 | 0.048 | 0.058 | 0.053 | 0.005 (-0.020 to 0.028) |
| nominal | row 9 | heldout_erratic | 0.132 | 0.097 | 0.100 | -0.032 (-0.063 to 0.002) |
| nominal | row 9 | heldout_chaser | 0.685 | 0.740 | 0.767 | 0.082 (0.052 to 0.115) |
| nominal | row 7 | C4 | 0.055 | 0.035 | 0.043 | -0.012 (-0.038 to 0.012) |
| nominal | row 7 | heldout_erratic | 0.125 | 0.098 | 0.077 | -0.048 (-0.083 to -0.018) |
| nominal | row 7 | heldout_chaser | 0.673 | 0.708 | 0.742 | 0.068 (0.043 to 0.095) |
| delay_3 | row 9 | C4 | 0.123 | 0.088 | 0.065 | -0.058 (-0.097 to -0.023) |
| delay_3 | row 9 | heldout_erratic | 0.217 | 0.140 | 0.143 | -0.073 (-0.115 to -0.037) |
| delay_3 | row 9 | heldout_chaser | 0.717 | 0.725 | 0.742 | 0.025 (0.000 to 0.052) |
| delay_3 | row 7 | C4 | 0.113 | 0.092 | 0.077 | -0.037 (-0.068 to -0.007) |
| delay_3 | row 7 | heldout_erratic | 0.242 | 0.140 | 0.135 | -0.107 (-0.147 to -0.065) |
| delay_3 | row 7 | heldout_chaser | 0.702 | 0.712 | 0.732 | 0.030 (0.002 to 0.058) |

The effect of the margin alone, predictive minus no margin, has an interval that includes 0 in
all eight comparisons on C4 and `heldout_erratic`. On chasers the margin adds collisions in
every case (1.7 to 3.3 points).

## Reading the numbers

- The exit gate is met: three seeds are trained and compared with row 5.
- **With delayed sensors the predictive shield clearly helps.** Collisions fall from 11% to 7%
  on C4 and from 24% to 14% on `heldout_erratic`. The swaps show the same with unchanged
  policies, so the shield causes it. The delay applies to the detections too. A likely reason
  is that the old shield acts on old ranges, while the predicted limits look ahead.
- **With current sensors there is no clear gain on C4.** Clearance is larger, but the robot
  needs 23% more time and the shield corrects almost four times as many steps as in row 7.
- **Chasers get worse**, by 9 points. A robot that slows down or turns away from a faster
  pursuer is caught anyway. This follows from the shield, since the swaps show it as well.
- **The uncertainty margin has no proven benefit.** The gain comes from the predicted positions.
- Training with the new shield is not clearly better than adding it to the policies of Phase 7.
- The delayed setting was not used for tuning. There are 12 comparisons with row 7 and only
  three training seeds, so Phase 10 has to confirm the result with more seeds.

## Is the LSTM needed?

No. On C4 there are no timeouts, and collisions with obstacles that were seen before and
hidden in the last 0.5 s are at most 1.2% (blind wedge). Both limits are 5%.

## Limits

- The shield is a safeguard and not a guarantee. Predictions can be wrong, obstacles can be
  faster than the robot, and the limits ignore the acceleration limits of the robot.
- Detections come from the true positions with noise, delay and misses. A real detector may
  work worse, which affects this shield more than the old one.
- Only three training seeds, and everything is in 2D.

## Reproduce

```powershell
python scripts/run_ablation.py phase_08
python scripts/evaluate.py (Get-ChildItem runs/phase_08 -Directory).FullName --suites C1 C2 C3 C4 heldout_chaser heldout_erratic --sensors nominal blind_90 delay_3 --workers 6 --out runs/eval_pshield
python scripts/evaluate.py (Get-ChildItem runs/phase_08 -Directory).FullName --suites C4 heldout_chaser heldout_erratic --sensors nominal delay_3 --shields on no_margin --workers 6 --out runs/eval_pshield_swapped
python scripts/evaluate.py (Get-ChildItem runs/phase_07 -Directory).FullName --suites C4 heldout_chaser heldout_erratic --sensors nominal delay_3 --shields predictive no_margin --workers 6 --out runs/eval_nn_shields
```

The tables were then joined.
