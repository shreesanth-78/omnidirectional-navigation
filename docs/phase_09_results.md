# Physics check with a walking Go2 (Phase 9)

The policies were trained in a 2D model in which the robot is a circle that follows its
speed command with a short lag. Here the same policies, without any retraining, steer a Go2
that walks on simulated legs in MuJoCo.

## Setup

- **Simulator.** MuJoCo 3.10 instead of Isaac Lab from the plan. Current Isaac Sim versions ask
  for at least 32 GB of memory and 16 GB of graphics memory, the laptop has 16 and 8 GB.
- **Robot.** The Go2 model of MuJoCo Menagerie on a flat floor, simulated 400 times per second.
- **Walking controller.** Two trained controllers from the rl_sar project were compared with
  constant commands before any navigation test. `robot_lab` was chosen, because `himloco`
  hardly turns on the spot. It runs 50 times per second and is not changed.
- **Bridge.** The navigation policy and the shield run 10 times per second as before. The
  executed command goes to the walking controller, and position, heading and mean velocity of
  the last 0.1 s come back.
- **Same as in 2D.** Obstacles, LiDAR, detections, limits, episode seeds and the end of an
  episode. The obstacles are not solid in MuJoCo. A collision is a contact of the robot
  circle (0.35 m) with an obstacle or a wall. A fall also counts as a failure.
- **Joint damping.** The published robot model has a joint damping of 2 Nms/rad, which slows the
  legs. The tests were repeated with 0.1 to see how much depends on this value.

Rows 3, 5 and 9 with three training seeds each and 100 fixed episodes per seed and suite. Row
7 was added to separate the effect of the prediction from that of the predictive shield. The
2D results of rows 3, 5 and 9 are identical to the published ones. Tables:
[summary.csv](results/phase_09/summary.csv), [episodes.csv](results/phase_09/episodes.csv) and
[tracking.csv](results/phase_09/tracking.csv).

## How well does the robot follow commands?

Mean velocity over 3 s after 1.5 s of walking, `robot_lab`, in m/s and rad/s.

| Command | Published damping | Low damping |
|---|---|---|
| forwards 1.0 | 0.92 | 0.90 |
| forwards 0.6 | 0.54 | 0.54 |
| forwards 0.3 | 0.18 | 0.20 |
| forwards 0.1 | 0.02 | 0.02 |
| backwards 0.5 | 0.31 | 0.39 |
| left 0.5 | 0.32 | 0.44 |
| right 0.5 | 0.31 | 0.40 |
| turn left 1.0 | 0.97 | 0.96 |
| turn right 1.0 | 0.94 | 0.95 |

The robot also turns slowly (about 0.1 rad/s) when it should not turn.

Mean difference between command and velocity in C4 episodes, which includes the lag:

| Robot | vx (m/s) | vy (m/s) | wz (rad/s) |
|---|---|---|---|
| 2D model, row 9 | 0.07 | 0.04 | 0.11 |
| walking, row 3 | 0.22 | 0.21 | 0.24 |
| walking, row 5 | 0.23 | 0.21 | 0.24 |
| walking, row 9 | 0.20 | 0.20 | 0.24 |
| walking with low damping, row 9 | 0.16 | 0.10 | 0.15 |

## Success

Mean over three training seeds with a 95% interval that resamples seeds and episodes.

| Suite | Row | 2D model | Walking | Walking, low damping |
|---|---|---|---|---|
| C2 | 3, PPO | 0.977 (0.950 to 1.000) | 0.963 (0.930 to 0.987) | 0.990 (0.967 to 1.000) |
| C2 | 5, shield | 0.993 (0.980 to 1.000) | 0.990 (0.967 to 1.000) | 0.993 (0.977 to 1.000) |
| C2 | 9, predictive shield | 1.000 (1.000 to 1.000) | 1.000 (1.000 to 1.000) | 1.000 (1.000 to 1.000) |
| C4 | 3, PPO | 0.790 (0.737 to 0.840) | 0.700 (0.637 to 0.767) | 0.763 (0.707 to 0.817) |
| C4 | 5, shield | 0.870 (0.830 to 0.910) | 0.783 (0.730 to 0.833) | 0.830 (0.783 to 0.873) |
| C4 | 7, learned prediction | 0.967 | 0.867 | not run |
| C4 | 9, predictive shield | 0.950 (0.923 to 0.973) | 0.893 (0.857 to 0.930) | 0.937 (0.900 to 0.967) |
| heldout_erratic | 3, PPO | 0.720 (0.667 to 0.770) | 0.670 (0.613 to 0.727) | 0.710 (0.630 to 0.787) |
| heldout_erratic | 5, shield | 0.827 (0.783 to 0.870) | 0.693 (0.637 to 0.747) | 0.803 (0.747 to 0.857) |
| heldout_erratic | 7, learned prediction | 0.893 | 0.797 | not run |
| heldout_erratic | 9, predictive shield | 0.910 (0.863 to 0.950) | 0.807 (0.750 to 0.860) | 0.867 (0.817 to 0.913) |
| heldout_chaser | 3, PPO | 0.250 (0.197 to 0.303) | 0.130 (0.090 to 0.170) | 0.180 (0.133 to 0.230) |
| heldout_chaser | 5, shield | 0.247 (0.187 to 0.310) | 0.127 (0.083 to 0.177) | 0.177 (0.133 to 0.220) |
| heldout_chaser | 7, learned prediction | 0.290 | 0.153 | not run |
| heldout_chaser | 9, predictive shield | 0.187 (0.143 to 0.233) | 0.120 (0.077 to 0.163) | 0.153 (0.097 to 0.207) |

Differences in success on the walking robot, published damping:

| Suite | Row 5 minus 3 | Row 7 minus 5 | Row 9 minus 7 | Row 9 minus 3 |
|---|---|---|---|---|
| C4 | 0.083 (0.017 to 0.150) | 0.083 (0.017 to 0.147) | 0.027 (-0.033 to 0.087) | 0.193 (0.120 to 0.263) |
| heldout_erratic | 0.023 (-0.030 to 0.080) | 0.103 (0.040 to 0.167) | 0.010 (-0.067 to 0.083) | 0.137 (0.060 to 0.213) |
| heldout_chaser | -0.003 (-0.047 to 0.037) | 0.027 (-0.013 to 0.070) | -0.033 (-0.077 to 0.007) | -0.010 (-0.053 to 0.033) |

The robot did not fall in any of the 8,100 walking episodes, and one episode ended in a timeout.

## Reading the numbers

- The exit gate is met: success rate and command error are measured for rows 3, 5 and 9.
- **The commands work with a walking robot.** Without retraining, row 9 reaches the goal in 89%
  of the C4 episodes, against 70% for plain PPO.
- **The order of rows 3, 5 and 9 is the same as in 2D** in C2, C4 and `heldout_erratic`. The
  comparisons in the 2D model are therefore a useful guide, the absolute numbers are too high.
- **Walking costs success.** On C4 the loss is 6 to 10 points and the episodes last a
  fifth to a quarter longer. With low joint damping the loss is 1 to 4 points for rows 3, 5 and 9.
- **Prediction gives a clear gain here too. The predictive shield does not add a clear one** over
  row 7 with current sensors, as in Phase 8. Delayed sensors were not tested here.
- The likely cause of the loss is the motion: the robot walks sideways at about two thirds of
  the commanded speed and hardly reacts to small commands.
- Chasers stay unsolved, with 85 to 88% collisions.

## Limits

- This is a check between two simulators and not a test on the real robot. The floor is flat, and
  the walking controller gets exact joint and body measurements without delay.
- Only the motion is physical. LiDAR, detections and obstacles are still the 2D models, and
  touching an obstacle has no physical effect.
- One walking controller. The result depends on it and on the joint damping of the model.
- The policies were not adapted. Training with the measured command errors could close part of
  the gap. This was not tried.

## Reproduce

```powershell
python scripts/fetch_go2.py
python scripts/evaluate_physics.py --tracking robot_lab himloco --simulators walking walking_low_damping --out runs/physics_tracking
python scripts/evaluate_physics.py runs/phase_03/full_seed0 runs/phase_03/full_seed1 runs/phase_03/full_seed2 runs/phase_05/shield_seed0 runs/phase_05/shield_seed1 runs/phase_05/shield_seed2 runs/phase_08/pshield_seed0 runs/phase_08/pshield_seed1 runs/phase_08/pshield_seed2 --suites C2 C4 heldout_erratic heldout_chaser --simulators 2d walking walking_low_damping --workers 8 --out runs/physics
python scripts/evaluate_physics.py runs/phase_07/nn_seed0 runs/phase_07/nn_seed1 runs/phase_07/nn_seed2 --suites C4 heldout_erratic heldout_chaser --workers 8 --out runs/physics_row7
```
