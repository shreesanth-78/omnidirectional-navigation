# Learning Omnidirectional Navigation for the Unitree Go2 in Dynamic Environments

Final report, version 1.0. Slides: [slides.pptx](slides.pptx). Every number comes from the tables in
[results](results).

## Summary

A quadruped robot has to reach a goal between moving obstacles. We combine a policy trained with
reinforcement learning that moves in all directions, a predictor for the obstacles and a safety
shield that corrects commands, also during training. We call the combination a
**prediction-aware safe navigation framework** and measure what each part adds.

- With 8 to 12 moving obstacles the robot reaches the goal in **95%** of the episodes in 2D
  simulation. A DQN baseline reaches 32% and a PPO baseline without sideways motion 71%.
- Moving in all directions, the shield and the predictions each give a clear improvement.
- A shield that also uses the predictions clearly helps when the sensors are late. With good sensors
  it adds nothing clear, and with very noisy detections or chasing obstacles it does harm.
- On a walking Go2 in the physics simulator MuJoCo the same policies reach **89%** without retraining.
- Nothing was tested on the real robot.

## 1. Problem

The robot sees distances in 36 directions up to 5 m and noisy positions of the obstacles it can see.
It chooses a forward, sideways and turning speed ten times per second. An episode ends at the
goal, at a collision or after 40 s. The full description of the simulator is in the
[README](../README.md#4-how-the-system-works) and the [notes](env_notes.md).

## 2. Method

![Architecture](figures/architecture.png)

| Part | What it does | Details |
|---|---|---|
| Policy | PPO, two layers of 256 units, 153 inputs, 3 continuous speeds, trained on five stages from an empty arena to dense traffic | [Phase 3](phase_03_results.md) |
| Shield | limits the speed toward every measured obstacle, based on control barrier functions. Active in training | [Phase 5](phase_05_results.md) |
| Tracker and predictor | Kalman filter, then constant velocity or a small network that corrects it and reports its uncertainty | [Phase 6](phase_06_results.md), [Phase 7](phase_07_results.md) |
| Predictive shield | also limits the speed toward the predicted positions 0.25, 0.5 and 1 s ahead, with a margin for the uncertainty | [Phase 8](phase_08_results.md) |

## 3. Experiments

- Nine versions (rows). Each one is trained with five seeds and 3 million steps. Row 8 is row 7
  tested with the true future.
- 200 fixed test episodes for each run in 24 conditions, 216,000 episodes in total. Test seeds are
  never used in training.
- Two kinds of obstacles appear only in tests: very erratic ones and ones that chase the robot.
- 95% intervals resample training seeds and episodes. A difference is called clear if its interval
  does not include 0. There is no correction for the number of comparisons.

## 4. Results

![Success of all versions](figures/results.png)

| Row | Version | Dense traffic (C4) | Erratic | Chasers |
|---|---|---|---|---|
| 1 | DQN, five fixed commands | 31.6 | 32.2 | 1.7 |
| 2 | PPO without sideways motion | 70.6 | 60.6 | 19.4 |
| 3 | Omnidirectional PPO | 79.9 | 69.6 | 30.2 |
| 4 | row 3 with LSTM | 74.1 | 64.7 | 24.3 |
| 5 | row 3 with shield | 86.1 | 77.8 | 29.2 |
| 6 | row 5 with constant-velocity prediction | 93.7 | 86.7 | 29.7 |
| 7 | row 5 with learned prediction | 94.8 | 88.0 | 33.4 |
| 8 | row 7 with the true future (reference) | 94.7 | 91.0 | 33.7 |
| 9 | row 7 with predictive shield | 95.3 | 90.1 | 23.4 |

*Success in percent. All intervals: [tables.md](results/phase_10/tables.md).*

### What helps

| Change | Gain on C4 in points |
|---|---|
| moving in all directions (row 3 minus 2) | +9.3 (5.3 to 13.2) |
| shield (row 5 minus 3) | +6.2 (3.2 to 9.3) |
| learned prediction (row 7 minus 5) | +8.7 (6.1 to 11.4) |

Shaping or curriculum is needed too. Without both, the robot reaches the goal in only 13% of the C4
episodes (three seeds). Either one alone is enough.

### What does not help

- **LSTM memory** is clearly worse than the plain policy, by 5.8 points (2.0 to 9.8).
- **The learned predictor** has 7% less error on C4 than constant velocity, but the robot is not
  clearly better with it.
- **The uncertainty margin** of the predictive shield showed no clear benefit (three seeds).

### When the sensors get worse

![Sweeps](figures/sweeps.png)

- **Late sensors.** With 0.3 s delay the predictive shield reaches 93.3% on C4 against 89.0% for row
  7, a gain of 4.3 points (1.5 to 7.3). On erratic obstacles the gain is 7.3 points (3.1 to 11.5).
- **Noisy sensors.** At 10 times the normal noise the predictive shield falls to 58.8%, row 7 to 81.1%
  and the simple shield only to 83.0%. Wrong positions make the shield block the robot.
- **Blind area.** Up to 90 degrees behind the robot costs very little.

### Walking robot

| Version, three seeds | C4 in 2D | C4 walking |
|---|---|---|
| Omnidirectional PPO | 79% | 70% |
| with shield | 87% | 78% |
| with learned prediction | 97% | 87% |
| with predictive shield | 95% | 89% |

The robot never fell in 8,100 episodes. It reaches only about two thirds of the commanded sideways
speed, which probably causes most of the loss. See [Phase 9](phase_09_results.md).

## 5. What is new and what is not

PPO, control barrier functions, Kalman filters and motion prediction are established methods. The
contribution of this project is their combination, the predictive shield with one limit for every
predicted obstacle, and an evaluation that measures each part, including where it fails. **We have
not compared the framework systematically with published work,** so we do not claim that no one has
built something similar.

## 6. Limits

- Training and most tests are in 2D. The physics check makes only the walking physical.
- No test on the real robot. The speed limits are assumed values.
- Detections come from the true positions with added errors. A real detector will be worse, and
  the noise sweep shows that this matters.
- The shield is a safeguard and not a guarantee.
- Chasing obstacles stay unsolved. The best version reaches a third of the goals.
- Five seeds are few, and the settings of DQN were not tuned for the hard stages.

## 7. Next steps

1. Train with noise and delay, and reduce the influence of the predictions when they are uncertain.
2. Train with chasing obstacles and allow the shield to escape instead of slowing down.
3. Detect obstacles from the LiDAR scan instead of using the true positions.
4. Compare with published methods in a common benchmark.
5. Test on the real Go2, first at low speed and with soft obstacles.

## 8. Reproduce

The steps are in the README: [install](../README.md#9-install-and-first-run),
[simulate the Go2 in MuJoCo](../README.md#10-simulate-the-go2-in-mujoco-step-by-step) and
[repeat the experiments](../README.md#11-train-and-repeat-the-experiments). The trained models are in the
[release v1.0](https://github.com/shreesanth-78/omnidirectional-navigation/releases/tag/v1.0). With them
the evaluation runs without training.
