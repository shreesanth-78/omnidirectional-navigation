# Learning Omnidirectional Navigation for the Unitree Go2 in Dynamic Environments

A robot dog has to reach a goal while people and objects move around it. This project trains
a neural network that steers the robot safely through that traffic, and measures which
ingredients really help. The result is a
[prediction-aware safe navigation framework](#2-the-proposed-framework) for quadruped robots.

**Current result:** in dense traffic with 8 to 12 moving obstacles the robot reaches its goal
in **95% of episodes** in the 2D simulation it was trained in, up from 80% without the safety
shield and motion prediction and 71% for a baseline that cannot move sideways. On a **walking Go2 in a 3D physics simulator** the same policies
reach **89%**, up from 70%. The real robot has not been used yet.

![The trained policy drives through dense traffic](docs/figures/episode.gif)

*One test episode. The robot (dark blue) can move in any direction. Dotted circles show where
it expects the obstacles to be in one second.*

![The same kind of policy steers a walking Go2](docs/figures/walking.gif)

*The policy steers a walking Go2 in the physics simulator MuJoCo. Orange cylinders are moving
obstacles, the green disc is the goal.*

**More:** [final report](docs/final_report.md) | [slides](docs/slides.pptx) |
[demo videos](#demo-videos) | [trained models](https://github.com/shreesanth-78/omnidirectional-navigation/releases/tag/v1.0)

## Contents

1. [The basics](#1-the-basics)
2. [The proposed framework](#2-the-proposed-framework)
3. [How the system works](#3-how-the-system-works)
4. [The method in depth](#4-the-method-in-depth)
5. [Results](#5-results)
6. [What we learned](#6-what-we-learned)
7. [Limits](#7-limits)
8. [Install and use](#8-install-and-use)
9. [Project structure](#9-project-structure)
10. [Project checklist](#10-project-checklist)
11. [References](#11-references)

## 1. The basics

### The problem

The [Unitree Go2](https://www.unitree.com/go2) is a four-legged robot. Unlike a car, it can
walk forwards, backwards and sideways and turn at the same time. This is called
**omnidirectional** movement. It should help in crowds, because the robot can step aside
without turning first.

The hard part is that obstacles move. A path that is free now may be blocked in a second. The
robot sees only what its sensors measure, the measurements are noisy, and some obstacles
hide behind others.

### The idea

We do not write rules such as "if something is close, turn left". The robot learns by trial
and error in a simulator, which is called **reinforcement learning**. It gets points for
reaching the goal and loses points for collisions. After tens of thousands of attempts it
has learned which movements work.

### Words used in this README

| Word | Meaning |
|---|---|
| Policy | The neural network that decides how the robot moves |
| Observation | The numbers that the policy sees at each step |
| Reward | The points that tell the robot during training how well it does |
| Episode | One attempt, from the start until goal, collision or time limit |
| LiDAR | A laser sensor that measures the distance to surrounding objects |
| PPO | Proximal Policy Optimization, the learning algorithm used here |
| Seed | The starting number of the random generator. Several seeds show how much luck matters |
| Shield | A safety filter that corrects dangerous commands |

## 2. The proposed framework

We propose a **prediction-aware safe navigation framework** for quadruped robots. It joins
three abilities in one system:

| Ability | Question it answers | How |
|---|---|---|
| Omnidirectional learning | How do I get to the goal? | a PPO policy that controls vx, vy and wz together |
| Prediction | Where will the obstacles be? | a tracker and a predictor that look up to 1 second ahead |
| Safety | Is this command safe? | a shield that corrects commands, during training as well as in use |

What characterises the framework:

1. **One picture of the present and the future.** Predicted obstacles are drawn into the same 36
   directions as the LiDAR. The policy reads both in the same form, and the predictor can be
   exchanged without changing the network.
2. **The policy learns together with its shield.** The shield is active during training, each
   correction costs reward, and the policy sees the command that was really executed.
3. **Every part has to prove its value.** Parts are added one at a time and tested with the same
   episodes. A part that does not help, such as the LSTM, is left out.

### The predictive shield

The first shield reacts to where obstacles are **now**. The predictive shield also uses where
they are expected to be, and keeps more distance when the prediction is uncertain. For each
tracked obstacle $j$ and each time $h$ of 0.25, 0.5 and 1.0 seconds:

```math
u_{jh} \cdot (v_x, v_y) \le \frac{\lVert \hat{p}_{jh} \rVert - R_j - r_{\text{safe}} - k\,\sigma_{jh}}{h}
```

Here $\hat{p}_{jh}$ is the predicted position relative to the robot, $u_{jh}$ the direction
toward it, $R_j$ the radius of the obstacle, $\sigma_{jh}$ the uncertainty of the prediction and
$k = 1$ sets how careful the robot is. The limits from the measured distances stay in force.

What the tests with five seeds show ([Phase 8](docs/phase_08_results.md),
[Phase 10](docs/phase_10_results.md)):

- **It clearly helps when the sensors are slow.** With LiDAR data that is 0.3 s old, collisions
  fall from 11% to 6% in dense traffic and from 22% to 15% with erratic obstacles.
- **With current sensors** it keeps more distance, but success in dense traffic stays the same
  and the robot needs about 23% more time.
- **Chasing obstacles catch the robot more often**, in 77% instead of 67% of episodes.
- **It needs good detections.** With 6 times the normal sensor noise or more it does worse than
  the first shield.
- **The benefit comes from the predicted positions.** The uncertainty margin has not shown a
  clear benefit so far (three seeds).

### Status

| Part | Status |
|---|---|
| Omnidirectional policy, shield in training, tracking and prediction | working in 2D simulation, 95% success in dense traffic |
| Predictive shield with uncertainty margin | working in 2D simulation, helps with delayed sensors, fails with very noisy ones, benefit of the margin not shown |
| Test with a walking Go2 in 3D simulation | done in MuJoCo, 89% success in dense traffic without retraining |
| Test on the real robot | not planned in this project |

The building blocks (PPO, control barrier functions, Kalman filter) are established methods, see
the [references](#11-references). The proposal is the way they are combined and the predictive
shield. A systematic comparison with related published work is still to be done.

## 3. How the system works

![Architecture of the system](docs/figures/architecture.png)

Ten times per second:

1. **Sense.** The LiDAR gives the free distance in 36 directions. A tracker follows each
   visible obstacle and estimates its velocity.
2. **Predict.** A predictor estimates where each obstacle will be in 0.25, 0.5 and 1.0 seconds.
3. **Decide.** The policy reads all of this and the goal, and chooses three speeds: forwards
   or backwards (vx), sideways (vy) and turning (wz).
4. **Protect.** The shield reduces speeds that lead toward an obstacle that is close now or
   is expected to be close soon.
5. **Move.** The robot carries out the command. In training this is a simple motion model with a
   delay and speed limits. In the [physics check](#check-with-a-walking-go2) a ready-made
   walking controller moves the legs of a simulated Go2.

![What the robot measures and predicts](docs/figures/sensors.png)

### The simulated world

| Property | Value |
|---|---|
| Arena | 12 m x 12 m with walls |
| Robot | circle of 0.35 m radius, up to 1.0 m/s forwards and 0.5 m/s sideways or backwards |
| Goal | 4 to 9 m away, reached within 0.4 m |
| Obstacles | up to 12 circles of 0.2 to 0.45 m radius, up to 1.5 m/s |
| Time | 0.1 s per step, at most 40 s per episode |
| LiDAR | 5 m range, noise, 2% missed rays |

| Obstacle | Behaviour | In training |
|---|---|---|
| static | does not move | yes |
| orca | walks to random points and avoids others | yes |
| social_force | is pushed away by others, like a pedestrian | yes |
| random_turn | suddenly turns by 90 to 180 degrees | yes |
| stop_and_go | alternates between moving and standing | yes |
| erratic random_turn | turns more often than in training | **no, test only** |
| chaser | steers toward the robot | **no, test only** |

The last two test whether the robot copes with behaviour it has never seen.

## 4. The method in depth

### 4.1 Observation and action

The navigation task is a partially observable decision process. The policy sees 153 numbers:

| Part | Size | Content |
|---|---|---|
| LiDAR | 36 | nearest distance in each 10 degree sector, divided by 5 m |
| Prediction | 108 | the same 36 sectors for the predicted obstacles at 3 future times |
| Goal | 3 | distance, and sine and cosine of the direction |
| Velocity | 3 | current vx, vy, wz |
| Last command | 3 | the command that was really executed, after the shield |

Everything is expressed relative to the robot, so the policy does not depend on where it is in
the arena. The action is a continuous command (vx, vy, wz). The network has two hidden layers
of 256 units. The layout never changes between experiments. Versions without prediction see
zeros in those slots, so they can be compared fairly.

### 4.2 Reward

```math
r_t = r_{\text{goal}} + r_{\text{collision}} + r_{\text{timeout}} + \big[\gamma\,\Phi(s_{t+1}) - \Phi(s_t)\big] - c_{\text{clearance}} - 0.05\,\lVert a_t - a_{t-1}\rVert - 0.45\,\lVert u_{\text{safe}} - u_{\text{raw}}\rVert - 0.01
```

- Goal +10, collision -10, timeout -2.
- **Shaping.** The potential is $\Phi(s) = -0.5 \cdot d_{\text{goal}}$ with $\gamma = 0.99$. Moving closer to
  the goal gives a small reward at once, instead of only at the end. This form is known to
  leave the best behaviour essentially unchanged.
- **Clearance.** A penalty that grows when the robot gets closer than 0.5 m to something.
- **Smoothness.** A penalty for abrupt changes of the action.
- **Shield.** A penalty when the shield has to correct the policy (from Phase 5).

### 4.3 Curriculum

Training starts easy and gets harder when the robot is good enough. One in five episodes
repeats an earlier stage, so that old skills are not forgotten.

| Stage | Obstacles | Speed (m/s) | Success needed to move on |
|---|---|---|---|
| C0 | none | | 95% |
| C1 | 3 to 6, static | 0 | 90% |
| C2 | 3 to 6, slow | 0.3 to 0.6 | 85% |
| C3 | 5 to 8, medium | 0.3 to 1.0 | 80% |
| C4 | 8 to 12, dense and fast | 0.3 to 1.5 | final stage |

### 4.4 Learning algorithm

PPO collects experience with the current policy and improves it in small, limited steps, which
makes training stable. Each run uses 3 million steps in 8 parallel environments, learning rate
0.0003, clip range 0.2 and entropy bonus 0.005. Each version is trained with five seeds. Two
simpler baselines are included: a DQN with five fixed commands, and a PPO that can only drive
forwards and turn.

### 4.5 Memory

A policy that sees only the present could forget an obstacle that is hidden for a moment. We
compared the plain policy with an LSTM, which is a network with memory, and with a stack of the
last 10 observations. Neither helped, even with a blind area or delayed LiDAR. The plain policy
was kept, with fixed limits for memory-related failures. They were reached only in extreme
tests, where the LSTM did not do better either ([details](docs/phase_10_results.md#is-the-lstm-needed)).

### 4.6 Safety shield

The shield is based on control barrier functions. For each LiDAR sector $i$ with direction $n_i$
and distance $d_i$, the speed toward it is limited:

```math
n_i \cdot (v_x, v_y) \le \alpha\,(d_i - r_{\text{safe}}), \qquad \alpha = 2\ \mathrm{s^{-1}},\quad r_{\text{safe}} = 0.6\ \mathrm{m}
```

The closer an obstacle is, the slower the robot may approach it. The command is changed as
little as possible until all 36 limits hold. The shield is active during training, so the
policy learns to work with it. The [predictive shield](#the-predictive-shield) adds limits for
the predicted positions of the obstacles. Both are strong safeguards and not guarantees,
because predictions can be wrong and obstacles can be faster than the robot.

### 4.7 Tracking and prediction

1. **Detection.** Simulated detections with 5 cm noise and 5% misses. Hidden obstacles are not
   detected.
2. **Tracking.** A Kalman filter for each obstacle estimates position and velocity. An obstacle
   that disappears is remembered for one second.
3. **Prediction.** Four predictors can be compared:

| Predictor | How it works |
|---|---|
| standing still | reference that ignores motion |
| constant velocity | each obstacle keeps its speed and direction |
| learned | a small network reads one second of history and corrects the constant-velocity guess. It also estimates its own uncertainty |
| oracle | looks into the simulator's future. Used only for tests, never for training |

The predicted circles are drawn into the same 36 sectors as the LiDAR, so the policy sees
"future LiDAR images".

### 4.8 How we test

- 200 fixed episodes per policy and test, with seeds that are never used in training.
- Five training seeds per version, and 95% intervals that cover seeds and episodes.
- Sweeps over sensor noise, blind area, sensor delay and how often obstacles turn.
- Every run stores its settings, seed and git commit. Results that did not help are reported too.

## 5. Results

![Success rate of each version](docs/figures/results.png)

All versions were trained with five seeds and the same number of steps
([Phase 10](docs/phase_10_results.md), [all tables](docs/results/phase_10/tables.md)).

| Version | Dense traffic (C4) | Erratic obstacles | Chasing obstacles | Details |
|---|---|---|---|---|
| DQN with five fixed commands (baseline) | 32% | 32% | 2% | [Phase 2](docs/baseline_results.md) |
| PPO without sideways motion (baseline) | 71% | 61% | 19% | [Phase 2](docs/baseline_results.md) |
| Omnidirectional PPO | 80% | 70% | 30% | [Phase 3](docs/phase_03_results.md) |
| with LSTM memory | 74% | 65% | 24% | [Phase 4](docs/phase_04_results.md) |
| with shield | 86% | 78% | 29% | [Phase 5](docs/phase_05_results.md) |
| with shield and constant-velocity prediction | 94% | 87% | 30% | [Phase 6](docs/phase_06_results.md) |
| with shield and learned prediction | **95%** | 88% | **33%** | [Phase 7](docs/phase_07_results.md) |
| with predictive shield and learned prediction | **95%** | **90%** | 23% | [Phase 8](docs/phase_08_results.md) |
| *learned prediction replaced by the true future (oracle)* | *95%* | *91%* | *34%* | [Phase 7](docs/phase_07_results.md) |

The documents of the single phases show the results with the three seeds available then.

### When the sensors get worse

![Success under growing disturbances](docs/figures/sweeps.png)

*Dense traffic, except on the right, where all obstacles turn at random. The vertical axis starts at
45%.*

- **Old data:** the predictive shield is clearly best when the sensors are 0.3 s late or more.
- **Noisy data:** it is also the most sensitive. At 10 times the normal noise it falls to 59%,
  below the version without any prediction (83%).
- **Blind area:** up to 90 degrees behind the robot costs very little.

![Prediction error](docs/figures/prediction_error.png)

### Demo videos

![Three versions in the same scene](docs/videos/comparison.gif)

*Dense traffic, the same scene for all three versions.*

![Three versions with late sensors](docs/videos/delay.gif)

*Sensors that are 0.3 s late.*

![Three versions caught by chasing obstacles](docs/videos/chasers.gif)

*Chasing obstacles catch all three versions.*

These episodes were picked to show strengths and weaknesses. How often each version succeeds is in the
tables above. The videos are also part of the
[release](https://github.com/shreesanth-78/omnidirectional-navigation/releases/tag/v1.0) as MP4 files.

### Check with a walking Go2

The policies were trained with a simple motion model. In this check they steer a Go2 that
walks on simulated legs in MuJoCo, without any retraining. A ready-made walking controller
turns the speed commands into leg movements ([Phase 9](docs/phase_09_results.md)).

| Version, 3 seeds, 100 episodes each | C4, 2D | C4, walking | Erratic, 2D | Erratic, walking |
|---|---|---|---|---|
| Omnidirectional PPO | 79% | 70% | 72% | 67% |
| with shield | 87% | 78% | 83% | 69% |
| with shield and learned prediction | 97% | 87% | 89% | 80% |
| with predictive shield and learned prediction | 95% | 89% | 91% | 81% |

The order of the versions is nearly the same as in 2D, and the robot never fell. The lower
success probably comes from the walking itself: the robot reaches only about two thirds of the
commanded sideways speed and hardly reacts to very small commands.

## 6. What we learned

- **Learning needs guidance.** Without both shaping and curriculum the robot reaches the goal in
  only 13% of C4 episodes. Either one alone is enough.
- **Moving in all directions helps.** It adds 9 points in dense traffic over a robot that can only
  drive forwards and turn.
- **Memory did not help.** With five seeds the LSTM is clearly worse than the plain policy.
- **The shield cut collisions** in dense traffic from 20% to 14%.
- **Prediction more than halved the rest**, from 14% to 5%. The robot avoids obstacles earlier
  and needs the shield less often.
- **A better predictor did not make a clearly better robot.** The learned predictor is 7% more
  accurate in dense traffic, but success stays about the same. Even the true future does not
  help there. It does help when the sensors are slow.
- **Looking ahead in the shield pays off when sensors are slow.** With current sensors it only
  makes the robot more careful and slower, and with very noisy detections it does harm.
- **Chasing obstacles remain unsolved.** Two thirds to three quarters of these episodes end in a
  collision, and the predictive shield makes it worse because the robot slows down.
  Chasers can be faster than the robot and are never seen in training.
- **The 2D simulation ranks the versions well but is too optimistic.** A walking robot loses 6 to
  10 points in dense traffic.

## 7. Limits

- Training and most tests use a 2D simulation in which the robot is a circle with a simple motion
  model. The check in MuJoCo makes only the walking physical, not the sensors and obstacles.
- Nothing was tested on the real robot.
- Detections come from the true obstacle positions with added noise, not from the LiDAR scan. A
  real detector will make more mistakes.
- The speed limits are assumed values. The walking controller of the check does not reach all of
  them, above all sideways.
- Five training seeds per version, three in the walking check. Small differences may be luck.
- The policies never saw strong noise, long delays or large blind areas in training.

## 8. Install and use

You need Windows with Python 3.13. A graphics card is only needed for the LSTM. Run these
commands in PowerShell:

```powershell
git clone https://github.com/shreesanth-78/omnidirectional-navigation
cd omnidirectional-navigation
python -m venv omni_nav
.\omni_nav\Scripts\Activate.ps1
pip install -r requirements.txt
```

Check the setup:

```powershell
pytest
```

### Use the trained models

The [release](https://github.com/shreesanth-78/omnidirectional-navigation/releases/tag/v1.0) has the 40
trained policies and the predictor (94 MB). Unpack them in the project folder:

```powershell
Invoke-WebRequest https://github.com/shreesanth-78/omnidirectional-navigation/releases/download/v1.0/go2-nav-models.zip -OutFile go2-nav-models.zip
Expand-Archive go2-nav-models.zip -DestinationPath .
```

Test the best version in dense traffic, which takes a few minutes:

```powershell
python scripts/evaluate.py runs/phase_08/pshield_seed0 --suites C4 --out runs/evaluation
```

Repeat the full evaluation of all nine versions (about 100 minutes), then make the tables and plots:

```powershell
python scripts/evaluate_all.py --workers 5
python scripts/make_results.py
```

The success rates should match [the published tables](docs/results/phase_10/tables.md). Other versions
of the packages or another processor can change single episodes.

### Train from the start

Train and evaluate the policy with constant-velocity prediction:

```powershell
python scripts/run_ablation.py phase_06 --workers 3
python scripts/evaluate.py runs/phase_06/cv_seed0 --suites C4 heldout_erratic heldout_chaser --out runs/evaluation
```

Train the learned predictor and then the policy that uses it:

```powershell
python scripts/train_predictor.py runs/phase_06/cv_seed0 runs/phase_06/cv_seed1 runs/phase_06/cv_seed2
python scripts/run_ablation.py phase_07 --workers 3
```

### Walking robot, figures and videos

Test policies on the walking Go2. The first command downloads the robot model and the walking
controller, about 30 MB:

```powershell
python scripts/fetch_go2.py
python scripts/evaluate_physics.py runs/phase_07/nn_seed0 --suites C4
```

Three runs in parallel take about 80 minutes on a laptop with 8 cores. An interrupted run
continues when the same command is started again. The seeds of the final comparison are trained
with `phase_03` to `phase_08` first and then `phase_10`, which took about 11 hours:

```powershell
python scripts/run_ablation.py phase_10 --workers 3
```

Draw the figures and videos of this page:

```powershell
python scripts/make_figures.py
python scripts/make_videos.py
```

## 9. Project structure

```
go2_nav/                 the simulator and all building blocks
  envs/go2_nav_2d.py     the environment (Gymnasium)
  envs/go2_nav_walking.py  the same task with a walking robot
  physics.py             walking Go2 in MuJoCo
  config.py              all settings
  spaces.py              observation and action layout
  lidar.py               LiDAR model
  obstacles.py           obstacle behaviours
  rewards.py             reward terms
  curriculum.py          stages and promotion rules
  shield.py              safety shield
  tracking.py            detections and Kalman tracker
  predictor.py           learned predictor and oracle
  wrappers.py            baselines, prediction input, frame stack
  policies.py            faster LSTM policy
scripts/                 train, evaluate, draw figures and make videos
tests/                   automatic tests
configs/                 example settings
docs/                    final report, slides, plan, results of each phase, figures, videos
```

## 10. Project checklist

**Preparation**

- [x] **Phase 0: setup.** Python environment, repository, first tests
- [x] **Phase 1: simulator.** Arena, LiDAR, obstacles, reward, tests ([notes](docs/env_notes.md))
- [x] **Phase 2: baselines.** DQN and PPO without sideways motion ([results](docs/baseline_results.md))

**Learning to navigate**

- [x] **Phase 3: omnidirectional PPO.** Effect of shaping and curriculum ([results](docs/phase_03_results.md))
- [x] **Phase 4: memory.** LSTM and frame stack, no benefit found ([results](docs/phase_04_results.md))

**Safety and prediction**

- [x] **Phase 5: safety shield.** Trained with the shield switched on ([results](docs/phase_05_results.md))
- [x] **Phase 6: tracking and prediction.** Kalman tracker, constant velocity ([results](docs/phase_06_results.md))
- [x] **Phase 7: learned predictor and oracle.** Fair comparison with constant velocity ([results](docs/phase_07_results.md))
- [x] **Phase 8: predictive shield.** The shield also uses predicted positions and their uncertainty ([results](docs/phase_08_results.md))

**Validation and release**

- [x] **Phase 9: physics check.** Policies steer a walking Go2 in MuJoCo ([results](docs/phase_09_results.md))
- [x] **Phase 10: full experiments.** Five seeds, all versions compared, sweeps over noise, delay and blind areas ([results](docs/phase_10_results.md))
- [x] **Phase 11: report and release.** Final report, slides, demo videos, trained models, version 1.0 ([report](docs/final_report.md))

The full plan with the exit condition of each phase is in
[docs/PROJECT_PLAN.md](docs/PROJECT_PLAN.md).

## 11. References

- K. Zhu, M. Hayashibe, IEEE Transactions on Industrial Electronics, 2023. The DQN actions are
  adapted from a comparison baseline in this paper.
- J. Schulman et al., *Proximal Policy Optimization Algorithms*, arXiv:1707.06347, 2017.
- A. Y. Ng, D. Harada, S. Russell, *Policy Invariance Under Reward Transformations*, ICML 1999.
- A. D. Ames et al., *Control Barrier Function Based Quadratic Programs for Safety Critical
  Systems*, IEEE Transactions on Automatic Control, 2017.
- J. van den Berg et al., *Reciprocal n-Body Collision Avoidance*, 2011. The orca obstacles use a
  simplified version.
- D. Helbing, P. Molnár, *Social Force Model for Pedestrian Dynamics*, Physical Review E, 1995.
- [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3) and
  [Gymnasium](https://github.com/Farama-Foundation/Gymnasium) are used for training and
  simulation.
- [MuJoCo](https://github.com/google-deepmind/mujoco) with the Go2 model of
  [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) and a walking controller
  from [rl_sar](https://github.com/fan-ziqi/rl_sar) are used for the physics check.

## License

[MIT](LICENSE)
