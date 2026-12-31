# Learning Omnidirectional Navigation for the Unitree Go2 in Dynamic Environments

A robot dog has to reach a goal while people and objects move around it. This project trains
a neural network that steers the robot safely through that traffic, and measures which
ingredients really help. The result is a
[prediction-aware safe navigation framework](#3-the-proposed-framework) for quadruped robots.

![The trained policy steers a walking Go2 in MuJoCo](docs/videos/mujoco.gif)

*The trained policy steers a simulated Go2 in MuJoCo. Orange cylinders are moving obstacles, the light
orange discs show where the robot expects them in one second, and the green disc is the goal.*

**Main result:** in dense traffic with 8 to 12 moving obstacles the robot reaches its goal in **95% of
episodes** in 2D simulation. A baseline that cannot move sideways reaches 71%. On a **walking Go2
in the MuJoCo physics simulator** the same policies reach **89%**. The real robot has not been used.

## Where to start

| You are | Read this |
|---|---|
| new to the topic | [Project at a glance](#1-project-at-a-glance), then [The basics](#2-the-basics) |
| a teammate who wants to run it | [Install and first run](#9-install-and-first-run), then [Simulate the Go2 in MuJoCo](#10-simulate-the-go2-in-mujoco-step-by-step) |
| the project guide or a reviewer | [Framework](#3-the-proposed-framework), [Results](#6-results), [Limits and future gaps](#8-limits-and-future-gaps), [final report](docs/final_report.md) |
| going to continue the work | [Method](#5-the-method-in-depth), [Train and repeat the experiments](#11-train-and-repeat-the-experiments), [Future gaps](#future-gaps) |

**More:** [final report](docs/final_report.md) | [slides](docs/slides.pptx) | [demo videos](#demo-videos) |
[trained models](https://github.com/shreesanth-78/omnidirectional-navigation/releases/tag/v1.0)

## Contents

1. [Project at a glance](#1-project-at-a-glance)
2. [The basics](#2-the-basics)
3. [The proposed framework](#3-the-proposed-framework)
4. [How the system works](#4-how-the-system-works)
5. [The method in depth](#5-the-method-in-depth)
6. [Results](#6-results)
7. [What we learned](#7-what-we-learned)
8. [Limits and future gaps](#8-limits-and-future-gaps)
9. [Install and first run](#9-install-and-first-run)
10. [Simulate the Go2 in MuJoCo, step by step](#10-simulate-the-go2-in-mujoco-step-by-step)
11. [Train and repeat the experiments](#11-train-and-repeat-the-experiments)
12. [Problems and solutions](#12-problems-and-solutions)
13. [Project structure](#13-project-structure)
14. [Project checklist](#14-project-checklist)
15. [References](#15-references)

## 1. Project at a glance

| Question | Answer |
|---|---|
| What is the goal? | A four-legged robot walks to a target without touching moving obstacles |
| What is the input? | Distances from a simulated LiDAR, noisy positions of visible obstacles, the goal and the robot's own speed |
| What is the output? | Three speeds, ten times per second: forwards or backwards, sideways, turning |
| How does it learn? | By trial and error in a simulator (reinforcement learning with PPO), 3 million steps per policy |
| What makes it safe? | A shield checks every command and slows the robot down near obstacles. It is a safeguard, not a guarantee |
| What is special? | Prediction, a learned policy and the shield work together, and the effect of each part is measured |
| Where was it tested? | In our own 2D simulator and on a walking Go2 in MuJoCo. Not on the real robot |

### The questions we asked

| Question | Answer from the experiments |
|---|---|
| Does moving in all directions help? | **Yes**, 9 points more success in dense traffic |
| Does a safety shield help? | **Yes**, 6 points |
| Does predicting the obstacles help? | **Yes**, another 9 points |
| Does memory (LSTM) help? | **No**, it is 6 points worse in our setup |
| Is a learned predictor better than a simple one? | **Not clearly**. Its predictions are 7% more accurate, but the robot does not get clearly better |
| Should the shield look ahead too? | **It depends.** Clearly better with late sensors, no clear gain with good ones, worse with very noisy ones and against chasers |

### Status

| Part | Status |
|---|---|
| Omnidirectional policy, shield in training, tracking and prediction | working in 2D simulation, 95% success in dense traffic |
| Predictive shield with uncertainty margin | working in 2D simulation, helps with delayed sensors, fails with very noisy ones, benefit of the margin not shown |
| Walking Go2 in MuJoCo | working, 89% success in dense traffic without retraining |
| Real robot | not tested |

## 2. The basics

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
| Action or command | The three speeds that the policy chooses: vx (forwards), vy (sideways), wz (turning) |
| Reward | The points that tell the robot during training how well it does |
| Episode | One attempt, from the start until goal, collision or time limit |
| LiDAR | A laser sensor that measures the distance to surrounding objects |
| PPO | Proximal Policy Optimization, the learning algorithm used here |
| DQN | Deep Q-Network, an older algorithm that picks one of a few fixed commands. Used as a baseline |
| Baseline | A simpler method that we compare with |
| LSTM | A neural network with memory |
| Kalman filter | A standard method that estimates position and speed from noisy measurements |
| Shield | A safety filter that corrects dangerous commands |
| Seed | The starting number of the random generator. Several seeds show how much luck matters |
| Point | One percentage point, for example from 80% to 86% is 6 points |
| MuJoCo | A free physics simulator that computes forces, contacts and joints |

### Questions people ask

- **Why train in 2D and not in MuJoCo?** The 2D simulator is much faster, and each policy needs millions of
  steps. The check in MuJoCo shows that the result carries over to a walking robot, with some loss.
- **Does the policy move the legs?** No. It only chooses the speeds. A ready-made controller moves the legs.
- **Is the method new?** The building blocks are known. The combination and the predictive shield are our
  proposal. A systematic comparison with published work is still open.
- **Can it run on a real Go2 now?** No. It would need real obstacle detection, a connection to the robot and
  careful safety tests first.

## 3. The proposed framework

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

The building blocks (PPO, control barrier functions, Kalman filter) are established methods, see
the [references](#15-references). The proposal is the way they are combined and the predictive
shield. A systematic comparison with related published work is still to be done.

## 4. How the system works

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

## 5. The method in depth

### 5.1 Observation and action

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

### 5.2 Reward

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

### 5.3 Curriculum

Training starts easy and gets harder when the robot is good enough. One in five episodes
repeats an earlier stage, so that old skills are not forgotten.

| Stage | Obstacles | Speed (m/s) | Success needed to move on |
|---|---|---|---|
| C0 | none | | 95% |
| C1 | 3 to 6, static | 0 | 90% |
| C2 | 3 to 6, slow | 0.3 to 0.6 | 85% |
| C3 | 5 to 8, medium | 0.3 to 1.0 | 80% |
| C4 | 8 to 12, dense and fast | 0.3 to 1.5 | final stage |

### 5.4 Learning algorithm

PPO collects experience with the current policy and improves it in small, limited steps, which
makes training stable. Each run uses 3 million steps in 8 parallel environments, learning rate
0.0003, clip range 0.2 and entropy bonus 0.005. Each version is trained with five seeds. Two
simpler baselines are included: a DQN with five fixed commands, and a PPO that can only drive
forwards and turn.

### 5.5 Memory

A policy that sees only the present could forget an obstacle that is hidden for a moment. We
compared the plain policy with an LSTM, which is a network with memory, and with a stack of the
last 10 observations. Neither helped, even with a blind area or delayed LiDAR. The plain policy
was kept, with fixed limits for memory-related failures. They were reached only in extreme
tests, where the LSTM did not do better either ([details](docs/phase_10_results.md#is-the-lstm-needed)).

### 5.6 Safety shield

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

### 5.7 Tracking and prediction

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

### 5.8 How we test

- 200 fixed episodes per policy and test, with seeds that are never used in training.
- Five training seeds per version, and 95% intervals that cover seeds and episodes.
- Sweeps over sensor noise, blind area, sensor delay and how often obstacles turn.
- Every run stores its settings, seed and git commit. Results that did not help are reported too.

## 6. Results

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

## 7. What we learned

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

## 8. Limits and future gaps

### Limits of the current work

- Training and most tests use a 2D simulation in which the robot is a circle with a simple motion
  model. The check in MuJoCo makes only the walking physical, not the sensors and obstacles.
- Nothing was tested on the real robot.
- Detections come from the true obstacle positions with added noise, not from the LiDAR scan. A
  real detector will make more mistakes.
- The speed limits are assumed values. The walking controller of the check does not reach all of
  them, above all sideways.
- Five training seeds per version, three in the walking check. Small differences may be luck.
- The policies never saw strong noise, long delays or large blind areas in training.

### Future gaps

These gaps are open. They are good starting points for the next project, roughly in order of importance.

| Gap | What we know today | How it could be closed |
|---|---|---|
| **Real robot** | everything is simulation | test on a Go2 at low speed with soft obstacles, a person at the stop button, and measured speed limits |
| **Real perception** | the simulator gives obstacle positions with small errors | detect and track obstacles from the LiDAR point cloud, then repeat all tests |
| **Noisy detections** | at 10 times the noise the predictive shield falls from 95% to 59% | train with noise, and let the shield trust predictions less when they are uncertain |
| **Chasing obstacles** | the best version reaches only a third of the goals | train with chasers, and let the robot escape instead of slowing down |
| **Walking and navigation apart** | the robot reaches only two thirds of the commanded sideways speed, success falls by 6 to 10 points | train the policy with the measured walking errors, or directly in the physics simulator |
| **Comparison with published methods** | only our own baselines were compared, so we cannot say that the framework beats other work | run published crowd navigation methods in the same episodes |
| **Uncertainty** | the margin for uncertain predictions showed no clear benefit | test other margins with more seeds and with errors of a real detector |
| **Richer worlds** | round obstacles, flat floor, an arena with four walls | add corridors, rooms, stairs, uneven ground and groups of people |
| **Memory** | the LSTM was only tested without shield and prediction | train both together, above all for large blind areas |
| **Formal safety** | the shield ignores acceleration limits and can fail | include the dynamics of the robot and prove when the shield holds |

## 9. Install and first run

The project runs on your own computer. No robot, no cloud account and no separate simulator
installation are needed.

| What | Where it runs | Command |
|---|---|---|
| 2D simulator | a small window made by this project | `scripts/simulate.py --simulator 2d` |
| Walking Go2 | the MuJoCo window, installed with the Python packages | `scripts/simulate.py` |

**You need:** Windows with [Python 3.13](https://www.python.org/downloads/) and
[Git](https://git-scm.com/downloads), and several GB of free disk space. The project was made and tested
on Windows 11. A graphics card is only needed to train the LSTM, not to run the trained models.

### Step 1: get the project

Open PowerShell in the folder where the project should go:

```powershell
git clone https://github.com/shreesanth-78/omnidirectional-navigation
cd omnidirectional-navigation
```

### Step 2: install the packages

```powershell
python -m venv omni_nav
.\omni_nav\Scripts\Activate.ps1
pip install -r requirements.txt
```

This downloads a few GB. The line in PowerShell now starts with `(omni_nav)`. In every new PowerShell
window, go to the project folder and run the `Activate.ps1` line again. With Anaconda the line may also show
`(base)`, which is fine as long as `(omni_nav)` is there too. Only `simulate.py` finds the environment by itself.

### Step 3: get the trained models

The [release](https://github.com/shreesanth-78/omnidirectional-navigation/releases/tag/v1.0) contains 40
trained policies and the predictor (94 MB). Unpack them in the project folder:

```powershell
Invoke-WebRequest https://github.com/shreesanth-78/omnidirectional-navigation/releases/download/v1.0/go2-nav-models.zip -OutFile go2-nav-models.zip
Expand-Archive go2-nav-models.zip -DestinationPath .
```

There are now two new folders, `runs` and `checkpoints`.

### Step 4: first run in 2D

```powershell
python scripts/simulate.py --simulator 2d
```

A window opens and the best version drives five episodes. The dark blue circle is the robot, orange
circles are obstacles, dotted circles are the predicted positions, and green is the goal. PowerShell
prints the result of every episode, the first one is `episode 0: goal reached after 5.6 s`. Close the window to
stop.

### Step 5: check the installation (optional)

```powershell
pytest
```

All tests should pass in a few minutes. Tests of the walking robot are skipped until the robot model is
there, see the next section.

## 10. Simulate the Go2 in MuJoCo, step by step

Do steps 1 to 3 of the [installation](#9-install-and-first-run) first.

**What happens inside.** Three controllers work together:

| Level | Times per second | Task |
|---|---|---|
| our navigation policy with predictor and shield | 10 | decides where to go: vx, vy, wz |
| ready-made walking controller from [rl_sar](https://github.com/fan-ziqi/rl_sar) | 50 | turns the speeds into targets for the 12 leg joints |
| motor control and MuJoCo physics | 400 | computes torques, contacts and motion |

### Step 1: download the robot

```powershell
python scripts/fetch_go2.py
```

This loads the Go2 model and the walking controller (about 30 MB) into `assets/go2` and checks the
files. Every line should start with `ok`. It is needed only once.

### Step 2: let the robot walk

```powershell
python scripts/simulate.py --command 0.5 0 0
```

The MuJoCo window opens and the robot walks forwards for 10 seconds. The three numbers are vx, vy
(m/s) and wz (rad/s). At the end the measured speed is printed, about 0.42 m/s. The robot walks a bit slower
than commanded and turns slightly, which is normal for this controller. Try sideways and turning:

```powershell
python scripts/simulate.py --command 0 0.4 0
```

```powershell
python scripts/simulate.py --command 0 0 0.8
```

### Step 3: let the trained policy steer

```powershell
python scripts/simulate.py
```

The best version steers the robot through five episodes of dense traffic in real time. You should see
the picture from the top of this page, and this text in PowerShell:

```
episode 0: goal reached after 7.0 s
episode 1: goal reached after 14.6 s
```

| In the window | Meaning |
|---|---|
| orange cylinder | moving obstacle |
| light orange disc on the floor | where the robot expects that obstacle in one second |
| green disc | goal |
| grey border | walls of the arena, 12 m x 12 m |

**Camera:** drag with the left mouse button to turn it, use the mouse wheel to zoom. It follows the robot.
**Stop:** close the window. Obstacles can pass through the legs because they are not solid. The program counts
a collision when an obstacle or a wall comes closer than 0.35 m to the centre of the robot.

### Step 4: try other situations

| I want to see | Command |
|---|---|
| easier traffic | `python scripts/simulate.py --suite C2` |
| only standing obstacles | `python scripts/simulate.py --suite C1` |
| obstacles that chase the robot (often fails) | `python scripts/simulate.py --suite heldout_chaser` |
| sensors that are 0.3 s late | `python scripts/simulate.py --sensors delay_3` |
| very noisy sensors (often fails) | `python scripts/simulate.py --sensors noise_10` |
| the policy without shield and prediction | `python scripts/simulate.py --version full` |
| the baseline without sideways motion | `python scripts/simulate.py --version diff` |
| other episodes | `python scripts/simulate.py --episode 20 --episodes 10` |
| everything twice as fast | `python scripts/simulate.py --speed 2` |
| the same in 2D | add `--simulator 2d` |

All options can be combined. `python scripts/simulate.py --help` lists them.

| `--version` | Trained version |
|---|---|
| `dqn` | DQN with five fixed commands (baseline) |
| `diff` | PPO without sideways motion (baseline) |
| `full` | omnidirectional PPO |
| `lstm` | with LSTM memory |
| `shield` | with safety shield |
| `cv` | with shield and constant-velocity prediction |
| `nn` | with shield and learned prediction |
| `pshield` | with predictive shield and learned prediction (default) |

Only `full`, `shield`, `nn` and `pshield` were measured on the walking robot. The others run too, but there
are no published numbers for them in MuJoCo.

### Step 5: save a video

```powershell
python scripts/simulate.py --episodes 1 --save my_video.gif
```

No window opens. The GIF is written to the project folder.

### Step 6: measure the success rate

```powershell
python scripts/evaluate_physics.py runs/phase_08/pshield_seed0 --suites C4 --episodes 20 --workers 3
```

This runs 20 episodes in 2D and on the walking robot without a window and takes about a minute. The table is
written to `runs/physics/summary.csv`. With so few episodes the numbers can differ by several points from the
[published ones](docs/phase_09_results.md), which use 300.

## 11. Train and repeat the experiments

### Train your own policy

```powershell
python scripts/train.py --algo ppo --mode omni --shield --prediction cv --last-stage C2 --steps 1000000 --out runs/my_run
```

This is a short training up to slow traffic and takes roughly half an hour. Watch the result:

```powershell
python scripts/simulate.py --run runs/my_run --suite C2
```

For a full policy use `--last-stage C4 --steps 3000000`, which takes 1 to 2 hours. Follow the training in a
browser with `tensorboard --logdir runs`. All settings are in `go2_nav/config.py`.

### Test a policy

```powershell
python scripts/evaluate.py runs/phase_08/pshield_seed0 --suites C4 --out runs/evaluation
```

This takes one to two minutes and should give a success of 0.945. `C4` is dense traffic, `heldout_erratic` and
`heldout_chaser` are the tests with unknown behaviour.

### Repeat the comparison of all versions

With the trained models from the release, about 100 minutes:

```powershell
python scripts/evaluate_all.py --workers 5
python scripts/make_results.py
```

The success rates should match [the published tables](docs/results/phase_10/tables.md). Other versions
of the packages or another processor can change single episodes.

### Train everything from the start

This takes a few days of computing on a laptop with 8 cores. Work in a new copy of the project without the
trained models, because finished runs are skipped. The learned predictor needs the runs of `phase_06`.

```powershell
foreach ($phase in "phase_03", "phase_04", "phase_05", "phase_06") { python scripts/run_ablation.py $phase --workers 3 }
python scripts/train_predictor.py runs/phase_06/cv_seed0 runs/phase_06/cv_seed1 runs/phase_06/cv_seed2
foreach ($phase in "phase_07", "phase_08", "phase_10") { python scripts/run_ablation.py $phase --workers 3 }
```

An interrupted run continues when the same command is started again. `phase_04` and `phase_10` contain the
LSTM and need an NVIDIA graphics card.

### Draw the figures and videos

```powershell
python scripts/make_figures.py
python scripts/make_videos.py
```

## 12. Problems and solutions

| Problem | Solution |
|---|---|
| `Activate.ps1 cannot be loaded because running scripts is disabled` | run `Set-ExecutionPolicy -Scope Process Bypass` and try again. It only applies to this window |
| `No module named ...` or `OMP: Error #15` | the environment is not active, for example because Anaconda's `(base)` is used. Run `.\omni_nav\Scripts\Activate.ps1` |
| `can't open file ... simulate.py` | go to the project folder. If the file is missing there, run `git pull` |
| `pip` finds no matching version of torch | check `python --version`, it must be 3.13 |
| `no trained model in ...` | unpack `go2-nav-models.zip` in the project folder, not in a subfolder |
| `the robot model is missing` | run `python scripts/fetch_go2.py` |
| `was trained with other predictor weights` | `checkpoints/predictor.npz` was replaced. Unpack the release again |
| the MuJoCo window does not open or is black | update the graphics driver. `--simulator 2d` works without 3D graphics |
| the simulation is slow | plug in the laptop and close other programs |
| the robot collides | this happens in about 1 of 10 episodes on the walking robot, more often with chasers or bad sensors |

## 13. Project structure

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
scripts/
  simulate.py            watch the trained robot in MuJoCo or 2D
  fetch_go2.py           download the Go2 model for MuJoCo
  train.py               train one policy
  run_ablation.py        train several versions and seeds
  evaluate.py            test policies in 2D
  evaluate_physics.py    test policies on the walking Go2
  evaluate_all.py        repeat the full comparison
  make_*.py              tables, plots, figures and videos
tests/                   automatic tests
configs/                 example settings
docs/                    final report, slides, plan, results of each phase, figures, videos
```

## 14. Project checklist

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

## 15. References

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
