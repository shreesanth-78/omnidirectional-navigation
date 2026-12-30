# Learning Omnidirectional Navigation for the Unitree Go2 in Dynamic Environments

Architecture v2: prediction-augmented hierarchical navigation. 12-week plan, phases 0 to 11.

- Repo: https://github.com/shreesanth-78/omnidirectional-navigation
- Local folder: `D:\SEMESTER 6\RL\Omnidirectional_Navigation`
- Python environment: `omni_nav` (venv inside the project folder, already created)
- Git identity: `shreesanth78official@gmail.com` / `shreesanth-78`

## Working rules (apply to every phase)

1. All files are created inside the project folder. All installs go into `omni_nav` only. After installing anything, refresh `requirements.txt` with `pip freeze`.
2. Commit messages are short plain sentences in the first person plural or imperative, for example "Set up project requirements" or "Add lidar model and tests". No trailers, no co-author lines, no mention of any AI tool in commits, code, comments, README or docs.
3. One branch per phase, named `phase-NN-short-name`. Commit small and often. At the end of a phase, all tests pass, merge into `main`, tag `phase-NN-done`, push branch, main and tags.
4. Never commit secrets, `.env`, large checkpoints, `omni_nav/`, `runs/` or `checkpoints/`. Use GitHub releases for trained models.
5. Everything is deterministic given a seed. Every experiment records its seed, config and git commit hash.
6. Gates below are proposals. Engineering gates must pass. Performance numbers are reported honestly even when a new component does not help.

## Architecture in one paragraph

A high-level PPO policy reads 36 noisy 2D LiDAR sectors, optional predicted-obstacle sectors, goal distance and heading, current velocity and the previous action. It outputs continuous body-frame velocity commands (vx, vy, wz). A safety shield trims unsafe commands, then a frozen pre-trained Go2 locomotion controller turns the command into joint targets. Obstacle motion is predicted at t+0.25 s, t+0.5 s and t+1.0 s and fed to both the policy and the shield.

```
noisy LiDAR -> tracker -> predictor (P-CV | P-NN | P-OR) -> predicted sectors (108)
LiDAR (36) + predicted (108) + goal (3) + velocity (3) + previous action (3) = 153
  -> PPO (+ recurrent memory) -> (vx, vy, wz) -> shield (CBF) -> frozen Go2 controller
```

## Ablation rows (final results table)

| # | Row | Definition |
|---|---|---|
| 1 | DQN | discrete actions, adapted from the DDRL comparison baseline in Paper 1 (not the paper's proposed method) |
| 2 | PPO (v, w) | Paper 2 baseline, differential-drive style, no sideways motion, no reverse |
| 3 | PPO (vx, vy, wz) | omnidirectional PPO with shaping and curriculum |
| 4 | +recurrent (LSTM) | row 3 plus recurrent memory (tested in Phase 4, no benefit found, not used in later rows) |
| 5 | +shield | row 3 plus training-time CBF shield |
| 6 | +P-CV | row 5 plus constant-velocity Kalman predictions as input |
| 7 | +P-NN | row 5 plus learned predictor as input |
| 8 | +P-OR | the policies of row 7 evaluated with oracle predictions (reference only, never trained with them) |
| 9 | +P-NN + predictive shield | row 7 plus shield margin from predicted positions and uncertainty |

Rows 6 to 8 are alternatives built on row 5. Optional extra rows if time allows: shield plus LSTM.

Change after Phase 4: row 5 was planned on top of row 4. Memory showed no benefit with normal, blind or delayed sensors (see `docs/phase_04_results.md`), so rows 5 to 9 now build on row 3.

Upgrade to the LSTM only if needed. It is swapped in when the shielded policy without memory shows failures in simulation that memory could fix:

- freezing or going back and forth in front of obstacles: timeouts in more than 5% of C4 episodes, or
- collisions with obstacles that were seen earlier in the episode but are hidden (occluded or in a blind area) in the last steps before contact, in more than 5% of C4 episodes.

These limits are proposals. The observation must then contain the velocity command that was really executed at t-1, after the shield, so that the state of the LSTM stays in step with the robot. The environment already does this for every shielded policy (`observe_executed`).

Metrics for every row: success rate, collision rate, timeout/freeze rate, minimum clearance, path length, episode time, action jerk (mean norm of consecutive action differences), steps to converge, tail metric (mean clearance over the worst 10% of episodes), inference latency. For prediction rows also ADE and FDE at each horizon. Evaluation uses at least 5 training seeds and fixed evaluation seeds, reports mean and 95% bootstrap confidence intervals, and tests on the training obstacle mix and on held-out obstacle behaviours.

---

## Phase 1 specification: the Gymnasium environment (weeks 1 to 4 build on this)

### Package layout

```
go2_nav/
  __init__.py            registers env id Go2Nav2D-v0
  config.py              dataclasses: Limits, LidarCfg, RewardCfg, EnvCfg
  spaces.py              observation slices, action space, action scaling
  lidar.py               analytic ray casting and sensor noise
  obstacles.py           obstacle zoo and kinematics
  rewards.py             reward terms and potential shaping
  curriculum.py          stages, evaluation suites, promotion callback
  wrappers.py            discrete (DQN) and differential-drive (v, w) wrappers
  envs/go2_nav_2d.py     the environment
tests/test_invariants.py
scripts/train.py  scripts/evaluate.py
configs/               yaml overrides
```

### World and robot

- Square arena, half-size 6 m (12 m by 12 m). Leaving the arena counts as a collision.
- Robot is a circle of radius 0.35 m. Goal radius 0.4 m.
- High-level step dt = 0.1 s, at most 400 steps per episode.
- World frame equals odometry frame (no drift in the base version). Policy observations are in the current body frame (x forward, y left). Obstacle tracks and predictions are kept in the odometry frame and rasterised into the current body frame.
- Commanded velocity limits (ASSUMPTION, replace with the training ranges of the frozen Go2 controller): vx in [-0.5, 1.0] m/s, vy in [-0.5, 0.5] m/s, wz in [-1.0, 1.0] rad/s. Deadband 0.05 (commands smaller than this are zeroed). Acceleration limits 2, 2 and 4 (m/s², m/s², rad/s²).
- Velocity tracking is first order with lag tau = 0.15 s: v <- v + clip(alpha (cmd - v), -acc dt, acc dt) with alpha = 1 - exp(-dt/tau). Pose is integrated with the mid-step yaw.

### Actions

- Native action: Box(-1, 1, shape (3,), float32). Scaling is piecewise so that 0 means standstill: cmd = a * hi for a >= 0 and cmd = -a * lo for a < 0. Actions are clipped to [-1, 1] before scaling.
- Paper 1 baseline (DQN): `DiscreteActionWrapper` with a configurable table of 5 normalised actions. Default: vx = 0.5 fixed, vy = 0, wz in {+1, +0.5, 0, -0.5, -1}. Checked against Zhu and Hayashibe (2023) and their published code: this is their DDRL baseline (constant 0.1 m/s, turn rates 0, ±45 and ±90 deg/s) scaled to our limits. Their proposed method instead picks one of five forward speeds and steers toward planned waypoints, which needs a map and a planner.
- Paper 2 baseline (differential drive): `DiffDriveWrapper` with Box(-1, 1, (2,)). v = (a0 + 1)/2 of the vx maximum, vy = 0, no reverse, any forward command below 0.3 m/s is set to zero, wz = a1.
- `env.step(action)` returns `(obs, reward, terminated, truncated, info)`. `terminated` is success or collision, `truncated` is timeout. Precedence if several happen on one step: collision, then success, then timeout.
- `info` always contains: `success`, `collision`, `timeout`, `clearance`, `dist_goal`, `cmd`, `reward_terms` (dict), `robot_pose` (x, y, yaw), `goal`, `gt_obstacles` (N rows of x, y, vx, vy, radius, odometry frame). On the last step it also contains `episode_metrics`: success, collision, timeout, steps, time, path_len, mean_jerk, min_clearance, return.

### Observation (153 values, float32)

| Slice | Indices | Content | Range |
|---|---|---|---|
| lidar | 0 to 35 | minimum range per 10 degree sector divided by r_max = 5 m, 1.0 means clear | [0, 1] |
| pred | 36 to 143 | 3 horizons (0.25, 0.5, 1.0 s) times 36 sectors, same encoding as lidar | [0, 1], all zeros until Phase 6 |
| goal | 144 to 146 | min(dist/12, 1), cos(heading error), sin(heading error), body frame | [0,1], [-1,1], [-1,1] |
| vel | 147 to 149 | current (vx, vy, wz) divided by the larger absolute limit | [-1, 1] |
| prev | 150 to 152 | previous normalised action. From Phase 5 on: the command executed at t-1 after shield and deadband, normalised | [-1, 1] |

- Sector i is centred at angle -pi + i * 10 degrees, so sector 18 points straight ahead and sector 0 points backwards. Four rays per sector at offsets of -3.75, -1.25, +1.25 and +3.75 degrees, sector value is the minimum.
- The prediction slots always exist so the network shape never changes between ablation rows. Rows without prediction simply see zeros. The environment itself never fills them, a prediction wrapper does (Phase 6 onwards).
- Horizon 0.25 s is 2.5 steps. Predictions and labels at that horizon use linear interpolation between steps 2 and 3.

### LiDAR model

- Analytic ray casting against circular obstacles and the four arena walls. Occlusion is automatic because the nearest hit is kept.
- Noise: Gaussian on each ray with sigma = 0.01 m + 0.01 times range. Dropout: each ray misses with probability 0.02 and reads r_max. Optional rear blind wedge `blind_deg` (default 0). Optional sensing delay of `delay` steps (default 0).
- All noise uses a dedicated random generator so results are reproducible.

### Rewards and potential-based shaping

Let d be the distance to the goal, Phi(s) = -k_phi * d, gamma = 0.99 (must equal the algorithm's gamma), k_phi = 0.5.

r_t = r_goal * success + r_col * collision + r_timeout * timeout + [gamma * Phi(s') - Phi(s)] - c_t - lam * ||a_t - a_{t-1}|| + r_step

- r_goal = +10, r_col = -10, r_timeout = -2, r_step = -0.01.
- Clearance penalty c_t = k_clear * max(0, (d_safe - clearance)/d_safe)^2 with d_safe = 0.5 m, k_clear = 1.0. Clearance is the minimum surface gap to any obstacle or wall using true positions.
- Smoothness weight lam = 0.05 on the normalised policy action. When the shield exists (Phase 5) an extra penalty lam_shield * ||u_safe - u_raw|| is added with the weight set so it is about 20% of the typical goal-progress reward per step.
- Config key `zero_terminal_potential` (default false). With a negative potential, setting Phi of the terminal state to zero makes a crash look like free progress and encourages early collisions. The default keeps Phi(s_T) as computed from the real distance. Set true only for the strict policy-invariance form, and report which one was used.
- All terms are logged separately in `info["reward_terms"]`.

### Obstacle zoo

Common: radius uniform in [0.2, 0.45] m, speed uniform in [0.3, 1.5] m/s within the stage range, up to 12 obstacles, reflect off arena walls, obstacles may overlap each other. Obstacles use their own random generator stream so a copy of its state can replay the future (needed for the oracle).

| Kind | Behaviour |
|---|---|
| static | does not move |
| orca | velocity-obstacle sampling toward a random waypoint, treats other obstacles and the robot as agents moving at constant velocity (ORCA-lite, not exact ORCA; swap in an exact ORCA library only if needed) |
| social_force | Helbing-style: relax toward desired velocity (0.5 s), exponential repulsion from other obstacles and the robot (A = 2.0, B = 0.3 m) |
| random_turn | constant speed, at rate p per second turns by a random angle between 90 and 180 degrees in a random direction (includes reversals), p in [0.05, 0.3] in training |
| stop_and_go | alternates moving (1 to 3 s) and stopped (0.5 to 2 s) |
| chaser | steers toward the robot with turn rate limited to 1.5 rad/s |

Spawn rules (rejection sampling, at most 200 tries per obstacle, then the obstacle is dropped): surface gap to the robot at least 1.5 m, to the goal at least 1.0 m, to other obstacles at least 0.3 m. Robot start at least 1 m from walls, goal 0.8 m from walls and 4 to 9 m from the start.

Splits: training uses static, orca, social_force, random_turn (p up to 0.3) and stop_and_go. Held-out evaluation uses `heldout_chaser` (chaser mixed with orca and social_force) and `heldout_erratic` (random_turn with p between 0.4 and 0.6, speed up to 1.5 m/s). Evaluation seeds are separate from training seeds.

### Curriculum

| Stage | Name | Obstacles | Speed (m/s) | Kinds | Minimum / maximum steps | Promotion gate |
|---|---|---|---|---|---|---|
| C0 | goal only | 0 | n/a | none | 0.1 M / 0.3 M | success >= 0.95 |
| C1 | static | 3 to 6 | 0 | static | 0.3 M / 0.8 M | success >= 0.90, collision <= 0.05 |
| C2 | slow moving | 3 to 6 | 0.3 to 0.6 | static, orca, social_force, stop_and_go | 0.5 M / 1.5 M | success >= 0.85, collision <= 0.08 |
| C3 | medium | 5 to 8 | 0.3 to 1.0 | all training kinds, p 0.05 to 0.2 | 0.75 M / 2.0 M | success >= 0.80, collision <= 0.10 |
| C4 | dense and fast | 8 to 12 | 0.3 to 1.5 | all training kinds, p 0.05 to 0.3 | runs to the end of the budget | none |

Promotion uses the last 100 training episodes after the minimum steps, or is forced at the maximum steps. 20% of episodes replay a random earlier stage to avoid forgetting. Default total budget 5 M environment steps, to be adjusted after measuring steps per second.

### Invariant tests (`tests/test_invariants.py`)

1. Same seed and same actions give identical observations and rewards over 200 steps.
2. Observation shape (153,), dtype float32, inside the observation space, finite, in every stage. Prediction slots are all zero.
3. Step returns the 5-tuple with correct types. Success, collision and timeout are never combined as terminated and truncated incorrectly.
4. A huge action never produces velocities above the limits.
5. LiDAR with noise off: an obstacle of radius 0.5 at 2 m straight ahead gives sector 18 value close to 1.5/5, the same after rotating the robot (yaw invariance), and an arena wall at known distance reads correctly.
6. An obstacle placed overlapping the robot triggers collision on the next step.
7. Spawn rules hold over many resets: clearances, goal distance range, margins.
8. Shaping telescopes: the discounted sum of shaping terms over an episode equals gamma^T Phi(s_T) - Phi(s_0).
9. Reward terms: goal bonus only on success, timeout term only on truncation, smoothness term is zero for a constant action after the first step.
10. Wrappers: discrete table maps correctly, differential-drive wrapper keeps vy = 0, no reverse, and zeroes forward commands below 0.3 m/s.
11. Curriculum is monotone in obstacle count and speed, and the held-out behaviours (chaser, erratic p range) never appear in training stages.

---

## Phase plan

### Phase 0: repository and environment setup (before week 1)
- Goal: working folder, `omni_nav` environment, repo connected to GitHub.
- Exit gate: `pytest` runs inside `omni_nav` and passes a smoke test that imports numpy, gymnasium, stable_baselines3, torch and prints whether CUDA is available. First commits pushed.
- Branch: work directly on `main` for this phase.
- Commits: "Set up project requirements", "Add project folder structure and setup test", "Complete phase 0: environment and repository setup". Tag `phase-00-done`.
- Fallback: if the venv is broken, recreate it with `python -m venv omni_nav` after closing every program that uses it, or use `py -3.11 -m venv omni_nav`.

### Phase 1: simulator (week 1)
- Goal: implement the environment specified above with all invariant tests passing.
- Exit gate: all tests pass, 1,000 random-policy episodes run without errors or NaN, speed measured and recorded, a plot of one episode saved.
- Task: implement every module in the layout, then the tests. Add a short `docs/env_notes.md` with measured steps per second.
- Branch `phase-01-env`. Commits such as "Add configuration and spaces", "Add lidar model", "Add obstacle behaviours", "Add reward terms", "Add environment and tests". Tag `phase-01-done`.
- Fallback: if the obstacle zoo slips, finish static, random_turn and stop_and_go first and add the rest in Phase 3.

### Phase 2: baselines (week 2)
- Goal: rows 1 and 2.
- Exit gate: both baselines train on stages C0 to C2 without errors, evaluation script produces the metric table (CSV) over fixed evaluation seeds, results reproducible from a seed. Sanity: each baseline reaches success of at least 0.9 on the static stage. Record real numbers even if lower.
- Task: DQN with Stable-Baselines3 on the discrete wrapper, PPO on the differential-drive wrapper. Write `scripts/train.py` (algorithm, action mode, seed, steps) and `scripts/evaluate.py` (suite, seeds, CSV output).
- Branch `phase-02-baselines`. Commits "Add training script", "Add evaluation script", "Add DQN and differential-drive PPO baselines". Tag `phase-02-done`.
- Fallback: if DQN is unstable, reduce the action table and lengthen exploration, and document it.

### Phase 3: omnidirectional PPO, shaping and curriculum (weeks 3 to 4)
- Goal: row 3. Show the effect of shaping and curriculum.
- Exit gate: omnidirectional PPO reaches stage C4 using the curriculum, three seeds trained. Ablations with and without shaping and with and without curriculum recorded.
- Task: implement the curriculum callback, train on (vx, vy, wz), run the four shaping/curriculum combinations.
- Branch `phase-03-omni-ppo`. Commits "Add curriculum callback", "Train omnidirectional PPO", "Add shaping and curriculum ablation". Tag `phase-03-done`.
- Fallback: if PPO stalls, lower obstacle density in C3 and C4, use a longer C2, and check reward scales before changing the algorithm.

### Phase 4: recurrent memory (week 5)
- Goal: row 4.
- Exit gate: recurrent policy trained for three seeds, compared with a 10-frame stack baseline on blind-spot and sensor-delay settings.
- Task: the standard recurrent PPO in sb3-contrib supports LSTM, not GRU. Decide on day 1: either use the LSTM version (label the row "+recurrent (LSTM)") or write a small custom GRU actor-critic. Report which one was used.
- Branch `phase-04-memory`. Commits "Add recurrent policy", "Compare memory with frame stacking". Tag `phase-04-done`.
- Fallback: use the 10-frame stack if recurrent training is unstable.

### Phase 5: safety shield (week 6)
- Goal: row 5.
- Design: for each sector i with measured range d_i, barrier h_i = d_i - r_safe (r_safe about 0.6 m: robot radius plus margin). Constraint on the commanded velocity: n_i · (vx, vy) <= alpha * h_i, where n_i is the unit vector toward the sector (alpha about 2 per second, configurable). The filter projects the raw command onto the intersection of these half-planes by repeated projection (about 10 passes), leaving wz unchanged. The shield is applied inside the environment during training and an intervention penalty is added. Evaluate with the shield on and off.
- Exit gate: unit tests for the shield (never increases approach speed toward a close obstacle, leaves safe commands unchanged), one trained model, collision rate with the shield on is not worse than without.
- Branch `phase-05-shield`. Commits "Add safety filter", "Add shield tests", "Train with shield and report intervention rate". Tag `phase-05-done`.
- Fallback: apply the shield only at evaluation time if training with it fails.

### Phase 6: tracker and constant-velocity prediction (week 7)
- Goal: row 6.
- Design: stage 1 tracker takes noisy ground-truth detections (position noise 0.05 m, miss probability 0.05, range limit 5 m, only obstacles that are not hidden). Stage 2, only if time allows, clusters scan points (DBSCAN), associates them (Hungarian) and filters with a constant-velocity Kalman filter. The predictor extrapolates each track to 0.25, 0.5 and 1.0 s and a wrapper rasterises predicted circles into 36 body-frame sectors per horizon (same encoding as the lidar) and writes them into the prediction slots.
- Exit gate: prediction error (ADE and FDE per horizon) reported, wrapper tested, policy trained with predicted inputs for three seeds.
- Branch `phase-06-tracker-cv`. Commits "Add noisy detection tracker", "Add constant-velocity predictor", "Add prediction wrapper", "Train with constant-velocity predictions". Tag `phase-06-done`.
- Fallback: if tracking degrades, replace the explicit tracker by an auxiliary head on the recurrent network that predicts future obstacle sectors as a training loss, with no explicit tracker.

### Phase 7: learned predictor and oracle (week 8)
- Goal: rows 7 and 8.
- Design: collect trajectories from the training obstacle zoo, train a small GRU or MLP on one second of track history that outputs future offsets and a Gaussian standard deviation per horizon, freeze it. The oracle replays a copy of the obstacle state and its random stream into the future, with the robot assumed to keep its current velocity (state this limitation for reactive obstacles).
- Exit gate: learned predictor beats or is compared fairly with constant velocity on ADE and FDE, especially on reversals and stop-and-go. Oracle works and is used only for evaluation upper bound rows.
- Branch `phase-07-learned-predictor`. Commits "Collect trajectory dataset", "Train learned predictor", "Add oracle predictions". Tag `phase-07-done`.
- Fallback: if the learned predictor does not beat constant velocity, keep it as a negative result and report the prediction error honestly.

### Phase 8: predictive inputs and predictive shield (week 9)
- Goal: row 9.
- Design: the shield also uses predicted sectors with margin r_safe + k * sigma (sigma from the learned predictor, or a fixed error quantile for constant velocity). Train with predicted inputs, never with oracle inputs. Changed after tuning: the limits apply per tracked obstacle and not per sector, see docs/phase_08_results.md.
- Exit gate: row 9 trained for three seeds, intervention rate and clearance compared with row 5.
- Branch `phase-08-predictive-shield`. Commits "Add predicted sectors to shield", "Add uncertainty margin", "Train predictive shield policy". Tag `phase-08-done`.
- Fallback: use the fixed-quantile margin if the learned uncertainty is poorly calibrated.

### Phase 9: physics validation (week 10)
- Goal: show the commands work with a real Go2 gait.
- Design: in Isaac Lab (separate Python environment, because it pins its own versions) load a frozen Go2 velocity-tracking policy (check the exact task name for your installed version), feed it the (vx, vy, wz) commands, and replay the best policies on a few scenes.
- Changed: MuJoCo is used instead of Isaac Lab, which needs more memory than the laptop has, see docs/phase_09_results.md.
- Exit gate: success rate and tracking error of the command in the physics simulator for rows 3, 5 and 9 on a small set of scenes.
- Branch `phase-09-physics-check`. Commits "Add physics simulator bridge", "Run physics validation scenes". Tag `phase-09-done`.
- Fallback: keep the 2D model and randomise tracking lag, deadband and latency, and report this as a sim-to-sim robustness test. Say clearly in the report that no physics validation was done.

### Phase 10: full experiments (week 11)
- Goal: final results for all nine rows.
- Exit gate: at least 5 seeds per row, evaluation on training mix, held-out chaser and held-out erratic suites, sweeps over LiDAR noise and blind-spot width and obstacle erraticness, tables and plots generated by one script.
- Branch `phase-10-experiments`. Commits "Run full ablation", "Add noise and erraticness sweeps", "Generate result tables and plots". Tag `phase-10-done`.
- Fallback: reduce to 3 seeds for rows 6 to 9 and say so in the table.

### Phase 11: report and release (week 12)
- Goal: reproducible project and review material.
- Exit gate: README with install and reproduce steps, final tables, demo videos, slides, `requirements.txt` current, `v1.0` tag, model files uploaded as a GitHub release.
- Branch `phase-11-report`. Commits "Write README and reproduction steps", "Add final results and figures". Tag `v1.0`.
- Fallback: freeze the results at whatever rows are complete and mark the others as future work.