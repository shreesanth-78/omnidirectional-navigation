# Environment notes (Phase 1)

Environment id `Go2Nav2D-v0`. Reproduce the numbers below with `python scripts/check_env.py`.

## Measured speed

One environment in one process, random actions, resets included, 2 s per suite.
Intel Core 5 210H laptop running on battery, Python 3.13.9, numpy 2.5.5.

| Suite | Steps per second |
|---|---|
| C0 | 4677 |
| C1 | 2439 |
| C2 | 1589 |
| C3 | 1351 |
| C4 | 1194 |
| heldout_chaser | 1065 |
| heldout_erratic | 2054 |

Speed varies with laptop power state and background load. A run made while another
program was scanning the disk reached only about 300 steps per second on C4.
At the C4 speed, simulating 5 M steps in one process takes about 70 minutes, before
any learning time.

## Random-policy check

1,000 episodes over all seven suites (239,012 steps) ran without errors, NaN or
observations outside the observation space. The random policy reached the goal in 3 of
them, as expected for an untrained policy.

![One episode](figures/phase_01_episode.png)

The plotted episode uses a simple controller that drives at the goal and ignores
obstacles. It is the first seed on which that controller succeeds, so it is an
illustration and not a performance result.

## Choices where the plan left room

- Collision means that the surface gap to an obstacle or wall is zero or less, so the
  robot collides when its body touches a wall, not when its centre leaves the arena.
- The spawn gap to the goal is measured from the edge of the goal circle.
- Range noise applies only to rays that hit something within 5 m.
- With `zero_terminal_potential`, the potential is zeroed on success and collision, not
  on timeout.
- `mean_jerk` leaves out the first action of an episode. The smoothness penalty includes
  it, compared with a zero action.
- The baseline wrappers convert to the native action first, so the previous action in the
  observation and the smoothness penalty use the native three values.
- Social-force obstacles are capped at their sampled speed, which keeps them within the
  stage range.
- Both held-out suites use 8 to 12 obstacles at 0.3 to 1.5 m/s, like stage C4.
- Promotion counts the last 100 episodes of the current stage. Replayed episodes from
  earlier stages do not count.

## Still to confirm

- The velocity limits are assumed until the frozen Go2 controller is chosen.
- The discrete action table is a placeholder until it is checked against the baseline paper.
