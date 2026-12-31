# Full experiments (Phase 10)

All nine rows of the ablation table with five training seeds each, and sweeps over sensor noise,
blind area, sensor delay and erratic obstacles. No row was reduced to three seeds.

![Success of all rows](figures/results.png)

All numbers with intervals: [tables.md](results/phase_10/tables.md). Every pairwise difference:
[comparisons.csv](results/phase_10/comparisons.csv).

## Training

- 3 million steps per run up to stage C4, with the same curriculum for all rows.
- **Rows 1 and 2** were trained again with seeds 0 to 4. The runs of Phase 2 stopped at C2 and
  could not be compared.
- **Rows 3 to 7 and 9** keep seeds 0 to 2 of the earlier phases. Seeds 3 and 4 are new, trained
  at commit `f9d1aec`. The settings are the same.
- **Row 8** is row 7 tested with the true future. It is never trained.
- DQN runs can now continue from a checkpoint too. A test checks that the result is the same as
  without an interruption.

## Evaluation

200 fixed episodes per run and condition with the deterministic policy, 24 conditions, 216,000
episodes. All seeds were evaluated again with the code of commit `bd23640`. For rows 4, 7, 8 and
9 the first 20 episodes of seed 0 on C4 were compared with the earlier tables and are identical.

The intervals resample training seeds and episodes. A difference is called **clear** when its 95%
interval does not include 0. There are 216 comparisons and no correction for that, so a few
clear differences are expected by chance. Single differences close to 0 should not be trusted.

## Main results

Success in percent, normal sensors.

| Row | Version | C4 | Erratic | Chasers |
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

Differences in points:

| Question | Rows | C4 | Erratic | Chasers |
|---|---|---|---|---|
| Does moving in all directions help? | 3 minus 2 | **+9.3 (5.3 to 13.2)** | **+9.0 (4.4 to 13.4)** | **+10.8 (7.9 to 14.1)** |
| Does memory help? | 4 minus 3 | **-5.8 (-9.8 to -2.0)** | **-4.9 (-9.4 to -0.8)** | **-5.9 (-8.6 to -3.1)** |
| Does the shield help? | 5 minus 3 | **+6.2 (3.2 to 9.3)** | **+8.2 (4.7 to 11.8)** | -1.0 (-3.8 to 1.8) |
| Does prediction help? | 7 minus 5 | **+8.7 (6.1 to 11.4)** | **+10.2 (6.9 to 13.8)** | **+4.2 (1.0 to 7.8)** |
| Is the learned predictor better? | 7 minus 6 | +1.1 (-1.6 to 3.8) | +1.3 (-1.6 to 4.2) | +3.7 (-0.1 to 7.9) |
| Would a perfect predictor help? | 8 minus 7 | -0.1 (-1.5 to 1.4) | +3.0 (0.0 to 6.0) | +0.3 (-1.8 to 2.4) |
| Does the predictive shield help? | 9 minus 7 | +0.5 (-2.0 to 3.0) | +2.1 (-1.9 to 6.0) | **-10.0 (-13.2 to -7.0)** |

## Sweeps

![Success under growing disturbances](figures/sweeps.png)

*The vertical axis starts at 45%. The conditions were applied only in the evaluation. No policy was trained with them.*

- **Sensor delay.** This is where the predictive shield pays off. Row 9 loses 5.5 points from 0
  to 0.5 s, row 7 loses 10.6, row 5 loses 19.1. Row 9 minus row 7 is +4.3 (1.5 to 7.3) at 0.3 s and
  +5.6 (2.3 to 8.7) at 0.5 s. With 0.3 s delay on erratic obstacles it is +7.3 (3.1 to 11.5).
- **Sensor noise.** This is the weak point of prediction, and most of all of the predictive
  shield. Noise is applied to the LiDAR and to the detected positions (normally 5 cm). At 3
  times the normal noise rows 7 and 9 are about equal. At 6 times row 9 is 10.7 points worse
  than row 7 (6.4 to 15.4), and at 10 times 22.3 points worse (17.0 to 28.0). It then corrects 47% of all steps, 18% of
  the episodes run out of time and 23% end in a collision. Row 5 without prediction hardly
  suffers and is as good as row 7 at 10 times the noise.
- **Blind area.** All rows lose little up to 90 degrees. At 270 degrees they lose 7 to 15 points,
  DQN apart, which stays low everywhere. The predictive shield makes no clear difference.
- **Erratic obstacles.** More turns make the task easier, not harder. A likely reason is that
  obstacles which turn all the time stay in the same area and cross the path of the robot less
  often. With straight-moving obstacles row 9 is clearly better than row 7, by 6.5 points (2.8 to
  10.1).

## Reading the numbers

- **Moving in all directions, the shield and prediction each add clear success** on C4 and on
  erratic obstacles. Together they bring C4 from 71% to 95%. Row 2 can neither move
  sideways nor backwards nor drive slower than 0.3 m/s, so its gap to row 3 covers all three.
- **DQN is far behind.** It has a fixed speed and five turn rates, so algorithm and action set
  both play a part. It reached 96% on C2 when training ended there (Phase 2, one seed) and
  71% now, so it also loses earlier skills in the harder stages. Its settings were not tuned for C4.
- **The LSTM is worse than the plain policy.** With three seeds this was open. It is a finding
  about this setup and training length, not about memory in general.
- **The gain comes from having predictions at all.** The learned predictor is not clearly better
  than constant velocity in the main table. The only clear case in 24 conditions is one point
  of the erratic sweep, which can be chance.
- **A perfect prediction matters with old sensors.** The true future adds 11.1 points (7.9 to
  14.0) for erratic obstacles with 0.3 s delay. The oracle does not suffer from delay or noise in its
  positions, so this also shows how much good detections are worth.
- **The predictive shield is a trade.** It is clearly better with delayed sensors, equal with
  good ones, clearly worse with very noisy detections and against chasers, and needs 23%
  more time on C4 (9.2 s against 7.5 s). This confirms Phase 8 with more seeds, and the noise
  problem is new.
- **Chasers stay unsolved.** The best row reaches a third.

## Is the LSTM needed?

The limits are 5% timeouts and 5% collisions with obstacles that were seen before but hidden, on
C4 without DQN.

| Condition | Row 3 | Row 4, LSTM | Row 5 | Row 7 | Row 9 |
|---|---|---|---|---|---|
| hidden collisions, normal sensors | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| hidden collisions, 90 degrees blind | 1.3% | 1.5% | 2.5% | 1.6% | 1.5% |
| hidden collisions, 180 degrees blind | 9.0% | 8.6% | 9.4% | 6.8% | 5.5% |
| hidden collisions, 270 degrees blind | 20.5% | 19.3% | 18.1% | 11.9% | 12.1% |
| timeouts, 6 times the noise | 0.0% | 0.0% | 0.0% | 0.5% | 7.7% |
| timeouts, 10 times the noise | 0.0% | 0.0% | 0.0% | 2.8% | 18.3% |

- With the conditions of the earlier phases the limits are not reached.
- **In the new extreme tests they are.** With a blind area of 180 degrees or more, hidden collisions
  pass 5%. With 6 times the noise or more, row 9 passes the timeout limit.
- The LSTM of row 4 has almost the same share of hidden collisions as row 3 and no higher success
  there. The timeouts come from the predictive shield and noisy positions, not from missing
  memory. So the LSTM was not brought back.
- An LSTM together with shield and prediction was not trained, so it is not ruled out.

## Limits

- Five training seeds are still few, and the intervals are approximate.
- The conditions of the sweeps were never seen in training. Training with them could help,
  above all against noise. This was not tried.
- The noise sweep changes LiDAR and detections together, so their effects are not separated.
- The effect of the uncertainty margin was only tested with three seeds (Phase 8). It showed no
  clear benefit.
- Everything here is in 2D. The walking check of Phase 9 used three seeds and was not repeated.

## Reproduce

Runs of the earlier phases must exist in `runs/`. Training takes about 11 hours and the
evaluation about 100 minutes on a laptop with 8 cores. Both continue after an interruption.

```powershell
python scripts/run_ablation.py phase_10 --workers 3
python scripts/evaluate_all.py --workers 5
python scripts/make_results.py
```
