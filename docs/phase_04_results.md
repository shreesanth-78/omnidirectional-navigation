# Recurrent memory (Phase 4)

Row 4 of the ablation table: the omnidirectional PPO of Phase 3 with memory. The recurrent
type is an **LSTM**, because the recurrent PPO in sb3-contrib supports LSTM and not GRU.
The row is labelled "+recurrent (LSTM)".

- **No memory**: the "full" runs of Phase 3, which see only the current observation.
- **LSTM**: one LSTM layer with 128 units each for actor and critic, before the same
  256 x 256 network.
- **10 frames**: the last 10 observations joined into one input, without recurrence.

All three have three training seeds, 3 million steps each, and the same curriculum,
rewards and other hyperparameters. The LSTM was trained on the GPU, the others on the CPU.
Evaluation uses 200 fixed seeds per run and suite, the deterministic policy and no shield.
Trained and evaluated at commit `3cace43`; the runs without memory were trained at `8ea8cd5`.
Full tables: [by_variant.csv](results/phase_04/by_variant.csv),
[summary.csv](results/phase_04/summary.csv) and [episodes.csv](results/phase_04/episodes.csv).

**Result: memory did not help.** In this setup neither form of memory beats the policy
without memory, also not with a blind wedge or delayed LiDAR.

## Sensor conditions

| Name | Meaning |
|---|---|
| nominal | noise and dropout as in training |
| blind_90 | also a 90 degree wedge behind the robot that always reads clear |
| delay_3 | also LiDAR that is 3 steps (0.3 s) old |

The last two are applied only at evaluation. No policy was trained with them, so this
measures robustness to unseen sensor faults, not what training with them could reach.

## Success

Mean over three training seeds. The 95% interval resamples seeds and then episodes. With
three seeds it is only a rough guide.

| Sensors | Suite | No memory | LSTM | 10 frames |
|---|---|---|---|---|
| nominal | C3 | 0.887 (0.862 to 0.912) | 0.855 (0.805 to 0.900) | 0.830 (0.793 to 0.867) |
| nominal | C4 | 0.793 (0.750 to 0.833) | 0.737 (0.688 to 0.780) | 0.710 (0.672 to 0.750) |
| nominal | heldout_erratic | 0.683 (0.643 to 0.720) | 0.640 (0.583 to 0.695) | 0.602 (0.557 to 0.645) |
| nominal | heldout_chaser | 0.302 (0.265 to 0.342) | 0.232 (0.200 to 0.267) | 0.280 (0.243 to 0.318) |
| blind_90 | C3 | 0.888 (0.863 to 0.913) | 0.860 (0.822 to 0.897) | 0.822 (0.790 to 0.853) |
| blind_90 | C4 | 0.775 (0.735 to 0.813) | 0.735 (0.688 to 0.782) | 0.700 (0.655 to 0.748) |
| blind_90 | heldout_erratic | 0.688 (0.645 to 0.730) | 0.638 (0.587 to 0.688) | 0.582 (0.540 to 0.620) |
| blind_90 | heldout_chaser | 0.282 (0.230 to 0.338) | 0.255 (0.198 to 0.317) | 0.270 (0.225 to 0.315) |
| delay_3 | C3 | 0.862 (0.835 to 0.890) | 0.818 (0.773 to 0.860) | 0.788 (0.748 to 0.827) |
| delay_3 | C4 | 0.723 (0.687 to 0.760) | 0.702 (0.640 to 0.758) | 0.680 (0.635 to 0.725) |
| delay_3 | heldout_erratic | 0.607 (0.565 to 0.648) | 0.605 (0.557 to 0.648) | 0.567 (0.518 to 0.617) |
| delay_3 | heldout_chaser | 0.263 (0.227 to 0.300) | 0.212 (0.177 to 0.248) | 0.258 (0.222 to 0.297) |

C1 and C2 are in the CSV files. All policies stay above 0.93 there.

## Differences on C4

Difference in success with a 95% interval that resamples training seeds and the shared
evaluation episodes. An interval that contains 0 shows no clear difference.

| Sensors | LSTM minus no memory | 10 frames minus no memory | LSTM minus 10 frames |
|---|---|---|---|
| nominal | -0.057 (-0.120 to 0.002) | -0.083 (-0.140 to -0.023) | 0.027 (-0.033 to 0.083) |
| blind_90 | -0.040 (-0.102 to 0.018) | -0.075 (-0.137 to -0.022) | 0.035 (-0.032 to 0.102) |
| delay_3 | -0.022 (-0.092 to 0.047) | -0.043 (-0.102 to 0.010) | 0.022 (-0.057 to 0.097) |

## Reading the numbers

- The policy without memory has the highest mean success in every row above. Against the
  LSTM the gap on C4 is within the uncertainty, against 10 frames it is clear with nominal
  sensors and the blind wedge.
- LSTM and 10 frames are not clearly different, except on `heldout_chaser`, where the LSTM
  is worse with nominal and delayed sensors.
- The blind wedge changes little: 0.793 to 0.775 on C4 without memory. It lies behind the
  robot, so it is a weak test for memory when the robot mostly drives forwards.
- The delay costs more: 0.793 to 0.723 on C4 without memory. The drop is smaller with
  memory (0.035 for the LSTM, 0.030 for 10 frames), but from a lower start, and both still
  end below the policy without memory.
- Almost all failures are collisions.

## Possible reasons, not tested

- Memory policies may need more than 3 million steps, or their own hyperparameters. They
  used the settings of the policy without memory.
- Training never needed memory for sensor faults, because it had none. Training with a
  blind wedge or delay could change the result.

## Limits

- Three training seeds. The final table needs at least 5.
- One LSTM size and one stack length were tried.
- The Phase 2 baselines had a smaller budget and an easier curriculum, so they are not
  comparable with this table.

## Reproduce

```powershell
python scripts/run_ablation.py phase_03 --variants full
python scripts/run_ablation.py phase_04
python scripts/evaluate.py (Get-ChildItem runs/phase_03/full_seed*, runs/phase_04/* -Directory).FullName --suites C1 C2 C3 C4 heldout_chaser heldout_erratic --sensors nominal blind_90 delay_3 --workers 6 --out docs/results/phase_04
```

The stored tables were produced with one call per sensor condition and then joined. The
nominal results of the runs without memory are identical to those of Phase 3.
