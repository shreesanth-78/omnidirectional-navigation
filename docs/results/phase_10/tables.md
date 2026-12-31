# Tables of Phase 10

Made by `scripts/make_results.py`, do not edit. Percent of episodes with a 95% interval that resamples training seeds and episodes. Training seeds per row: 5.

## Success, normal sensors

| Row | Version | C1 | C2 | C3 | C4 | heldout_erratic | heldout_chaser |
|---|---|---|---|---|---|---|---|
| 1 | DQN, five fixed commands | 84.1 (81.6 to 86.4) | 70.6 (66.1 to 75.1) | 54.7 (50.0 to 59.7) | 31.6 (26.9 to 36.7) | 32.2 (27.6 to 37.7) | 1.7 (0.9 to 2.6) |
| 2 | PPO without sideways motion | 97.0 (95.5 to 98.3) | 96.9 (95.4 to 98.3) | 83.8 (80.6 to 86.6) | 70.6 (67.3 to 73.9) | 60.6 (56.2 to 64.7) | 19.4 (16.1 to 22.4) |
| 3 | Omnidirectional PPO | 99.2 (98.5 to 99.8) | 98.8 (97.8 to 99.7) | 90.3 (87.7 to 92.8) | 79.9 (76.9 to 82.9) | 69.6 (66.5 to 72.8) | 30.2 (27.4 to 33.3) |
| 4 | + LSTM memory | 97.2 (95.2 to 99.0) | 97.1 (96.0 to 98.1) | 85.8 (82.3 to 88.8) | 74.1 (70.7 to 77.0) | 64.7 (60.0 to 68.8) | 24.3 (21.3 to 27.5) |
| 5 | + safety shield | 99.7 (99.3 to 100.0) | 99.7 (99.2 to 100.0) | 94.4 (92.7 to 96.0) | 86.1 (83.9 to 88.4) | 77.8 (74.7 to 80.9) | 29.2 (25.7 to 32.6) |
| 6 | + constant-velocity prediction | 100.0 (100.0 to 100.0) | 99.9 (99.6 to 100.0) | 98.6 (97.5 to 99.5) | 93.7 (91.4 to 95.8) | 86.7 (84.3 to 89.0) | 29.7 (25.7 to 33.6) |
| 7 | + learned prediction | 99.8 (99.2 to 100.0) | 99.9 (99.6 to 100.0) | 98.6 (97.8 to 99.3) | 94.8 (92.8 to 96.7) | 88.0 (85.4 to 90.3) | 33.4 (30.1 to 37.0) |
| 8 | true future (oracle, test only) | 100.0 (100.0 to 100.0) | 100.0 (100.0 to 100.0) | 98.5 (97.4 to 99.4) | 94.7 (92.8 to 96.5) | 91.0 (88.9 to 92.9) | 33.7 (29.9 to 37.5) |
| 9 | + predictive shield | 99.5 (98.7 to 100.0) | 99.9 (99.6 to 100.0) | 99.3 (98.4 to 99.9) | 95.3 (93.7 to 96.9) | 90.1 (87.0 to 93.1) | 23.4 (20.5 to 26.3) |

## Collisions, normal sensors

| Row | Version | C1 | C2 | C3 | C4 | heldout_erratic | heldout_chaser |
|---|---|---|---|---|---|---|---|
| 1 | DQN, five fixed commands | 1.4 (0.6 to 2.4) | 5.0 (3.2 to 7.0) | 23.3 (19.8 to 27.0) | 50.4 (46.3 to 54.3) | 60.5 (55.0 to 65.0) | 96.6 (95.3 to 97.8) |
| 2 | PPO without sideways motion | 2.0 (1.1 to 3.1) | 2.8 (1.5 to 4.2) | 16.2 (13.4 to 19.4) | 29.4 (26.1 to 32.7) | 39.4 (35.3 to 43.8) | 80.6 (77.6 to 83.9) |
| 3 | Omnidirectional PPO | 0.8 (0.2 to 1.5) | 1.2 (0.3 to 2.2) | 9.7 (7.2 to 12.3) | 20.1 (17.1 to 23.1) | 30.4 (27.2 to 33.5) | 69.8 (66.7 to 72.6) |
| 4 | + LSTM memory | 1.6 (0.4 to 3.3) | 2.7 (1.6 to 3.9) | 14.2 (11.2 to 17.7) | 25.9 (23.0 to 29.3) | 35.3 (31.2 to 40.0) | 75.7 (72.5 to 78.7) |
| 5 | + safety shield | 0.0 (0.0 to 0.0) | 0.3 (0.0 to 0.8) | 5.5 (3.8 to 7.3) | 13.9 (11.6 to 16.1) | 22.2 (19.1 to 25.3) | 70.8 (67.4 to 74.3) |
| 6 | + constant-velocity prediction | 0.0 (0.0 to 0.0) | 0.1 (0.0 to 0.4) | 1.4 (0.5 to 2.5) | 6.3 (4.2 to 8.6) | 13.3 (11.0 to 15.7) | 70.3 (66.4 to 74.3) |
| 7 | + learned prediction | 0.0 (0.0 to 0.0) | 0.1 (0.0 to 0.4) | 1.4 (0.7 to 2.2) | 5.2 (3.3 to 7.2) | 12.0 (9.7 to 14.6) | 66.6 (63.0 to 69.9) |
| 8 | true future (oracle, test only) | 0.0 (0.0 to 0.0) | 0.0 (0.0 to 0.0) | 1.5 (0.6 to 2.6) | 5.3 (3.5 to 7.2) | 9.0 (7.1 to 11.1) | 66.2 (62.4 to 69.9) |
| 9 | + predictive shield | 0.0 (0.0 to 0.0) | 0.1 (0.0 to 0.4) | 0.6 (0.1 to 1.3) | 4.6 (3.0 to 6.2) | 9.9 (6.9 to 13.0) | 76.5 (73.5 to 79.3) |

## Success, sensors delay_3

| Row | Version | C4 | heldout_erratic | heldout_chaser |
|---|---|---|---|---|
| 1 | DQN, five fixed commands | 31.3 (27.4 to 35.4) | 30.0 (26.9 to 33.5) | 1.6 (0.8 to 2.5) |
| 2 | PPO without sideways motion | 66.8 (63.0 to 70.6) | 58.2 (54.7 to 61.6) | 19.4 (16.8 to 22.1) |
| 3 | Omnidirectional PPO | 72.3 (69.6 to 75.1) | 60.8 (57.2 to 64.3) | 26.8 (23.8 to 29.9) |
| 4 | + LSTM memory | 70.2 (65.9 to 74.3) | 60.5 (56.7 to 64.2) | 22.4 (19.1 to 25.9) |
| 5 | + safety shield | 74.5 (71.4 to 77.4) | 62.7 (59.3 to 66.0) | 25.5 (22.0 to 29.1) |
| 6 | + constant-velocity prediction | 87.7 (85.1 to 90.1) | 77.5 (73.6 to 81.3) | 30.0 (25.6 to 34.7) |
| 7 | + learned prediction | 89.0 (86.7 to 91.2) | 77.7 (74.1 to 81.1) | 31.1 (27.9 to 34.7) |
| 8 | true future (oracle, test only) | 91.7 (89.5 to 93.7) | 88.8 (86.3 to 91.2) | 32.2 (28.2 to 36.5) |
| 9 | + predictive shield | 93.3 (91.3 to 95.0) | 85.0 (82.1 to 87.8) | 24.9 (21.9 to 28.1) |

## Success, sensors blind_90

| Row | Version | C4 | heldout_erratic | heldout_chaser |
|---|---|---|---|---|
| 1 | DQN, five fixed commands | 32.5 (27.8 to 37.7) | 30.3 (26.1 to 35.2) | 1.5 (0.7 to 2.5) |
| 2 | PPO without sideways motion | 70.0 (67.1 to 73.1) | 61.5 (57.8 to 65.3) | 19.2 (16.1 to 22.6) |
| 3 | Omnidirectional PPO | 77.9 (74.9 to 80.9) | 68.6 (65.3 to 71.7) | 29.1 (25.2 to 33.1) |
| 4 | + LSTM memory | 74.5 (70.9 to 77.8) | 64.7 (60.6 to 68.2) | 25.7 (21.9 to 29.7) |
| 5 | + safety shield | 85.3 (82.4 to 88.0) | 76.0 (72.7 to 79.2) | 29.1 (25.8 to 32.5) |
| 6 | + constant-velocity prediction | 93.6 (91.5 to 95.5) | 86.6 (82.9 to 90.0) | 29.8 (26.0 to 33.6) |
| 7 | + learned prediction | 94.6 (93.1 to 96.1) | 88.8 (86.3 to 91.2) | 33.2 (29.9 to 36.7) |
| 8 | true future (oracle, test only) | 94.1 (92.3 to 95.8) | 90.9 (88.5 to 93.0) | 33.0 (29.9 to 36.2) |
| 9 | + predictive shield | 94.4 (92.6 to 96.1) | 88.9 (86.2 to 91.3) | 23.6 (20.5 to 26.8) |

## Sweep: sensor noise (times the normal noise), success

| Row | Version | 1 | 3 | 6 | 10 |
|---|---|---|---|---|---|
| 1 | DQN, five fixed commands | 31.6 (26.9 to 36.7) | 31.8 (27.5 to 36.1) | 30.4 (26.7 to 34.1) | 28.7 (24.9 to 32.6) |
| 2 | PPO without sideways motion | 70.6 (67.3 to 73.9) | 69.6 (66.6 to 72.7) | 69.7 (66.0 to 73.3) | 69.2 (65.7 to 72.8) |
| 3 | Omnidirectional PPO | 79.9 (76.9 to 82.9) | 80.6 (77.7 to 83.7) | 78.2 (74.9 to 81.3) | 79.5 (76.5 to 82.5) |
| 4 | + LSTM memory | 74.1 (70.7 to 77.0) | 73.8 (69.3 to 77.5) | 74.9 (70.7 to 78.5) | 73.7 (70.3 to 76.8) |
| 5 | + safety shield | 86.1 (83.9 to 88.4) | 85.7 (83.3 to 88.1) | 86.0 (82.8 to 89.0) | 83.0 (79.3 to 86.9) |
| 6 | + constant-velocity prediction | 93.7 (91.4 to 95.8) | 92.1 (89.9 to 94.1) | 87.9 (85.2 to 90.4) | 79.7 (76.4 to 83.3) |
| 7 | + learned prediction | 94.8 (92.8 to 96.7) | 91.5 (89.1 to 93.6) | 88.3 (86.1 to 90.5) | 81.1 (78.0 to 84.2) |
| 8 | true future (oracle, test only) | 94.7 (92.8 to 96.5) | 94.7 (93.0 to 96.2) | 93.3 (91.4 to 95.1) | 88.9 (86.4 to 91.3) |
| 9 | + predictive shield | 95.3 (93.7 to 96.9) | 90.3 (88.1 to 92.4) | 77.6 (73.1 to 81.5) | 58.8 (54.0 to 63.4) |

## Sweep: blind area at the back (degrees), success

| Row | Version | 0 | 90 | 180 | 270 |
|---|---|---|---|---|---|
| 1 | DQN, five fixed commands | 31.6 (26.9 to 36.7) | 32.5 (27.8 to 37.7) | 35.7 (31.7 to 40.2) | 35.1 (31.2 to 39.0) |
| 2 | PPO without sideways motion | 70.6 (67.3 to 73.9) | 70.0 (67.1 to 73.1) | 69.3 (65.7 to 72.8) | 61.2 (55.9 to 66.3) |
| 3 | Omnidirectional PPO | 79.9 (76.9 to 82.9) | 77.9 (74.9 to 80.9) | 77.3 (74.5 to 79.9) | 68.7 (64.6 to 72.7) |
| 4 | + LSTM memory | 74.1 (70.7 to 77.0) | 74.5 (70.9 to 77.8) | 71.4 (68.4 to 74.5) | 67.4 (64.3 to 70.5) |
| 5 | + safety shield | 86.1 (83.9 to 88.4) | 85.3 (82.4 to 88.0) | 79.9 (75.5 to 84.1) | 72.1 (67.5 to 76.4) |
| 6 | + constant-velocity prediction | 93.7 (91.4 to 95.8) | 93.6 (91.5 to 95.5) | 88.9 (84.7 to 92.2) | 82.4 (78.9 to 86.2) |
| 7 | + learned prediction | 94.8 (92.8 to 96.7) | 94.6 (93.1 to 96.1) | 88.7 (85.3 to 91.5) | 81.4 (78.2 to 84.4) |
| 8 | true future (oracle, test only) | 94.7 (92.8 to 96.5) | 94.1 (92.3 to 95.8) | 91.6 (88.1 to 94.3) | 82.0 (79.0 to 84.8) |
| 9 | + predictive shield | 95.3 (93.7 to 96.9) | 94.4 (92.6 to 96.1) | 89.2 (86.0 to 92.5) | 80.7 (78.0 to 83.4) |

## Sweep: sensor delay (seconds), success

| Row | Version | 0 | 0.1 | 0.3 | 0.5 |
|---|---|---|---|---|---|
| 1 | DQN, five fixed commands | 31.6 (26.9 to 36.7) | 32.7 (27.2 to 38.4) | 31.3 (27.4 to 35.4) | 27.2 (24.0 to 30.4) |
| 2 | PPO without sideways motion | 70.6 (67.3 to 73.9) | 68.0 (64.9 to 71.2) | 66.8 (63.0 to 70.6) | 64.0 (61.0 to 67.1) |
| 3 | Omnidirectional PPO | 79.9 (76.9 to 82.9) | 77.8 (74.2 to 81.5) | 72.3 (69.6 to 75.1) | 67.7 (64.1 to 71.5) |
| 4 | + LSTM memory | 74.1 (70.7 to 77.0) | 74.1 (70.6 to 77.4) | 70.2 (65.9 to 74.3) | 67.8 (63.6 to 71.8) |
| 5 | + safety shield | 86.1 (83.9 to 88.4) | 81.9 (79.2 to 84.5) | 74.5 (71.4 to 77.4) | 67.0 (63.7 to 70.3) |
| 6 | + constant-velocity prediction | 93.7 (91.4 to 95.8) | 90.6 (88.4 to 92.8) | 87.7 (85.1 to 90.1) | 81.9 (78.4 to 85.2) |
| 7 | + learned prediction | 94.8 (92.8 to 96.7) | 92.1 (90.2 to 93.9) | 89.0 (86.7 to 91.2) | 84.2 (81.6 to 86.6) |
| 8 | true future (oracle, test only) | 94.7 (92.8 to 96.5) | 94.2 (92.4 to 95.9) | 91.7 (89.5 to 93.7) | 90.4 (88.2 to 92.6) |
| 9 | + predictive shield | 95.3 (93.7 to 96.9) | 94.7 (92.7 to 96.5) | 93.3 (91.3 to 95.0) | 89.8 (87.2 to 92.3) |

## Sweep: erratic obstacles (random turns per second), success

| Row | Version | 0 | 0.25 | 0.5 | 1 | 2 |
|---|---|---|---|---|---|---|
| 1 | DQN, five fixed commands | 14.2 (11.0 to 17.7) | 23.2 (19.1 to 27.3) | 31.0 (26.3 to 35.5) | 38.3 (35.0 to 41.8) | 47.2 (42.5 to 52.8) |
| 2 | PPO without sideways motion | 54.1 (50.5 to 57.9) | 61.7 (57.6 to 65.9) | 59.3 (55.8 to 63.0) | 68.9 (65.5 to 71.9) | 75.5 (72.3 to 78.4) |
| 3 | Omnidirectional PPO | 66.6 (63.0 to 70.4) | 70.8 (67.1 to 74.5) | 68.8 (65.3 to 72.1) | 76.6 (73.5 to 79.6) | 81.8 (78.3 to 85.0) |
| 4 | + LSTM memory | 62.4 (57.5 to 66.4) | 65.1 (59.2 to 70.0) | 65.5 (61.5 to 69.3) | 72.8 (68.8 to 76.2) | 78.9 (73.8 to 82.7) |
| 5 | + safety shield | 73.2 (69.9 to 76.7) | 76.4 (73.2 to 79.5) | 75.7 (72.0 to 79.2) | 81.8 (79.1 to 84.3) | 88.3 (85.6 to 90.7) |
| 6 | + constant-velocity prediction | 87.8 (85.2 to 90.1) | 87.2 (84.2 to 90.1) | 87.7 (84.8 to 90.6) | 85.1 (82.7 to 87.3) | 90.7 (88.8 to 92.6) |
| 7 | + learned prediction | 86.8 (83.6 to 89.8) | 87.9 (84.6 to 91.2) | 88.5 (85.7 to 91.0) | 88.6 (86.4 to 90.6) | 91.8 (89.5 to 93.9) |
| 8 | true future (oracle, test only) | 88.2 (85.7 to 90.7) | 89.8 (86.8 to 93.1) | 91.1 (89.1 to 92.9) | 93.6 (91.9 to 95.2) | 95.8 (94.1 to 97.4) |
| 9 | + predictive shield | 93.3 (90.8 to 95.5) | 90.8 (88.5 to 92.9) | 89.8 (87.0 to 92.5) | 90.1 (87.9 to 92.1) | 92.8 (91.0 to 94.4) |

## Behaviour on C4, normal sensors

| Row | Version | Time (s) | Path (m) | Clearance (m) | Worst 10% (m) | Corrected steps (%) | Timeouts (%) | Hidden collisions (%) |
|---|---|---|---|---|---|---|---|---|
| 1 | DQN, five fixed commands | 21.2 | 10.5 | 0.13 | -0.085 | 0.0 | 18.0 | 0.1 |
| 2 | PPO without sideways motion | 7.1 | 5.6 | 0.32 | -0.087 | 0.0 | 0.0 | 0.4 |
| 3 | Omnidirectional PPO | 6.4 | 6.2 | 0.41 | -0.071 | 0.0 | 0.0 | 0.0 |
| 4 | + LSTM memory | 6.3 | 6.1 | 0.37 | -0.079 | 0.0 | 0.0 | 0.0 |
| 5 | + safety shield | 6.9 | 6.6 | 0.42 | -0.038 | 9.5 | 0.0 | 0.0 |
| 6 | + constant-velocity prediction | 7.6 | 7.3 | 0.51 | -0.012 | 5.4 | 0.0 | 0.0 |
| 7 | + learned prediction | 7.5 | 7.2 | 0.53 | -0.003 | 5.0 | 0.0 | 0.0 |
| 8 | true future (oracle, test only) | 7.5 | 7.2 | 0.53 | -0.001 | 5.5 | 0.0 | 0.0 |
| 9 | + predictive shield | 9.2 | 8.1 | 0.59 | 0.028 | 18.9 | 0.1 | 0.0 |

## Differences in success (points)

Bold: the interval does not include 0.

| Rows | C4, nominal | heldout_erratic, nominal | heldout_chaser, nominal | C4, delay_3 | heldout_erratic, delay_3 | heldout_chaser, delay_3 |
|---|---|---|---|---|---|---|
| 2 minus 1 | **+39.0 (+33.5 to +44.8)** | **+28.4 (+21.7 to +34.1)** | **+17.7 (+14.7 to +20.8)** | **+35.5 (+30.2 to +40.5)** | **+28.2 (+23.9 to +32.4)** | **+17.8 (+15.2 to +20.5)** |
| 3 minus 2 | **+9.3 (+5.3 to +13.2)** | **+9.0 (+4.4 to +13.4)** | **+10.8 (+7.9 to +14.1)** | **+5.5 (+1.7 to +9.4)** | +2.6 (-1.3 to +6.4) | **+7.4 (+4.8 to +10.3)** |
| 4 minus 3 | **-5.8 (-9.8 to -2.0)** | **-4.9 (-9.4 to -0.8)** | **-5.9 (-8.6 to -3.1)** | -2.1 (-6.5 to +2.0) | -0.3 (-4.0 to +3.5) | **-4.4 (-7.7 to -1.0)** |
| 5 minus 3 | **+6.2 (+3.2 to +9.3)** | **+8.2 (+4.7 to +11.8)** | -1.0 (-3.8 to +1.8) | +2.2 (-0.8 to +5.1) | +1.9 (-1.6 to +5.3) | -1.3 (-4.6 to +2.1) |
| 6 minus 5 | **+7.6 (+4.6 to +10.5)** | **+8.9 (+5.6 to +12.2)** | +0.5 (-3.3 to +4.6) | **+13.2 (+9.9 to +16.5)** | **+14.8 (+10.5 to +19.1)** | +4.5 (-0.3 to +9.5) |
| 7 minus 5 | **+8.7 (+6.1 to +11.4)** | **+10.2 (+6.9 to +13.8)** | **+4.2 (+1.0 to +7.8)** | **+14.5 (+11.0 to +17.8)** | **+15.0 (+11.1 to +19.4)** | **+5.6 (+1.8 to +9.5)** |
| 7 minus 6 | +1.1 (-1.6 to +3.8) | +1.3 (-1.6 to +4.2) | +3.7 (-0.1 to +7.9) | +1.3 (-1.6 to +4.3) | +0.2 (-4.1 to +4.6) | +1.1 (-3.3 to +5.7) |
| 8 minus 7 | -0.1 (-1.5 to +1.4) | +3.0 (+0.0 to +6.0) | +0.3 (-1.8 to +2.4) | **+2.7 (+0.6 to +4.9)** | **+11.1 (+7.9 to +14.0)** | +1.1 (-2.0 to +4.4) |
| 9 minus 7 | +0.5 (-2.0 to +3.0) | +2.1 (-1.9 to +6.0) | **-10.0 (-13.2 to -7.0)** | **+4.3 (+1.5 to +7.3)** | **+7.3 (+3.1 to +11.5)** | **-6.2 (-9.6 to -3.2)** |
