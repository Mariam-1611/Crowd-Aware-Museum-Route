# Phase 2 Proposal Experiments (E3, E4, E6)

## E3: reward-weight sensitivity

5 seeds x 2 days at 19,000/day (evaluated under default balanced reward scale for return comparability).

| Variant (w_enjoy, w_wait) | Compliance | Default-scale return | Top-3 interest (%) | Halls seen | Total wait (min) | On time (%) | Overcrowded (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `balanced` (1.00, 0.50) | 1.0 | 0.604 ± 0.035 | 24.5 ± 2.0 | 1.36 | 13.8 | 56.1 | 43.0 |
| `interest_heavy` (1.50, 0.35) | 1.0 | 0.594 ± 0.023 | 27.8 ± 1.6 | 1.55 | 18.5 | 60.7 | 43.2 |
| `wait_averse` (0.80, 0.80) | 1.0 | 0.511 ± 0.043 | 19.6 ± 1.6 | 1.13 | 9.4 | 45.5 | 43.1 |
| `balanced` (1.00, 0.50) | 0.3 | 0.103 ± 0.020 | 10.4 ± 0.6 | 0.86 | 11.9 | 33.0 | 49.2 |
| `interest_heavy` (1.50, 0.35) | 0.3 | 0.096 ± 0.023 | 12.8 ± 1.4 | 0.95 | 14.3 | 34.7 | 49.6 |
| `wait_averse` (0.80, 0.80) | 0.3 | 0.104 ± 0.021 | 8.5 ± 0.5 | 0.70 | 8.4 | 25.8 | 45.8 |

## E4: observation noise and sensor delay (H4)

10 seeds x 2 days at 19,000/day. Noise/delay affect the crowd observations only; physical queue waits reflect the true crowd.

### Observation noise sweep (delay = 0 min)

| Noise SD | Return (c=1.0) | Wait min (c=1.0) | Return (c=0.3) | paired t p vs 0.0 (c=1.0) |
|---:|---:|---:|---:|---:|
| 0.00 | 0.598 ± 0.031 | 14.1 | 0.134 ± 0.032 | — |
| 0.05 | 0.598 ± 0.034 | 14.3 | 0.130 ± 0.025 | 9.82e-01 |
| 0.10 | 0.592 ± 0.043 | 14.6 | 0.135 ± 0.027 | 3.02e-01 |
| 0.20 | 0.584 ± 0.043 | 15.2 | 0.120 ± 0.021 | 1.94e-02 |

### Sensor delay sweep (noise SD = 0.04)

| Delay (min) | Return (c=1.0) | Wait min (c=1.0) | Return (c=0.3) | paired t p vs 0 (c=1.0) |
|---:|---:|---:|---:|---:|
| 0 | 0.594 ± 0.041 | 14.3 | 0.130 ± 0.031 | — |
| 5 | 0.578 ± 0.045 | 15.2 | 0.129 ± 0.031 | 5.06e-02 |
| 15 | 0.513 ± 0.039 | 17.6 | 0.121 ± 0.023 | 1.82e-06 |
| 30 | 0.473 ± 0.042 | 18.8 | 0.116 ± 0.016 | 1.37e-06 |

## E6: generalization to unseen tour-group routes and unseen visitor-type mix

10 seeds x 2 days at 19,000/day (policies trained only on default peak routes & visitor mix).

### unseen_routes (compliance 1.0)

| Method | Return | Top-3 (%) | Wait (min) | On time (%) | Wilcoxon p (Holm) vs DQN |
|---|---:|---:|---:|---:|---:|
| `shared_dqn` | 0.548 ± 0.061 | 24.6 | 15.9 | 58.6 | — |
| `forecast_orienteering` | 0.543 ± 0.022 | 34.6 | 18.7 | 34.1 | 3.8e-01 |
| `orienteering` | 0.415 ± 0.019 | 34.5 | 23.1 | 31.8 | 7.8e-03 |
| `interests_only` | -0.042 ± 0.024 | 43.0 | 35.3 | 25.9 | 7.8e-03 |
| `random` | -0.507 ± 0.033 | 9.6 | 14.9 | 5.2 | 7.8e-03 |

### unseen_routes (compliance 0.3)

| Method | Return | Top-3 (%) | Wait (min) | On time (%) | Wilcoxon p (Holm) vs DQN |
|---|---:|---:|---:|---:|---:|
| `shared_dqn` | 0.126 ± 0.018 | 11.0 | 11.6 | 33.2 | — |
| `forecast_orienteering` | -0.267 ± 0.020 | 17.8 | 22.7 | 18.4 | 7.8e-03 |
| `orienteering` | -0.267 ± 0.033 | 17.5 | 22.2 | 18.2 | 7.8e-03 |
| `interests_only` | -0.398 ± 0.024 | 17.2 | 23.8 | 19.3 | 7.8e-03 |
| `random` | -0.468 ± 0.028 | 10.8 | 15.0 | 5.9 | 7.8e-03 |

### unseen_personas (compliance 1.0)

| Method | Return | Top-3 (%) | Wait (min) | On time (%) | Wilcoxon p (Holm) vs DQN |
|---|---:|---:|---:|---:|---:|
| `shared_dqn` | 0.557 ± 0.033 | 23.3 | 13.7 | 56.7 | — |
| `forecast_orienteering` | 0.421 ± 0.022 | 29.1 | 18.1 | 33.5 | 7.8e-03 |
| `orienteering` | 0.363 ± 0.022 | 30.4 | 20.6 | 31.3 | 7.8e-03 |
| `interests_only` | -0.102 ± 0.034 | 39.9 | 35.3 | 25.6 | 7.8e-03 |
| `random` | -0.523 ± 0.023 | 9.6 | 14.8 | 5.1 | 7.8e-03 |

### unseen_personas (compliance 0.3)

| Method | Return | Top-3 (%) | Wait (min) | On time (%) | Wilcoxon p (Holm) vs DQN |
|---|---:|---:|---:|---:|---:|
| `shared_dqn` | 0.109 ± 0.026 | 10.2 | 11.1 | 32.5 | — |
| `forecast_orienteering` | -0.308 ± 0.023 | 16.5 | 22.4 | 18.3 | 7.8e-03 |
| `orienteering` | -0.319 ± 0.030 | 16.6 | 22.5 | 17.9 | 7.8e-03 |
| `interests_only` | -0.457 ± 0.022 | 16.9 | 24.0 | 17.6 | 7.8e-03 |
| `random` | -0.487 ± 0.018 | 11.0 | 14.9 | 5.8 | 7.8e-03 |
