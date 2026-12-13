# Phase 1 setting with a forecast-aware baseline and paired tests

One visitor per episode (unchanged Phase 1 `MuseumEnv`), peak season, 10 seeds x 50 episodes. Every method runs on exactly the same episodes, so the tests are **paired** (paired t-test and Wilcoxon signed-rank on per-seed means vs DQN), **Holm-corrected** across each table.

## Compliance 1.00

| Method | Return | On time: % / return | Early: % / return | Late or out: % / return | Top-3 (%) | Wait (min) | ms/rec | paired t p (Holm) | Wilcoxon p (Holm) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dqn | 1.045 ± 0.088 | 35.8 / 1.289 | 55.2 / 1.001 | 9.0 / 0.251 | 36.7 ± 4.5 | 5.1 ± 1.0 | 0.26 | — | — |
| forecast_orienteering | 1.091 ± 0.077 | 45.4 / 1.454 | 34.8 / 1.030 | 19.8 / 0.381 | 45.6 ± 2.9 | 6.5 ± 0.7 | 6.49 | 2.6e-02 | 5.5e-02 |
| orienteering | 0.994 ± 0.063 | 42.2 / 1.321 | 38.4 / 0.982 | 19.4 / 0.330 | 44.9 ± 3.5 | 9.7 ± 0.9 | 0.72 | 9.6e-02 | 1.1e-01 |
| interests_only | 0.715 ± 0.063 | 39.6 / 1.220 | 29.2 / 0.887 | 31.2 / -0.084 | 50.9 ± 3.1 | 14.1 ± 2.2 | 0.06 | 3.0e-06 | 1.4e-02 |
| shortest_path | 0.842 ± 0.091 | 26.6 / 1.242 | 62.8 / 0.767 | 10.6 / 0.259 | 20.1 ± 2.5 | 6.3 ± 0.8 | 0.76 | 2.3e-06 | 1.4e-02 |
| most_popular | 0.665 ± 0.085 | 44.6 / 1.073 | 32.4 / 0.654 | 23.0 / -0.096 | 36.9 ± 4.1 | 15.7 ± 1.5 | 0.87 | 2.3e-06 | 1.4e-02 |
| shortest_wait | 0.466 ± 0.061 | 34.2 / 0.862 | 49.6 / 0.453 | 16.2 / -0.337 | 15.0 ± 1.7 | 1.9 ± 0.3 | 1.30 | 6.0e-08 | 1.4e-02 |
| random | -0.245 ± 0.091 | 7.0 / 0.605 | 53.8 / 0.026 | 39.2 / -0.762 | 11.1 ± 2.3 | 3.7 ± 1.2 | 0.03 | 2.2e-09 | 1.4e-02 |

## Compliance 0.30

| Method | Return | On time: % / return | Early: % / return | Late or out: % / return | Top-3 (%) | Wait (min) | ms/rec | paired t p (Holm) | Wilcoxon p (Holm) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dqn | 0.167 ± 0.145 | 29.0 / 0.715 | 36.4 / 0.405 | 34.6 / -0.548 | 19.5 ± 2.7 | 6.4 ± 1.6 | 0.10 | — | — |
| forecast_orienteering | 0.107 ± 0.134 | 24.4 / 0.766 | 38.2 / 0.363 | 37.4 / -0.600 | 20.2 ± 2.4 | 6.8 ± 1.8 | 6.11 | 2.4e-01 | 2.5e-01 |
| orienteering | 0.120 ± 0.145 | 22.6 / 0.760 | 40.8 / 0.391 | 36.6 / -0.588 | 20.1 ± 3.3 | 6.0 ± 1.3 | 0.65 | 2.6e-01 | 2.6e-01 |
| interests_only | 0.061 ± 0.102 | 24.2 / 0.767 | 35.2 / 0.352 | 40.6 / -0.609 | 20.5 ± 3.0 | 6.6 ± 1.8 | 0.05 | 1.7e-02 | 2.3e-02 |
| shortest_path | 0.129 ± 0.121 | 23.0 / 0.790 | 41.4 / 0.401 | 35.6 / -0.639 | 19.9 ± 3.4 | 6.6 ± 1.4 | 0.92 | 2.6e-01 | 2.6e-01 |
| most_popular | 0.100 ± 0.107 | 23.8 / 0.763 | 38.2 / 0.366 | 38.0 / -0.596 | 20.3 ± 2.9 | 7.0 ± 1.8 | 0.83 | 1.9e-01 | 1.5e-01 |
| shortest_wait | 0.076 ± 0.105 | 23.0 / 0.770 | 39.8 / 0.318 | 37.2 / -0.619 | 18.9 ± 2.4 | 6.0 ± 1.6 | 1.15 | 9.6e-02 | 9.8e-02 |
| random | -0.234 ± 0.103 | 4.8 / 0.640 | 56.6 / 0.060 | 38.6 / -0.757 | 13.4 ± 2.9 | 4.4 ± 1.8 | 0.04 | 8.2e-04 | 1.4e-02 |
