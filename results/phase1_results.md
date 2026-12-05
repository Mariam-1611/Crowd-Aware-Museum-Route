# Phase 1 Baseline Comparison Results

- **Seeds:** 10 per method x 50 episodes/seed
- **Scenario:** default (peak_season)
- **Compliance:** 1.00

| Method | Return | Top-3 Interest (%) | Halls Seen | Total Wait (min) | Exit Rate (%) | Inference (ms/step) | Welch p vs DQN | Mann-Whitney p |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| dqn | 1.061 ± 0.045 | 38.5 ± 2.6 | 1.96 ± 0.13 | 5.3 ± 0.5 | 97.4 | 0.149 | — | — |
| random | -0.245 ± 0.091 | 11.1 ± 2.3 | 1.05 ± 0.13 | 3.7 ± 1.2 | 64.6 | 0.023 | 3.41e-15 | 1.83e-04 |
| most_popular | 0.665 ± 0.085 | 36.9 ± 4.1 | 1.89 ± 0.10 | 15.7 ± 1.5 | 97.6 | 0.530 | 3.91e-09 | 1.83e-04 |
| shortest_wait | 0.466 ± 0.061 | 15.0 ± 1.7 | 1.77 ± 0.10 | 1.9 ± 0.3 | 96.6 | 0.814 | 1.83e-14 | 1.83e-04 |
| shortest_path | 0.842 ± 0.091 | 20.1 ± 2.5 | 2.26 ± 0.09 | 6.3 ± 0.8 | 98.8 | 0.516 | 1.11e-05 | 1.83e-04 |
| orienteering | 0.994 ± 0.063 | 44.9 ± 3.5 | 2.10 ± 0.12 | 9.7 ± 0.9 | 96.2 | 0.484 | 1.37e-02 | 1.73e-02 |
