# Experiment E2: Phase 2 Observation Ablations (H3)

- **Seeds:** 5 per ablation x 3 simulated days at 19,000 visitors/day (`adoption = 0.30`)
- Tests isolated feature removal: `no_routed` (zeros out mean-field routed counts), `no_crowd` (zeros out occupancy + routed), and `no_personalization` (zeros out visitor interest).

## Compliance 1.00 · 19,000 visitors/day

| Method | Visitor return | On time: % / return | Early: % / return | Late or out: % / return | Top-3 interest (%) | Total wait (min) | Overcrowded hall-time (%) | ms/rec | paired t p (Holm) | Wilcoxon p (Holm) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| shared_dqn | 0.598 ± 0.035 | 55.2 / 0.839 | 35.6 / 0.467 | 9.1 / -0.300 | 24.1 ± 2.0 | 13.5 ± 1.5 | 43.0 ± 0.7 | 0.210 | — | — |
| no_routed | 0.578 ± 0.048 | 59.8 / 0.819 | 28.6 / 0.466 | 11.5 / -0.377 | 24.4 ± 1.7 | 15.7 ± 2.2 | 43.7 ± 0.3 | 0.237 | 1.1e-01 | 1.9e-01 |
| no_crowd | 0.567 ± 0.019 | 60.9 / 0.801 | 26.5 / 0.464 | 12.7 / -0.337 | 24.3 ± 0.9 | 15.4 ± 1.5 | 43.6 ± 1.4 | 0.276 | 3.2e-02 | 1.9e-01 |
| no_personalization | 0.467 ± 0.043 | 61.4 / 0.671 | 29.1 / 0.336 | 9.5 / -0.461 | 15.9 ± 1.6 | 14.9 ± 1.6 | 44.0 ± 1.3 | 0.289 | 1.3e-03 | 1.9e-01 |

## Compliance 0.30 · 19,000 visitors/day

| Method | Visitor return | On time: % / return | Early: % / return | Late or out: % / return | Top-3 interest (%) | Total wait (min) | Overcrowded hall-time (%) | ms/rec | paired t p (Holm) | Wilcoxon p (Holm) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| shared_dqn | 0.126 ± 0.025 | 35.8 / 0.502 | 53.4 / 0.057 | 10.8 / -0.774 | 10.7 ± 1.1 | 12.1 ± 1.1 | 48.9 ± 0.9 | 0.213 | — | — |
| no_routed | 0.124 ± 0.022 | 34.3 / 0.507 | 54.6 / 0.064 | 11.2 / -0.757 | 10.9 ± 0.2 | 12.2 ± 0.8 | 48.6 ± 0.5 | 0.228 | 1.0e+00 | 1.0e+00 |
| no_crowd | 0.129 ± 0.029 | 35.5 / 0.492 | 54.2 / 0.060 | 10.3 / -0.739 | 10.7 ± 0.6 | 12.1 ± 0.4 | 48.1 ± 1.0 | 0.200 | 1.0e+00 | 1.0e+00 |
| no_personalization | 0.117 ± 0.012 | 33.7 / 0.490 | 57.0 / 0.048 | 9.2 / -0.806 | 9.7 ± 0.6 | 11.5 ± 0.5 | 48.0 ± 1.5 | 0.174 | 1.0e+00 | 1.0e+00 |
