# Visit-length and tour-surge analysis

Answers two mentor points: **9.7 variable episode length** and **section 6 tour-group surge metric**. 10 seeds; same episodes/days for every method (paired tests). Tour-group intervals are replayed from the simulator's own RNG state and checked against its recorded group counts.

## Phase 1 setting (one visitor, compliance 1.0, 50 visits per seed)

### Phase 1

**A. Return by visit length** (mean ± std over seeds; Wilcoxon p vs `dqn`, Holm-corrected within each column)

| Method | short (60-90 min) | medium (90-120 min) | long (120-180 min) |
|---|---:|---:|---:|
| dqn | 0.644 ± 0.163 | 0.865 ± 0.162 | 1.294 ± 0.114 |
| forecast_orienteering | 0.650 ± 0.143 (p=1) | 0.885 ± 0.112 (p=0.77) | 1.372 ± 0.086 (p=0.055) |
| orienteering | 0.649 ± 0.197 (p=1) | 0.828 ± 0.151 (p=0.55) | 1.215 ± 0.079 (p=0.19) |
| most_popular | 0.403 ± 0.158 (p=0.018) | 0.463 ± 0.144 (p=0.0078) | 0.865 ± 0.072 (p=0.0078) |
| random | -0.521 ± 0.156 (p=0.0078) | -0.233 ± 0.179 (p=0.0078) | -0.126 ± 0.116 (p=0.0078) |

Visitors per seed in each bucket: short ≈ 11, medium ≈ 12, long ≈ 26.

**B. Tour-group surge avoidance** (share of hall visits that arrive while a tour group is in the same hall)

| Method | Hall visits during a tour group | Tutankhamun visits during a tour group | Wait when a tour group is inside (min) | Wait otherwise (min) | Hall visits per visitor |
|---|---:|---:|---:|---:|---:|
| dqn | 44.0 ± 5.5 % | 66.6 ± 11.1 % | 3.7 ± 0.9 | 0.7 ± 0.2 | 1.91 ± 0.14 |
| forecast_orienteering | 49.7 ± 3.4 % | 72.9 ± 7.2 % | 4.0 ± 0.6 | 0.8 ± 0.3 | 2.23 ± 0.11 |
| orienteering | 48.5 ± 2.6 % | 73.7 ± 4.8 % | 7.1 ± 1.1 | 1.1 ± 0.2 | 2.11 ± 0.13 |
| most_popular | 65.3 ± 2.8 % | 77.9 ± 5.9 % | 10.7 ± 1.2 | 2.1 ± 0.6 | 1.89 ± 0.10 |
| random | 33.7 ± 5.9 % | 83.3 ± 15.0 % | 7.8 ± 2.7 | 0.5 ± 0.3 | 1.07 ± 0.14 |

Collision-rate Wilcoxon p vs `dqn` (Holm): forecast_orienteering 0.02, orienteering 0.02, most_popular 0.0078, random 0.018.

## Phase 2 (19,000 visitors/day, compliance 1.0, 1 day per seed)

### Phase 2, compliance 1.0

**A. Return by visit length** (mean ± std over seeds; Wilcoxon p vs `shared_dqn`, Holm-corrected within each column)

| Method | short (60-90 min) | medium (90-120 min) | long (120-180 min) |
|---|---:|---:|---:|
| shared_dqn | 0.253 ± 0.071 | 0.624 ± 0.060 | 0.764 ± 0.037 |
| shared_ppo | -0.029 ± 0.052 (p=0.0098) | 0.417 ± 0.055 (p=0.0098) | 0.561 ± 0.068 (p=0.0098) |
| phase1_dqn | 0.151 ± 0.102 (p=0.0098) | 0.356 ± 0.063 (p=0.0098) | 0.521 ± 0.068 (p=0.0098) |
| forecast_orienteering | 0.210 ± 0.060 (p=0.19) | 0.455 ± 0.094 (p=0.0098) | 0.552 ± 0.036 (p=0.0098) |
| orienteering | 0.193 ± 0.042 (p=0.13) | 0.404 ± 0.052 (p=0.0098) | 0.469 ± 0.060 (p=0.0098) |
| most_popular | 0.143 ± 0.044 (p=0.0098) | 0.171 ± 0.064 (p=0.0098) | 0.110 ± 0.036 (p=0.0098) |

Visitors per seed in each bucket: short ≈ 94, medium ≈ 95, long ≈ 179.

**B. Tour-group surge avoidance** (share of hall visits that arrive while a tour group is in the same hall)

| Method | Hall visits during a tour group | Tutankhamun visits during a tour group | Wait when a tour group is inside (min) | Wait otherwise (min) | Hall visits per visitor |
|---|---:|---:|---:|---:|---:|
| shared_dqn | 37.6 ± 4.7 % | 35.0 ± 13.3 % | 11.9 ± 1.1 | 3.6 ± 0.7 | 1.34 ± 0.07 |
| shared_ppo | 32.7 ± 5.1 % | 40.4 ± 19.8 % | 14.4 ± 2.1 | 4.8 ± 1.4 | 1.05 ± 0.11 |
| phase1_dqn | 42.8 ± 5.4 % | 42.4 ± 12.0 % | 14.7 ± 2.8 | 5.1 ± 1.4 | 1.37 ± 0.16 |
| forecast_orienteering | 43.7 ± 2.5 % | 57.3 ± 10.0 % | 12.9 ± 0.7 | 4.1 ± 0.6 | 1.65 ± 0.05 |
| orienteering | 47.7 ± 1.9 % | 54.6 ± 5.3 % | 15.2 ± 0.8 | 4.7 ± 0.8 | 1.57 ± 0.04 |
| most_popular | 64.1 ± 1.9 % | 73.6 ± 2.9 % | 26.2 ± 1.3 | 7.5 ± 0.8 | 1.31 ± 0.03 |

Collision-rate Wilcoxon p vs `shared_dqn` (Holm): shared_ppo 0.0098, phase1_dqn 0.0098, forecast_orienteering 0.0098, orienteering 0.0098, most_popular 0.0098.

## Phase 2 (19,000 visitors/day, compliance 0.3, 1 day per seed)

### Phase 2, compliance 0.3

**A. Return by visit length** (mean ± std over seeds; Wilcoxon p vs `shared_dqn`, Holm-corrected within each column)

| Method | short (60-90 min) | medium (90-120 min) | long (120-180 min) |
|---|---:|---:|---:|
| shared_dqn | -0.100 ± 0.038 | 0.152 ± 0.059 | 0.211 ± 0.029 |
| shared_ppo | -0.173 ± 0.108 (p=0.037) | 0.107 ± 0.049 (p=0.11) | 0.189 ± 0.040 (p=0.32) |
| phase1_dqn | -0.526 ± 0.080 (p=0.0098) | -0.070 ± 0.091 (p=0.0098) | -0.167 ± 0.098 (p=0.0098) |
| forecast_orienteering | -0.538 ± 0.095 (p=0.0098) | -0.091 ± 0.055 (p=0.0098) | -0.332 ± 0.084 (p=0.0098) |
| orienteering | -0.562 ± 0.038 (p=0.0098) | -0.061 ± 0.051 (p=0.0098) | -0.311 ± 0.044 (p=0.0098) |
| most_popular | -0.554 ± 0.074 (p=0.0098) | -0.059 ± 0.058 (p=0.0098) | -0.354 ± 0.042 (p=0.0098) |

Visitors per seed in each bucket: short ≈ 94, medium ≈ 95, long ≈ 179.

**B. Tour-group surge avoidance** (share of hall visits that arrive while a tour group is in the same hall)

| Method | Hall visits during a tour group | Tutankhamun visits during a tour group | Wait when a tour group is inside (min) | Wait otherwise (min) | Hall visits per visitor |
|---|---:|---:|---:|---:|---:|
| shared_dqn | 32.2 ± 6.3 % | 76.0 ± 6.1 % | 20.6 ± 1.6 | 8.2 ± 0.9 | 0.83 ± 0.04 |
| shared_ppo | 36.5 ± 3.1 % | 80.5 ± 6.0 % | 22.7 ± 1.3 | 7.5 ± 0.9 | 0.92 ± 0.08 |
| phase1_dqn | 39.1 ± 3.0 % | 82.1 ± 3.6 % | 23.7 ± 1.3 | 9.4 ± 0.7 | 1.22 ± 0.07 |
| forecast_orienteering | 41.0 ± 3.9 % | 83.5 ± 4.3 % | 24.3 ± 1.5 | 9.8 ± 0.3 | 1.35 ± 0.02 |
| orienteering | 39.4 ± 2.8 % | 85.0 ± 3.6 % | 23.5 ± 1.4 | 9.9 ± 0.3 | 1.33 ± 0.02 |
| most_popular | 42.1 ± 3.7 % | 84.5 ± 4.1 % | 24.6 ± 1.2 | 10.0 ± 0.5 | 1.34 ± 0.03 |

Collision-rate Wilcoxon p vs `shared_dqn` (Holm): shared_ppo 0.014, phase1_dqn 0.0098, forecast_orienteering 0.0098, orienteering 0.0098, most_popular 0.0098.
