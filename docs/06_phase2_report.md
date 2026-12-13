# Phase 2 Report: Routing Many Visitors at Once (GEM-RL)

**Date:** December 13, 2026  
**Scope:** Phase 2, where all app users of a day are routed at the same time and the daily load grows from 5,000 to 19,000 visitors, plus full Proposal validation (`E2`–`E6`, `H1`–`H4`).

Phase 1 remains intact (29 Phase 1 tests), and Phase 2 adds 27 tests (**56 tests total**, all passing).

---

## 1. Summary

In Phase 1 the crowd did not respond to our recommendations. In Phase 2 all app users share one policy and their own presence adds to hall occupancy (`agent_scale = 10` real users per simulated agent), creating the non-stationarity feedback loop flagged in mentor section 9.7.

What we built and verified:

* **Event-driven full-day simulator** (`src/gemrl/phase2/multi_env.py`) with timed-entry app arrivals, Phase 1 tour groups and non-app background visitors, an exponentially decayed routed-count signal (15-min half-life, read-only during observation queries so terminal `final_obs` never jumps the routed clock), and configurable observation noise/sensor delay (`obs_noise_sd`, `delay_min`).
* **Shared learners & baselines** (`src/gemrl/phase2/agents.py`, `src/gemrl/baselines/policies.py`, `src/gemrl/phase2/forecast_baseline.py`): Shared Double-DQN, Shared PPO, `phase1_dqn` transfer, `forecast_orienteering` (oracle background forecast), and all 6 single-visitor baselines (including `interests_only` for Proposal `H2`).
* **Main results at 19,000 visitors/day** (`10` seeds × `3` simulated days, paired t-test and Wilcoxon signed-rank with Holm correction):

| 19,000 visitors/day | `shared_dqn` | `forecast_orienteering` | `orienteering` | `phase1_dqn` | `shared_ppo` | `interests_only` |
|---|---:|---:|---:|---:|---:|---:|
| Return, `c = 1.0` | **0.598 ± 0.042** | 0.449 ± 0.015 | 0.389 ± 0.016 | 0.387 ± 0.055 | 0.384 ± 0.042 | -0.113 ± 0.033 |
| On time (%), `c = 1.0` | **58.5 %** | 34.2 % | 33.2 % | 29.4 % | 29.1 % | 25.9 % |
| Wait per user (min), `c = 1.0` | 13.8 | 18.8 | 21.2 | 18.8 | **10.5** | 37.3 |
| Return, `c = 0.3` | **0.122 ± 0.021** | -0.303 ± 0.022 | -0.294 ± 0.018 | -0.215 ± 0.062 | 0.075 ± 0.050 | -0.438 ± 0.021 |
| Late or out (%), `c = 0.3` | **10.5 %** | 43.5 % | 42.4 % | 39.6 % | 15.4 % | 51.2 % |

* `shared_dqn` statistically outperforms every other method across all four load stages at `c = 0.3` (Wilcoxon Holm $p = 0.018$) and from `9,500` to `19,000` visitors/day at `c = 1.0` ($p = 0.018$). At `5,000/day, c = 1.0`, it ties with `forecast_orienteering` (`1.037` vs `1.009`, $p = 0.17$) and `phase1_dqn` (`1.003`, $p = 0.17$).
* **Hypothesis `H1`–`H4` verification:**
  * `H1`: `shared_dqn` beats all baselines on total return at `9,500–19,000/day`.
  * `H2`: `shared_dqn` waits nearly 3× less than `interests_only` (`13.8` vs `37.3` min) and matches nearly 2× more top-3 interests than `shortest_wait` (`24.0%` vs `12.7%`).
  * `H3` (`E2` ablations): Removing personalization drops return from `0.598` to `0.467` ($p = 0.0013$); removing crowd info drops return to `0.567` ($p = 0.032$); removing `routed` counts lowers return to `0.578` and increases waits (`13.5 -> 15.7` min).
  * `H4` (`E4` noise & delay): Performance degrades gracefully under observation noise up to `0.20` SD (`0.598 -> 0.584`) and sensor delays up to `30` min (`0.594 -> 0.473`, still above `orienteering`).

---

## 2. Learning Curves & Load Scaling

![Shared DQN](../results_phase2/figures/shared_dqn_learning_curve.png)
![Shared PPO](../results_phase2/figures/shared_ppo_learning_curve.png)
![Load scaling](../results_phase2/figures/phase2_load_scaling.png)

* Full per-load tables are in [results_phase2/phase2_results.md](../results_phase2/phase2_results.md).
* Inference latency for `shared_dqn` is `~0.20–0.26` ms/recommendation (vs `3.4–8.2` ms for `forecast_orienteering`).

---

## 3. Sweeps & Proposal Experiments (`E2`–`E10`)

### 3.1 `E2`: Observation Ablations (`scripts/phase2_ablations.py`)

5 seeds × 3 days at `19,000/day`, `c = 1.00`:

| Method | Return | Top-3 (%) | Total wait (min) | Overcrowded (%) | paired t p (Holm) |
|---|---:|---:|---:|---:|---:|
| `shared_dqn` | **0.598 ± 0.035** | 24.1 ± 2.0 | **13.5 ± 1.5** | **43.0 ± 0.7** | — |
| `no_routed` | 0.578 ± 0.048 | 24.4 ± 1.7 | 15.7 ± 2.2 | 43.7 ± 0.3 | `1.1e-01` |
| `no_crowd` | 0.567 ± 0.019 | 24.3 ± 0.9 | 15.4 ± 1.5 | 43.6 ± 1.4 | `3.2e-02` |
| `no_personalization` | 0.467 ± 0.043 | 15.9 ± 1.6 | 14.9 ± 1.6 | 44.0 ± 1.3 | `1.3e-03` |

![Ablations](../results_phase2/figures/phase2_ablations.png)

### 3.2 `E3`: Reward-Weight Sensitivity (`scripts/phase2_proposal_experiments.py`)

5 seeds × 2 days at `19,000/day`, evaluated under default balanced reward scale:

| Variant (`w_enjoy`, `w_wait`) | Return (`c=1.0`) | Top-3 (`c=1.0`) | Wait (`c=1.0`) | On time (`c=1.0`) | Return (`c=0.3`) |
|---|---:|---:|---:|---:|---:|
| `balanced` (1.00, 0.50) | **0.604 ± 0.035** | 24.5 % | 13.8 min | 56.1 % | 0.103 ± 0.020 |
| `interest_heavy` (1.50, 0.35) | 0.594 ± 0.023 | **27.8 %** | 18.5 min | **60.7 %** | 0.096 ± 0.023 |
| `wait_averse` (0.80, 0.80) | 0.511 ± 0.043 | 19.6 % | **9.4 min** | 45.5 % | **0.104 ± 0.021** |

### 3.3 `E4`: Observation Noise & Sensor Delay (`scripts/phase2_proposal_experiments.py`)

10 seeds × 2 days at `19,000/day`:
* **Noise SD (`0.00 -> 0.05 -> 0.10 -> 0.20` at delay 0):** Return (`c=1.0`) = `0.598 -> 0.598 -> 0.592 -> 0.584`; (`c=0.3`) = `0.134 -> 0.130 -> 0.135 -> 0.120`.
* **Sensor Delay (`0 -> 5 -> 15 -> 30` min at noise 0.04):** Return (`c=1.0`) = `0.594 -> 0.578 -> 0.513 -> 0.473`; (`c=0.3`) = `0.130 -> 0.129 -> 0.121 -> 0.116`.

![E4 noise and delay](../results_phase2/figures/phase2_e4_noise_delay.png)

### 3.4 `E5b`, `E8`, `E9`, `E10` (`scripts/phase2_sweeps.py`)

* **`E5b` (Adoption 10%–70% × Compliance 0.20–1.00):** `shared_dqn` drops from `0.662` (10% adoption) to `0.442` (70% adoption) at `c=1.0`, consistently outperforming `forecast_orienteering` (`0.560 -> 0.306`) and `orienteering` (`0.465 -> 0.307`).
* **`E8` (Scenarios, trained on `peak_season` only):** `shared_dqn` remains #1 across all four schedules at `c=1.0` (`0.595` peak, `0.682` low season, `0.564` Ramadan, `0.672` extended hours) and `c=0.3`.
* **`E9` ($\gamma \in \{0.95, 0.96, 0.97\}$):** `0.567`, `0.594`, `0.595` (`p = 0.32` and `0.96`, no significant difference).
* **`E10` (Hall capacities `×1.0`, `×1.5`, `×2.0`, not retrained):** `shared_dqn` stays #1 at every scale (`0.592 -> 0.724 -> 0.825` at `c=1.0`; `0.129 -> 0.211 -> 0.283` at `c=0.3`; Holm Wilcoxon $p \le 0.020$).

![Adoption x compliance](../results_phase2/figures/phase2_adoption_compliance.png)
![Capacity sensitivity](../results_phase2/figures/phase2_capacity_sensitivity.png)

### 3.5 `E6`: Generalization to Unseen Routes & Visitor Mixes

10 seeds × 2 days at `19,000/day` (unseen shifted tour windows/routes and unseen `10/15/45/30%` visitor-type mix):
* **`unseen_routes`:** `shared_dqn` scores `0.548` at `c=1.0` (matching oracle `forecast_orienteering` `0.543`, $p=0.38$, and beating `orienteering` `0.415`, $p=0.0078$) and `0.126` vs `-0.267` at `c=0.3` ($p=0.0078$).
* **`unseen_personas`:** `shared_dqn` scores `0.557` vs `0.421` (`forecast_orienteering`) at `c=1.0` ($p=0.0078$) and `0.109` vs `-0.308` at `c=0.3` ($p=0.0078$).

---

## 4. Limitations & Remaining Deployment Track Items

* **Synthetic simulator parameters:** Capacities, adoption, walk times, and reward weights are synthetic assumptions documented in `docs/02_assumptions.md` and `docs/05_phase2_assumptions.md`.
* **Agent scale (`B5`):** Each simulated app agent represents 10 real visitors; non-app visitors follow fixed templates.
* **Innovator-track UI deliverables (Weeks 7–8):** This repository covers the **RL simulator, trained models, and evaluation suite** (plus reproducible Docker packaging). The standalone QR Web App UI (Visitor view + Operations view), Feasibility Memo, and Pitch Presentation are the separate deployment/presentation deliverables outside this codebase.
