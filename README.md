# Crowd-Aware Museum Route Planner (GEM-RL)

Reinforcement Learning simulator and benchmark suite for personalized, crowd-aware route recommendations at the **Grand Egyptian Museum (GEM)**.

The project has two phases. In Phase 1 we route one visitor at a time against a background crowd and compare a Masked Double-DQN with five baselines. In Phase 2 a single shared policy routes all app users of the day at the same time, from `5,000` up to `19,000` visitors/day, so the recommendations themselves change the crowd.

Designed as a lightweight decision-support add-on (QR-code web app on visitors' own devices over museum Wi-Fi, complementary to existing in-gallery guidance such as Atelier Brückner's Tutankhamun path), using only aggregate crowd signals and a short preference profile with **no per-visitor tracking**.

In short: for a single visitor, a route planner that knows the crowd forecast does about as well as RL. The picture changes when many visitors use the app at once. Planners then send everyone to the same "best" hall, and that hall fills up. Our shared policy also sees how many people were recently sent to each hall, so it spreads them out. At 19,000 visitors/day it reaches a mean return of 0.550, against 0.443 for a planner with a perfect crowd forecast, and it does better on all 10 seeds.

---

## Setup

```powershell
conda env create -f environment.yml
conda activate gem-rl
pip install -e .
```

*(If you run PowerShell outside an activated Conda shell, call the environment's `python.exe` directly.)*

## Running Tests & Experiments

```powershell
# 0. Run all unit & integration tests (53 tests)
pytest -v

# ---------- Phase 1: single visitor ----------
# 1. Train Masked Double-DQN across 10 seeds and plot learning curves
python scripts/train_dqn.py --steps 18000
# 2. Evaluate DQN against all 5 baselines (10 seeds x 50 episodes, Welch's t-test & Mann-Whitney U)
python scripts/eval_baselines.py
# 3. Experiment E5: visitor compliance sweep (0.20 -> 1.00)
python scripts/sweep_compliance.py

# ---------- Phase 2: many visitors at once ----------
# Trained checkpoints are included in results_phase2/checkpoints/, so steps 5-8 run without retraining.
# 4. (optional, ~1 h on CPU) train the shared policies: 10 seeds x 150 simulated days
python scripts/train_dqn.py --steps 18000 --out-dir results_phase2/phase1_reference   # Phase 1 DQN for the transfer baseline
python scripts/phase2_train.py --algo dqn
python scripts/phase2_train.py --algo ppo
python scripts/phase2_train.py --algo dqn --gamma 0.95 --tag g095 --seeds 0 1 2 3
python scripts/phase2_train.py --algo dqn --gamma 0.97 --tag g097 --seeds 0 1 2 3
# 5. Main evaluation: 9 methods x 4 load stages x 2 compliance levels (paired Wilcoxon, Holm-corrected)
python scripts/phase2_eval.py
# 6. Sweeps: E5b adoption x compliance, E8 seasons, E9 gamma, E10 hall capacity
python scripts/phase2_sweeps.py
# 7. Phase 1 setting again, with the forecast baseline and paired tests
python scripts/phase1_recheck.py
# 8. Return by visit length, and how often visitors run into tour groups
python scripts/budget_and_surge_analysis.py
```

---

## Repository Structure

* `configs/`
  * `graph.yml` — 10-node GEM topological graph (`grand_hall`, `grand_staircase` mandatory chokepoint, chronological gallery groups `1-3`, `4-6`, `7-9` without Tutankhamun, `10-12`, `tutankhamun_a`, `tutankhamun_b`, `khufu_ships` dedicated outdoor trip, optional `childrens_museum`), symmetric walking times, per-node dwell distributions, and elevator transit for limited mobility.
  * `visitors.yml` — Visit budget (`60–180` min), compliance rate, visitor types (`solo`, `couple`, `family`, `elderly`), limited-mobility prevalence/speed, and fatigue/rest settings.
  * `crowd.yml` — Scenarios (`peak_season`, `low_season`, `ramadan`, `extended_hours`), ~5,000/day Phase 1 baseline, timed-entry slots, and organized tour-group waves (`15–40` people on fixed routes during `9:30–11:00` and `13:00–14:30`).
  * `reward.yml` — Normalized enjoyment, `tanh` wait penalty (`tau = 30` min), walking cost, revisit factor (`0.3`), and exit-timing / stranded penalties.
  * `phase2.yml` — **Phase 2:** load stages `5,000 → 9,500 → 14,000 → 19,000`, app adoption (30 %), compliance (30 %, trained on 20–100 %), agent scale (1 simulated agent = 10 users), 15-min half-life of the routed-count signal, hall-capacity multiplier.
* `src/gemrl/`
  * `graph.py` — Graph loader, Floyd-Warshall shortest paths, reachability checks, and dwell samplers.
  * `config.py` — YAML configuration loader and dataclasses.
  * `generators/visitors.py` & `generators/crowd.py` — Visitor profile and tour-group/timed-entry crowd wave generators.
  * `envs/museum_env.py` — Gymnasium environment (`MuseumEnv`, `4n + 8` observation space, `n + 2` masked discrete actions including `rest` and `exit`).
  * `baselines/policies.py` — Five baselines: `RandomPolicy`, `MostPopularPolicy`, `ShortestWaitPolicy`, `ShortestPathPolicy`, and `OrienteeringPolicy` (exact static branch-and-bound tour solver).
  * `agents/dqn.py` — Action-masked Double-DQN (`gamma = 0.96`).
  * `evaluation/metrics.py` — Multi-seed evaluation, inference latency tracking, and statistical comparisons.
  * `phase2/` — **Phase 2:**
    * `multi_env.py` — Event-driven multi-visitor day simulator (`MultiVisitorMuseumEnv`): app users add to the crowd, `5n + 11` mean-field observation, Phase 1-compatible visitor view so all baselines run unchanged.
    * `agents.py` — Load curriculum, shared Double-DQN (Phase 1 class reused unchanged), shared masked PPO, Phase 1 DQN transfer wrapper.
    * `forecast_baseline.py` — Baseline 6: orienteering with an oracle crowd forecast at each expected arrival time.
    * `evaluation.py` — Day-level metrics, 3-way exit split, paired t / Wilcoxon tests with Holm correction.
    * `config.py` — `phase2.yml` loader.
* `scripts/` — Phase 1: `train_dqn.py`, `eval_baselines.py`, `sweep_compliance.py`. Phase 2: `phase2_train.py`, `phase2_eval.py`, `phase2_sweeps.py`, `phase1_recheck.py`, `budget_and_surge_analysis.py`.
* `tests/` — `test_graph.py`, `test_env.py`, `test_generators.py`, `test_baselines_and_agent.py`, `test_phase2.py`, `test_analyses.py`.
* `docs/`
  * `00_phase1_readme.md` — The original Phase 1 README.
  * `01_mdp_spec.md` — Phase 1 MDP specification.
  * `02_assumptions.md` — Traceable registry of public GEM figures vs. synthetic assumptions (A1–A20).
  * `03_checkpoint2_report.md` — Phase 1 report (Checkpoint 2).
  * `04_phase2_mdp_spec.md` — Phase 2 MDP specification (multi-visitor, mean-field state).
  * `05_phase2_assumptions.md` — Phase 2 assumptions (B1–B18).
  * `06_phase2_report.md` — Phase 2 report.
  * `07_robustness_analyses.md` — Extra baselines, robustness checks and analyses.
  * `mentor_feedback/` — Mentor feedback on the proposal.
* `results/` — Phase 1 tables and figures. `results_phase2/` — Phase 2 tables, figures, training histories and trained checkpoints.

---

## Phase 1 Results (Checkpoint 2)

Evaluated across **10 seeds × 50 episodes/seed** (`peak_season`, `5,000` background visitors/day, `compliance = 1.0`):

| Method | Return | Top-3 Interest (%) | Halls Seen | Total Wait (min) | Exit Rate (%) | Inference (ms/step) | Welch p vs DQN | Mann-Whitney p |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `dqn` | **1.061 ± 0.045** | 38.5 ± 2.6 | 1.96 ± 0.13 | 5.3 ± 0.5 | 97.4 | 0.149 | — | — |
| `orienteering` | 0.994 ± 0.063 | **44.9 ± 3.5** | 2.10 ± 0.12 | 9.7 ± 0.9 | 96.2 | 0.484 | 1.37e-02 | 1.73e-02 |
| `shortest_path` | 0.842 ± 0.091 | 20.1 ± 2.5 | 2.26 ± 0.09 | 6.3 ± 0.8 | 98.8 | 0.516 | 1.11e-05 | 1.83e-04 |
| `most_popular` | 0.665 ± 0.085 | 36.9 ± 4.1 | 1.89 ± 0.10 | 15.7 ± 1.5 | 97.6 | 0.530 | 3.91e-09 | 1.83e-04 |
| `shortest_wait` | 0.466 ± 0.061 | 15.0 ± 1.7 | 1.77 ± 0.10 | **1.9 ± 0.3** | 96.6 | 0.814 | 1.83e-14 | 1.83e-04 |
| `random` | -0.245 ± 0.091 | 11.1 ± 2.3 | 1.05 ± 0.13 | 3.7 ± 1.2 | 64.6 | **0.023** | 3.41e-15 | 1.83e-04 |

### Result figures

The plots below are generated by the Phase 1 training and evaluation scripts and are saved in `results/figures/`.

**DQN learning curve.** Episode return and top-three-interest visits improve over training; the shaded bands show variation across seeds.

![Phase 1 Double-DQN learning curves for return and top-three-interest visits](results/figures/dqn_learning_curve.png)

**Baseline comparison.** Mean return, top-three-interest visits, wait time, and inference time for DQN and the five baselines. Error bars show variation across seeds.

![Phase 1 DQN and baseline comparison across four metrics](results/figures/baseline_comparison.png)

**Compliance sweep (Experiment E5).** Mean episode return as the probability of following recommendations varies from 0.20 to 1.00.

![Experiment E5 performance versus visitor compliance rate](results/figures/compliance_sweep.png)

### A stronger baseline for Phase 1

The orienteering baseline above plans with the crowd as it is at the moment of the decision. Since tour-group times are scheduled in advance, we also tried a sixth baseline that plans with the expected crowd at each arrival time (`forecast_orienteering`). We used paired tests with Holm correction this time (`results_phase2/analysis/phase1_revisited.md`). The DQN here was retrained with the same script and reaches `1.045`.

* `forecast_orienteering` reaches `1.091`, slightly above the DQN (paired t-test p = 0.026, Wilcoxon p = 0.055).
* With paired tests, the gap between the DQN and the original `orienteering` is no longer significant (p = 0.096).

So for one visitor, a good planner with a forecast is enough. The question we take to Phase 2 is what happens when many visitors follow the same advice.

---

## Phase 2 Results: many visitors at once

**10 seeds × 2 simulated days**, `peak_season`, `19,000` visitors/day, 30 % of independent visitors use the app. "On time" = exited with 0–15 min left; "late / out" = exited after the budget or ran out inside. Overcrowded = share of (hall, 5-min) samples at ≥ 90 % occupancy.

**Compliance 1.0** (every app user follows the advice):

| Method | Return | On time (%) | Late / out (%) | Top-3 Interest (%) | Wait (min) | Overcrowded (%) | Inference (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `shared_dqn` | **0.550 ± 0.033** | **55** | 14 | 23.2 | 14.4 | 43.2 | 0.049 |
| `forecast_orienteering` | 0.443 ± 0.023 | 34 | 21 | 30.8 | 18.9 | 43.2 | 1.260 |
| `orienteering` | 0.389 ± 0.029 | 33 | 23 | **31.6** | 21.2 | 43.4 | 0.148 |
| `phase1_dqn` | 0.385 ± 0.055 | 29 | 15 | 24.2 | 18.9 | 43.1 | 0.049 |
| `shared_ppo` | 0.372 ± 0.043 | 27 | **6** | 18.3 | **11.4** | 42.3 | 0.150 |
| `shortest_path` | 0.189 ± 0.017 | 24 | 12 | 13.5 | 27.3 | 44.2 | 0.223 |
| `shortest_wait` | 0.136 ± 0.015 | 34 | 20 | 12.5 | 13.0 | **40.1** | 0.326 |
| `most_popular` | 0.128 ± 0.017 | 40 | 19 | 22.2 | 31.7 | 41.5 | 0.224 |
| `random` | -0.498 ± 0.024 | 6 | 43 | 9.6 | 14.5 | 47.1 | 0.008 |

**Compliance 0.3** (realistic initial deployment):

| Method | Return | On time (%) | Late / out (%) | Top-3 Interest (%) | Wait (min) | Overcrowded (%) |
|---|---:|---:|---:|---:|---:|---:|
| `shared_dqn` | **0.123 ± 0.021** | **32** | **11** | 10.3 | **11.2** | 47.6 |
| `shared_ppo` | 0.063 ± 0.043 | 28 | 14 | 11.1 | 13.5 | **46.5** |
| `phase1_dqn` | -0.226 ± 0.067 | 22 | 40 | 15.4 | 20.1 | 51.3 |
| `orienteering` | -0.300 ± 0.024 | 19 | 43 | 16.6 | 22.5 | 52.8 |
| `forecast_orienteering` | -0.312 ± 0.031 | 18 | 44 | **17.3** | 23.2 | 52.6 |

From 9,500 visitors/day upward, `shared_dqn` is better than every other method on all 10 seeds (paired Wilcoxon, Holm-corrected p = 0.016, which is the smallest value possible with 10 seeds). At 5,000/day the museum is not crowded enough to make a difference, and it ties with the forecast planner and the Phase 1 DQN. Tables for every load are in `results_phase2/phase2_results.md`.

### Phase 2 figures

**Learning curves.** Shared DQN learns at both 5,000 and 19,000 visitors/day (10 seeds, 150 simulated days each).

![Phase 2 shared Double-DQN learning curves](results_phase2/figures/shared_dqn_learning_curve.png)

**Scaling with daily load.** Return, wait, top-3 interest and overcrowding for all 9 methods from 5,000 to 19,000 visitors/day, at compliance 0.3 (top) and 1.0 (bottom).

![Phase 2 metrics versus daily visitors for all methods](results_phase2/figures/phase2_load_scaling.png)

**Adoption × compliance (E5b).** The more visitors use the app, the lower the return per user, because app users start competing for the same quiet halls. Going from 10 % to 70 % adoption, the forecast planner loses 45 % of its return and the shared DQN 39 %.

![Experiment E5b adoption and compliance sweep](results_phase2/figures/phase2_adoption_compliance.png)

**Visit length and tour-group surges.** Return by visit budget (Phase 1 and Phase 2), and the share of hall visits that arrive while a tour group is inside (lower is better).

![Return by visit length and tour-group surge exposure](results_phase2/figures/budget_and_surge.png)

### Robustness checks

| Check | Result | Where |
|---|---|---|
| Seasons (E8), trained on peak season only | Shared DQN best in low season, Ramadan and extended hours | `results_phase2/phase2_sweeps.md` |
| Discount factor (E9): γ 0.95 / 0.96 / 0.97 | No significant difference after Holm correction | `results_phase2/phase2_sweeps.md` |
| Hall capacity ×1 / ×1.5 / ×2 (E10), not retrained | Shared DQN first in every case (largest p = 0.049) | `results_phase2/figures/phase2_capacity_sensitivity.png` |
| PPO settings: 6 configurations, chosen on validation days | The default settings were already the best ones | `results_phase2/ppo_sweep/` |
| Visit length | Works for short, medium and long visits; the gain over planners comes from medium and long visits | `results_phase2/analysis/budget_and_surge.md` |
| Tour groups | Hall visits that arrive while a tour group is inside: 39 % (shared DQN), 44–48 % (planners), 64 % (most popular). Tutankhamun: 32 % vs 55–74 % | `results_phase2/analysis/budget_and_surge.md` |

---

## What the Project Demonstrates

* **The simulator** captures GEM's physical topology, accessibility constraints, non-linear crowding, timed entry, tour-group surges, fatigue/rest dynamics, visitor types and four seasonal schedules.
* **Phase 1:** Masked Double-DQN learns reliably and halves waiting time relative to static orienteering (`5.3` vs `9.7` min) at ~`0.15` ms/recommendation. A planner that uses the crowd forecast does slightly better for a single visitor.
* **Phase 2:** when many visitors are routed at once, the planners send them to the same places. The shared policy does better mainly because more of its visits end well: 55 % finish on time against about 33 % for the planners, and at low compliance far fewer visitors run out of time. It also meets tour groups less often. What it learned is to plan the whole visit so that it fits the time budget, even when the museum is crowded and visitors do not always follow the advice.

## Limitations

* **Synthetic scope:** internal GEM data is unavailable, so corridor walk times, capacities, adoption, visitor-type shares and fatigue/reward weights are synthetic assumptions tracked in `docs/02_assumptions.md` and `docs/05_phase2_assumptions.md`.
* Hall capacities were tuned at 5,000/day. Conclusions hold at ×1.5 and ×2, but absolute numbers depend on them.
* Visitors who do not use the app follow fixed templates and do not react to crowds. One simulated app agent stands for 10 users.
* The forecast baseline uses an oracle forecast of the background crowd, so it is, if anything, optimistic.
* Interests are per hall (halls are already grouped by period), not a separate theme vector. Scenarios change hours, volume, tour share and heat, but not the visitor-type mix.
