# Crowd-Aware Museum Route Planner (GEM-RL)

Phase 1 single-visitor Reinforcement Learning simulator and benchmark suite for personalized, crowd-aware route recommendations at the **Grand Egyptian Museum (GEM)**.

Designed as a lightweight decision-support add-on (QR-code web app on visitors' own devices over museum Wi-Fi, complementary to existing in-gallery guidance such as Atelier Brückner's Tutankhamun path), using only aggregate crowd signals and a short preference profile with **no per-visitor tracking**.

---

## Setup

```powershell
conda env create -f environment.yml
conda activate gem-rl
pip install -e .
```

## Running Tests & Experiments

```powershell
# 1. Run all unit & integration tests
pytest -v

# 2. Train Masked Double-DQN across 10 seeds and plot learning curves
python scripts/train_dqn.py

# 3. Evaluate DQN against all 5 baselines (10 seeds x 50 episodes, Welch's t-test & Mann-Whitney U)
python scripts/eval_baselines.py

# 4. Run Experiment E5: visitor compliance sweep (0.20 -> 1.00)
python scripts/sweep_compliance.py
```

*(If running from PowerShell outside an activated Conda shell on this machine, invoke `D:\conda_envs\gem-rl\python.exe` directly.)*

---

## Repository Structure

* `configs/`
  * `graph.yml` — 10-node GEM topological graph (`grand_hall`, `grand_staircase` mandatory chokepoint, chronological gallery groups `1-3`, `4-6`, `7-9` without Tutankhamun, `10-12`, `tutankhamun_a`, `tutankhamun_b`, `khufu_ships` dedicated outdoor trip, optional `childrens_museum`), symmetric walking times, per-node dwell distributions, and elevator transit for limited mobility.
  * `visitors.yml` — Visit budget (`60–180` min), compliance rate, visitor types (`solo`, `couple`, `family`, `elderly`), limited-mobility prevalence/speed, and fatigue/rest settings.
  * `crowd.yml` — Scenarios (`peak_season`, `low_season`, `ramadan`, `extended_hours`), ~5,000/day Phase 1 baseline, timed-entry slots, and organized tour-group waves (`15–40` people on fixed routes during `9:30–11:00` and `13:00–14:30`).
  * `reward.yml` — Normalized enjoyment, `tanh` wait penalty (`tau = 30` min), walking cost, revisit factor (`0.3`), and exit-timing / stranded penalties.
* `src/gemrl/`
  * `graph.py` — Graph loader, Floyd-Warshall shortest paths, reachability checks, and dwell samplers.
  * `config.py` — YAML configuration loader and dataclasses.
  * `generators/visitors.py` & `generators/crowd.py` — Visitor profile and tour-group/timed-entry crowd wave generators.
  * `envs/museum_env.py` — Gymnasium environment (`MuseumEnv`, `4n + 8` observation space, `n + 2` masked discrete actions including `rest` and `exit`).
  * `baselines/policies.py` — Five baselines: `RandomPolicy`, `MostPopularPolicy`, `ShortestWaitPolicy`, `ShortestPathPolicy`, and `OrienteeringPolicy` (exact static branch-and-bound tour solver).
  * `agents/dqn.py` — Action-masked Double-DQN (`gamma = 0.96`).
  * `evaluation/metrics.py` — Multi-seed evaluation, inference latency tracking, and statistical comparisons.
* `docs/`
  * `01_mdp_spec.md` — Phase 1 MDP specification.
  * `02_assumptions.md` — Traceable registry of public GEM figures vs. synthetic assumptions.
* `scripts/` — `train_dqn.py`, `eval_baselines.py`, `sweep_compliance.py`.
* `tests/` — `test_graph.py`, `test_env.py`, `test_generators.py`, `test_baselines_and_agent.py`.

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

Generated artifacts in `results/`:
* `results/figures/dqn_learning_curve.png` — 10-seed learning curve (return climbs from ~`0.69` at 3k steps to ~`1.03` at 15k–18k steps vs `-0.26` random).
* `results/figures/baseline_comparison.png` — Return, Top-3 interest, wait time, and inference latency comparisons.
* `results/figures/compliance_sweep.png` — Experiment E5 degradation curve as visitor compliance drops from `1.0` to `0.20` (where DQN, orienteering, and most-popular converge near `0.13–0.19` vs `-0.21` to `-0.25` random).

---

## What Phase 1 Demonstrates vs. What Remains for Phase 2

* **Demonstrated in Phase 1:** The single-visitor simulator captures GEM's physical topology, accessibility constraints, non-linear crowding, tour-group surges, fatigue/rest dynamics, and visitor types; Masked Double-DQN learns reliably and outperforms all 5 baselines on episode return ($p < 0.02$) while cutting waiting time nearly in half relative to static orienteering (`5.3` vs `9.7` min) at ~`0.15` ms/recommendation.
* **Synthetic scope:** Because internal GEM data is unavailable, corridor walk times, capacities, visitor-type shares, and fatigue/reward weights are synthetic assumptions tracked in `docs/02_assumptions.md`.
* **Deferred to Phase 2:** Multi-visitor simultaneous routing, exponentially decayed routed counts (15-min half-life) for non-stationarity mitigation / mean-field dynamics, scaling background + app traffic from `5,000` to `19,000` visitors/day, and optional scenario/hyperparameter sweeps (e.g., PPO comparison, `gamma` sensitivity, and seasonal comparisons).
