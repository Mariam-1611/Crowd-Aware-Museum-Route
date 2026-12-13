# Crowd-Aware Museum Route Planner (GEM-RL)

Reinforcement Learning simulator and benchmark suite for personalized, crowd-aware route recommendations at the **Grand Egyptian Museum (GEM)**.

The project has two phases. In **Phase 1**, we route one visitor at a time against a background crowd and compare a Masked Double-DQN with baselines (`Random`, `MostPopular`, `InterestsOnly`, `ShortestWait`, `ShortestPath`, `Orienteering`, plus `ForecastOrienteering`). In **Phase 2**, a single shared policy routes all app users of the day simultaneously from `5,000` up to `19,000` visitors/day, so recommendations themselves shape hall congestion.

Designed as a lightweight decision-support add-on (QR-code web app on visitors' own devices over museum Wi-Fi, complementary to existing in-gallery guidance such as Atelier Brückner's Tutankhamun path), using only aggregate crowd signals and a short preference profile with **no per-visitor tracking**.

---

## Quick Start (Docker — Recommended for Grading & Reproducibility)

A CPU-only Docker image with pinned dependencies, saved model weights, code, and deterministic evaluation (`scripts/docker_eval.py`, < 5 minutes on CPU, zero training at runtime) is configured via `Dockerfile` and `requirements-docker.txt`:

```powershell
# Build locally
docker build -t mariam1611/dsai402-2627-crowd-aware-museum-route:final .

# Run default deterministic evaluation (CPU-only, loads saved checkpoints)
docker run --rm mariam1611/dsai402-2627-crowd-aware-museum-route:final

# Push to private Docker Hub repository
docker login
docker push mariam1611/dsai402-2627-crowd-aware-museum-route:final
```

---

## Local Setup (Conda)

```powershell
conda env create -f environment.yml
conda activate gem-rl
pip install -e .
```

*(If running PowerShell outside an activated Conda shell on Windows, call `D:\conda_envs\gem-rl\python.exe` directly.)*

## Running Tests & Experiments

```powershell
# 0. Run all unit & integration tests (56 tests)
pytest -v

# ---------- Phase 1: single visitor ----------
python scripts/train_dqn.py --steps 18000
python scripts/eval_baselines.py
python scripts/sweep_compliance.py

# ---------- Phase 2: many visitors at once ----------
# Trained checkpoints are included in results_phase2/checkpoints/, so evaluation runs without retraining.
python scripts/train_dqn.py --steps 18000 --out-dir results_phase2/phase1_reference
python scripts/phase2_train.py --algo dqn
python scripts/phase2_train.py --algo ppo
python scripts/phase2_train.py --algo dqn --gamma 0.95 --tag g095 --seeds 0 1 2 3
python scripts/phase2_train.py --algo dqn --gamma 0.97 --tag g097 --seeds 0 1 2 3

python scripts/phase2_eval.py --days 3                   # 10 methods x 4 loads x 2 compliance levels
python scripts/phase2_sweeps.py                          # E5b, E8, E9, E10
python scripts/phase2_ablations.py                       # E2 (H3): no_routed, no_crowd, no_personalization
python scripts/phase2_proposal_experiments.py            # E3 reward weights, E4 noise/delay (H4), E6 unseen shifts
python scripts/phase1_recheck.py                         # Phase 1 setting with forecast & interests_only baselines
python scripts/budget_and_surge_analysis.py              # Visit length & tour-group surge encounters
```

---

## Repository Structure

* `Dockerfile`, `requirements-docker.txt`, `.dockerignore` — CPU-only pinned Docker build running `scripts/docker_eval.py`.
* `configs/` — `graph.yml` (10-node GEM layout), `visitors.yml`, `crowd.yml`, `reward.yml`, `phase2.yml`.
* `src/gemrl/`
  * `graph.py`, `config.py`, `generators/{visitors,crowd}.py`, `envs/museum_env.py` — Phase 1 simulator.
  * `baselines/policies.py` — `RandomPolicy`, `MostPopularPolicy`, `InterestsOnlyPolicy`, `ShortestWaitPolicy`, `ShortestPathPolicy`, `OrienteeringPolicy`.
  * `agents/dqn.py`, `evaluation/metrics.py` — Masked Double-DQN & statistical testing.
  * `phase2/` — `multi_env.py` (`MultiVisitorMuseumEnv` with mean-field routed counts and `obs_noise_sd`/`delay_min`), `agents.py` (Shared DQN, Shared PPO, `E2` ablation masks, Phase 1 transfer), `forecast_baseline.py`, `evaluation.py`, `config.py`.
* `docs/` — `01_mdp_spec.md`, `02_assumptions.md`, `03_checkpoint2_report.md`, `04_phase2_mdp_spec.md`, `05_phase2_assumptions.md`, `06_phase2_report.md`, `07_robustness_analyses.md`.
* `tests/` — `test_graph.py`, `test_env.py`, `test_generators.py`, `test_baselines_and_agent.py`, `test_phase2.py`, `test_analyses.py` (**56 tests**).
* `results/` & `results_phase2/` — Tables, figures, training histories, and saved `.pt` checkpoints.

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

![Phase 1 Double-DQN learning curves](results/figures/dqn_learning_curve.png)
![Phase 1 DQN and baseline comparison](results/figures/baseline_comparison.png)
![Experiment E5 compliance sweep](results/figures/compliance_sweep.png)

*(In `results_phase2/analysis/phase1_revisited.md`, paired tests with Holm correction show `forecast_orienteering` at `1.091`, `dqn` at `1.045`, `orienteering` at `0.994`, and `interests_only` at `0.715` with `14.1` min wait.)*

---

## Phase 2 Results: Many Visitors at Once

**10 seeds × 3 simulated days**, `peak_season`, `19,000` visitors/day, 30 % of independent visitors use the app (`agent_scale = 10`).

**Compliance 1.0:**

| Method | Return | On time (%) | Late / out (%) | Top-3 Interest (%) | Wait (min) | Overcrowded (%) | Inference (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `shared_dqn` | **0.598 ± 0.042** | **58.5** | 10.4 | 24.0 | 13.8 | 43.1 | 0.259 |
| `forecast_orienteering` | 0.449 ± 0.015 | 34.2 | 20.5 | 30.8 | 18.8 | 43.3 | 3.414 |
| `orienteering` | 0.389 ± 0.016 | 33.2 | 22.7 | 31.6 | 21.2 | 43.5 | 0.683 |
| `phase1_dqn` | 0.387 ± 0.055 | 29.4 | 15.3 | 24.4 | 18.8 | 43.2 | 0.255 |
| `shared_ppo` | 0.384 ± 0.042 | 29.1 | **6.2** | 17.8 | **10.5** | 43.9 | 0.563 |
| `shortest_path` | 0.190 ± 0.016 | 24.4 | 11.7 | 13.5 | 27.4 | 44.2 | 0.981 |
| `shortest_wait` | 0.144 ± 0.009 | 34.1 | 20.3 | 12.7 | 13.0 | **40.3** | 1.197 |
| `most_popular` | 0.129 ± 0.013 | 40.3 | 19.4 | 22.1 | 31.7 | 41.6 | 0.958 |
| `interests_only` | -0.113 ± 0.033 | 25.9 | 53.2 | **41.6** | 37.3 | 42.4 | 0.071 |
| `random` | -0.493 ± 0.019 | 5.6 | 42.6 | 9.6 | 14.4 | 47.1 | **0.040** |

**Compliance 0.3 (realistic initial deployment):**

| Method | Return | On time (%) | Late / out (%) | Top-3 Interest (%) | Wait (min) | Overcrowded (%) |
|---|---:|---:|---:|---:|---:|---:|
| `shared_dqn` | **0.122 ± 0.021** | **33.4** | **10.5** | 10.5 | **11.4** | 47.8 |
| `shared_ppo` | 0.075 ± 0.050 | 29.7 | 15.4 | 11.2 | 13.3 | **47.2** |
| `phase1_dqn` | -0.215 ± 0.062 | 22.7 | 39.6 | 15.4 | 20.0 | 51.3 |
| `orienteering` | -0.294 ± 0.018 | 18.7 | 42.4 | 16.8 | 22.6 | 52.8 |
| `forecast_orienteering` | -0.303 ± 0.022 | 18.2 | 43.5 | **17.4** | 23.0 | 52.6 |
| `interests_only` | -0.438 ± 0.021 | 18.5 | 51.2 | **17.4** | 24.9 | 53.5 |

`shared_dqn` outperforms every other method at `c = 0.3` across all four load stages (Holm-corrected Wilcoxon $p = 0.018$) and from `9,500` to `19,000/day` at `c = 1.0` ($p = 0.018$).

![Phase 2 shared Double-DQN learning curves](results_phase2/figures/shared_dqn_learning_curve.png)
![Phase 2 metrics versus daily visitors](results_phase2/figures/phase2_load_scaling.png)
![Experiment E5b adoption and compliance sweep](results_phase2/figures/phase2_adoption_compliance.png)

### Additional Robustness & Proposal Experiments (`E2`–`E10`)

| Check | Key Result | Where |
|---|---|---|
| `E2` Ablations (`H3`) | Removing personalization drops return `0.598 → 0.467` (`p=0.0013`); removing crowd drops to `0.567` (`p=0.032`); removing `routed` counts lowers to `0.578` and raises waits (`13.5 → 15.7` min) | `results_phase2/phase2_ablations.md` |
| `E3` Reward weights | `balanced (1.0, 0.5)` gives `0.604`; `interest_heavy (1.5, 0.35)` lifts Top-3 `24.5% → 27.8%` (`18.5` min wait); `wait_averse (0.8, 0.8)` cuts wait to `9.4` min | `results_phase2/phase2_proposal_experiments.md` |
| `E4` Noise & Delay (`H4`) | Graceful degradation: `noise_sd=0.20` → `0.584` (vs `0.598`); `delay=15/30` min → `0.513 / 0.473` (still above static `orienteering` `0.389`) | `results_phase2/figures/phase2_e4_noise_delay.png` |
| `E6` Unseen patterns | `shared_dqn` leads on unseen tour routes (`0.548` @ `c=1.0`, `0.126` @ `c=0.3`) and unseen visitor mix (`0.557` @ `c=1.0`, `0.109` @ `c=0.3`) | `results_phase2/phase2_proposal_experiments.md` |
| `E8` Seasons (peak-only trained) | `shared_dqn` #1 across `peak_season` (`0.595`), `low_season` (`0.682`), `ramadan` (`0.564`), and `extended_hours` (`0.672`) | `results_phase2/phase2_sweeps.md` |
| `E9` Discount factor $\gamma$ | `0.95` (`0.567`), `0.96` (`0.594`), `0.97` (`0.595`) — no significant difference | `results_phase2/phase2_sweeps.md` |
| `E10` Capacities `×1.5 / ×2.0` | `shared_dqn` stays #1 at every scale (worst Holm Wilcoxon $p = 0.020$) | `results_phase2/figures/phase2_capacity_sensitivity.png` |
| Tour-group encounters | Hall visits meeting a tour group cut from `64.1%` (`most_popular`) to `37.6%` (`shared_dqn`); Tutankhamun `73.6% → 35.0%` | `results_phase2/analysis/budget_and_surge.md` |

---

## Limitations & Scope Notes

* **Synthetic scope:** Internal GEM data is unavailable, so capacities, walk times, adoption, visitor-type shares, and fatigue/reward weights are documented synthetic assumptions (`docs/02_assumptions.md`, `docs/05_phase2_assumptions.md`).
* **Agent scale:** One simulated app agent stands for 10 real app users; non-app visitors follow fixed templates.
* **Innovator-track UI deliverables:** This repository covers the **RL simulator, trained policies, evaluation suite, and reproducible Docker container**. The standalone QR Web App UI (Visitor + Operations views), Feasibility Memo, and Pitch Presentation are the separate deployment/presentation artifacts.
