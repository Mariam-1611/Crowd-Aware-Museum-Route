# Personalized Crowd-Aware Museum Route Planning (GEM-RL)

**Group:** g13  
**Repository:** `https://github.com/Mariam-1611/Crowd-Aware-Museum-Route`  

---

## 1. Project Overview

This report covers **GEM-RL**, a personalized crowd-aware reinforcement learning (RL) route planner for the Grand Egyptian Museum (GEM). The system models visitor movement across a 10-node museum graph with realistic corridor walking times, hall capacities, dwell-time distributions, tour-group surges, visitor personas, and partial compliance.

We divided the project into four phases:

| Phase | Work | Status |
|---|---|---|
| 1. Single-Visitor Simulator & Baselines | 10-node GEM graph, Gymnasium MDP, tour-group dynamics, Double DQN vs. 6 baselines | Done |
| 2. Multi-Visitor RL & Robustness | Chronological multi-visitor simulation, `shared_dqn` & `shared_ppo`, E2 ablations, E4 sensor noise/delay | Done |
| 3. Web App | Interactive Streamlit application (`app.py`) on top of pre-trained `shared_dqn` / `shared_ppo` | Implemented and connected to offline CPU inference |
| 4. Docker and Delivery | `linux/amd64` container, `ghcr.io` private registry, verified under grading constraints | Published and verified |

---

## 2. Phase 1: Single-Visitor Simulator & Baselines

- **Museum Graph (`configs/graph.yml`, `src/gemrl/graph.py`):** 10 nodes including `grand_hall` (entry/exit hub), `grand_staircase` (mandatory chokepoint to upper galleries), grouped galleries (`galleries_1_3`, `galleries_4_6`, `galleries_7_9`, `galleries_10_12`), `tutankhamun_a`, `tutankhamun_b`, `khufu_ships` (dedicated outdoor trip), and optional `childrens_museum`.
- **Single-Visitor MDP (`src/gemrl/envs/museum_env.py`):** Tracks remaining time budget, fatigue, rest actions, crowd-dependent wait times, top-3 interest matching, and graceful exit incentives.
- **Phase 1 Evaluation (5,000 visitors/day, compliance = 1.0, 10 seeds × 20 episodes):**

| Method | Return | Top-3 Interest (%) | Total Wait (min) | Exit Rate (%) | Inference (ms/step) |
|---|---:|---:|---:|---:|---:|
| `dqn` | **1.060 ± 0.158** | 36.7 ± 9.8 | 5.0 ± 1.4 | 99.0 | 0.054 |
| `orienteering` | 1.000 ± 0.123 | 44.8 ± 7.3 | 9.9 ± 1.8 | 97.0 | 0.197 |
| `shortest_path` | 0.828 ± 0.133 | 20.2 ± 4.2 | 6.1 ± 1.2 | 99.5 | 0.249 |
| `interests_only` | 0.768 ± 0.099 | 50.3 ± 6.7 | 12.4 ± 3.3 | 93.5 | 0.015 |
| `most_popular` | 0.659 ± 0.171 | 37.5 ± 8.5 | 14.5 ± 2.6 | 97.0 | 0.251 |
| `shortest_wait` | 0.477 ± 0.112 | 16.2 ± 4.4 | 1.8 ± 0.4 | 98.5 | 0.378 |
| `random` | -0.301 ± 0.175 | 10.5 ± 4.6 | 3.9 ± 2.1 | 62.0 | 0.009 |

---

## 3. Phase 2: Multi-Visitor RL, Ablations & Robustness

- **Multi-Visitor Environment (`src/gemrl/phase2/multi_env.py`):** Simulates full museum days (5,000 to 19,000 visitors/day) with 30% app adoption, chronological decision-making, decayed routed counts, and background tour groups.
- **Peak-Capacity Benchmark (19,000 visitors/day, compliance = 1.00, 10 seeds × 1 day):**

| Method | Visitor Return | On-Time Exit (% / return) | Total Wait (min) | Overcrowded Hall-Time (%) | ms/rec |
|---|---:|---:|---:|---:|---:|
| `shared_dqn` | **0.598 ± 0.035** | **58.2 / 0.831** | 13.6 ± 2.4 | 43.1 ± 1.7 | 0.048 |
| `forecast_orienteering` | 0.441 ± 0.037 | 34.4 / 0.873 | 18.9 ± 0.7 | 43.5 ± 1.1 | 1.762 |
| `phase1_dqn` | 0.384 ± 0.060 | 30.6 / 0.729 | 19.0 ± 2.6 | 42.9 ± 1.6 | 0.048 |
| `orienteering` | 0.381 ± 0.037 | 32.6 / 0.819 | 20.8 ± 1.0 | 43.4 ± 1.2 | 0.174 |
| `shared_ppo` | 0.373 ± 0.057 | 29.2 / 0.776 | 10.7 ± 1.8 | 44.1 ± 2.6 | 0.133 |
| `interests_only` | -0.117 ± 0.053 | 26.3 / 0.731 | 37.3 ± 1.5 | 42.7 ± 0.9 | 0.018 |
| `random` | -0.505 ± 0.035 | 5.4 / 0.346 | 14.6 ± 0.4 | 46.9 ± 2.0 | 0.007 |

- **E2 Ablations (19,000/day, compliance = 1.00, 5 seeds):** Removing personalization (`no_personalization`: `0.454 ± 0.053`), crowd awareness (`no_crowd`: `0.561 ± 0.024`), or routed counts (`no_routed`: `0.571 ± 0.061`) all degrade performance relative to full `shared_dqn` (`0.604 ± 0.049`).
- **E4 Sensor Robustness (`noise_sd=0.10`, `delay=15 min` @ 19,000/day, 5 seeds):** `shared_dqn` maintains `0.517 ± 0.047` return with `17.2 min` average wait.
- **Test Suite:** All **56** unit and integration tests pass (`pytest -v`).

---

## 4. Phase 3: Web App

- **Application (`app.py`):** A 4-tab Streamlit dashboard running offline CPU-only inference using saved `shared_dqn` and `shared_ppo` checkpoints:
  1. **Live Simulator:** Configure routing policy, daily visitors (`5,000`–`19,000`), compliance (`0.30`–`1.00`), adoption rate, and seed; view KPIs, exit breakdown, and save JSON summaries to `/out`.
  2. **Benchmark Results & Figures:** View 10-seed load scaling, adoption/compliance sensitivity, and learning curves.
  3. **Ablations & Robustness (E2 / E4):** Inspect ablation tables and sensor noise/delay results.
  4. **Museum Graph & MDP:** Inspect the 10-node GEM graph and corridor walking times.

---

## 5. Phase 4: Docker, Delivery and Submission

- **Container Build (`Dockerfile`):** Targets `linux/amd64` from `python:3.11-slim` with CPU-only PyTorch 2.15.0 and Streamlit (`requirements-docker.txt`).
- **Grading-Constraint Compliance:** Runs as non-root user `runner` (UID 10001), redirects `HOME`, `HF_HOME`, `MPLCONFIGDIR`, `XDG_CACHE_HOME`, `TORCH_HOME`, and `NUMBA_CACHE_DIR` to `/tmp` for `--read-only` rootfs compatibility, writes simulation outputs to `/out`, binds Streamlit to `0.0.0.0:8501` with health path `/`, and starts with no CLI arguments.
- **Registry Submission Details:** Published as `ghcr.io/mariam-1611/proj-g13:submission` (Private) with verified manifest digest:
  `sha256:873080a7672fd5bb91597ee62501f1e048442a18a9ce472a199ac65ffb30cff5`.

---

## 6. How to Run

### Option A: Run the submitted container from GHCR (Recommended)
Because the package is private, each evaluator account must first be granted Read access under **GitHub Packages → `proj-g13` → Package settings → Manage access**.

1. **Authenticate and pull the image.** Log in with a GitHub account that has Read access (using a classic token with `read:packages`), then pull either the `:submission` tag or the verified manifest digest:
```bash
echo <YOUR_GITHUB_PAT> | docker login ghcr.io -u <YOUR_GITHUB_USERNAME> --password-stdin
docker pull ghcr.io/mariam-1611/proj-g13:submission
# Or pull directly by verified digest:
docker pull ghcr.io/mariam-1611/proj-g13@sha256:873080a7672fd5bb91597ee62501f1e048442a18a9ce472a199ac65ffb30cff5
```

2. **Quick local run (browser UI).** Starts Streamlit on port `8501` with no CLI arguments:
```bash
docker run --rm -p 127.0.0.1:8501:8501 ghcr.io/mariam-1611/proj-g13:submission
```

3. **Run under exact grading constraints.** Uses read-only rootfs, non-root user `runner`, 4 CPUs, 8 GB RAM, read-only `/data`, and writable `/out`:
```bash
# Linux / macOS:
mkdir -p sample_data sample_out && chmod 777 sample_out
docker run --rm -p 127.0.0.1:8501:8501 \
  --read-only --tmpfs /tmp:rw,size=2g,exec,mode=1777 \
  --cap-drop ALL --security-opt no-new-privileges --memory 8g --cpus 4 \
  -v "$PWD/sample_data:/data:ro" -v "$PWD/sample_out:/out:rw" \
  ghcr.io/mariam-1611/proj-g13:submission
```
```powershell
# Windows PowerShell:
mkdir sample_data, sample_out -Force
docker run --rm -p 127.0.0.1:8501:8501 `
  --read-only --tmpfs /tmp:rw,size=2g,exec,mode=1777 `
  --cap-drop ALL --security-opt no-new-privileges --memory 8g --cpus 4 `
  -v "${PWD}\sample_data:/data:ro" -v "${PWD}\sample_out:/out:rw" `
  ghcr.io/mariam-1611/proj-g13:submission
```

4. **Open in browser.** Wait ~5 s for startup (health path `/` returns HTTP `200`), then open `http://127.0.0.1:8501`. Simulation summaries are saved to `sample_out/sim_*.json`.

### Option B: Rebuild and run locally from source
```bash
docker build --platform linux/amd64 -t ghcr.io/mariam-1611/proj-g13:submission .
```
Or run directly in Python / Conda:
```bash
pip install -r requirements-docker.txt
pip install --no-deps -e .
pytest -v
streamlit run app.py
```

---

## Submission Metadata Form

| Field | Your answer |
| --- | --- |
| Group number | `g13` |
| Team members (name, ID) | *(Add team member names and IDs)* |
| Project title | Personalized Crowd-Aware Museum Route Planning (GEM-RL) |
| Image owner (GitHub username) | `Mariam-1611` |
| Full image name | `ghcr.io/mariam-1611/proj-g13:submission` |
| Digest | `sha256:873080a7672fd5bb91597ee62501f1e048442a18a9ce472a199ac65ffb30cff5` |
| Project kind | `web` |
| Port | `8501` |
| Health path | `/` |
| Login credentials | `none` |
| GPU needed | `no` |
| Expected runtime | Serving in ~5 s; a full-day 19,000-visitor simulation runs in ~3–5 s on CPU |
| `batch-net` justification | `n/a` |
| Hardware used for training | Local CPU (Windows) |
| What to look at, and what lands in /out | A Streamlit web app for the Grand Egyptian Museum (GEM) multi-visitor crowd-aware RL route planner running offline CPU-only inference with pre-trained `shared_dqn` and `shared_ppo` policies against 8 baselines. Every live simulation writes a JSON summary to `/out/sim_<policy>_<visitors>_c<compliance>_s<seed>.json`. |
| What to try | 1. Select `shared_dqn` in the sidebar, set **Daily Visitors** to `19000` and **Visitor Compliance** to `1.00`, then click **Run Simulation** to view KPIs and `/out` output. 2. Switch **Routing Policy** to `orienteering` or `random` and click **Run Simulation** to compare. 3. Open **Benchmark Results & Figures** to inspect 10-seed load scaling and learning curves. 4. Open **Ablations & Robustness (E2 / E4)** to inspect ablation and sensor-noise results. |
| AI assistance disclosure | AI assistance used for Streamlit UI layout, Dockerfile hardening, and report formatting; environment design, RL training, benchmarks, and verification were executed by the team. |
