# GEM-RL Phase 2: Multi-Visitor Routing

Phase 2 builds on the Phase 1 code (see `README.md`). We did not change any Phase 1 file. Everything for Phase 2 lives in its own files:

```
configs/phase2.yml
src/gemrl/phase2/        config.py · multi_env.py · agents.py · evaluation.py · forecast_baseline.py
scripts/phase2_train.py · phase2_eval.py · phase2_sweeps.py
scripts/phase1_recheck.py · budget_and_surge_analysis.py
tests/test_phase2.py · test_analyses.py
docs/04_phase2_mdp_spec.md · 05_phase2_assumptions.md · 06_phase2_report.md · 07_robustness_analyses.md
results_phase2/          tables, JSON metrics, figures, trained checkpoints
```

## What Phase 2 does

In Phase 1 the crowd did not depend on our recommendations. In practice the app would guide thousands of visitors at once, and if it sends all of them to the same quiet hall, that hall stops being quiet. Phase 2 simulates this.

* One episode is a whole museum day. App users arrive in their timed-entry slots and ask for a recommendation each time they finish a hall or a break. Their own presence is added to the crowd.
* All app users are served by one shared policy. Besides the Phase 1 observation, it sees how many visitors were recently sent to each hall (a count that halves every 15 minutes), plus the day's load, adoption and compliance.
* We train a shared Double-DQN (the Phase 1 class, unchanged) and a shared PPO. Training starts at 5,000 visitors/day and moves up to 19,000. Compliance and adoption are drawn at random each day.
* We compare against the Phase 1 DQN as it is, the five Phase 1 baselines, and a sixth baseline that plans with a forecast of the crowd.

## Main numbers (19,000 visitors/day, 10 seeds)

| | Shared DQN | Forecast orienteering | Phase 1 DQN | Orienteering |
|---|---:|---:|---:|---:|
| Return, compliance 1.0 | **0.550** | 0.443 | 0.385 | 0.389 |
| Wait per app user (min) | **14.4** | 18.9 | 18.9 | 21.2 |
| Return, compliance 0.3 | **0.123** | −0.312 | −0.226 | −0.300 |
| Hall visits while a tour group is inside | **39 %** | 44 % | 43 % | 48 % |

From 9,500 visitors/day upward the shared DQN is better than every other method on all 10 seeds. For a single visitor (the Phase 1 setting), the forecast planner is slightly better than the DQN. The benefit of RL in this project shows up when many visitors are routed at the same time.

The full report is in `docs/06_phase2_report.md`, and the extra checks are in `docs/07_robustness_analyses.md`.

## Run

```powershell
conda activate gem-rl
pip install -e .
pytest -v                                # 53 tests
python scripts/phase2_eval.py            # uses the included checkpoints
python scripts/phase2_sweeps.py
# training from scratch takes about an hour on 2 CPU cores; see docs/06_phase2_report.md
```

## Using the environment

```python
from gemrl.phase2 import MultiVisitorMuseumEnv
env = MultiVisitorMuseumEnv()
aid, obs, info = env.reset(seed=0, options={"daily_visitors": 19000, "adoption": 0.3, "compliance": 0.3})
while True:
    action = my_policy(obs, info["action_mask"])     # decision for visitor `aid`
    out = env.step(action)
    if out["day_done"]:
        print(out["day"]); break
    aid, obs, info = out["next"]
```
