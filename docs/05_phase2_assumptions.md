# Phase 2 assumptions list

Continues `docs/02_assumptions.md` (A1–A20 are unchanged and still apply). Same rule: no number enters `configs/phase2.yml` or the code without a row here.

**Status:** `confirmed` = mentor or public source, `placeholder` = our value, `ask` = needs the mentor.

| ID | Assumption | Value | Where | Source / reason | Status |
|---|---|---|---|---|---|
| B1 | Load stages | 5,000 → 9,500 → 14,000 → 19,000 visitors/day | `configs/phase2.yml` | mentor section 10 ("start at 5,000 and scale up", ~19,000/day peak) | confirmed (endpoints); intermediate steps ours |
| B2 | Adoption (share of independent visitors using the app) | 30 % default; trained on 10–50 %; swept 10–70 % | `configs/phase2.yml` | no public figure; QR web app, no install | ask |
| B3 | Compliance | 30 % default; trained on 20–100 %; swept 20–100 % | `configs/phase2.yml` | mentor section 12 (initial 20–30 %, maybe 40 %) | confirmed (range) |
| B4 | Tour groups never use the app | 100 % | `multi_env.py` | mentor section 6 (they follow the guide) | confirmed |
| B5 | Agent scale | 1 simulated app agent = 10 real users | `configs/phase2.yml` | compute budget (a day simulates in ~0.1–0.5 s); crowd effect of the 10 users is counted in full | placeholder |
| B6 | Routed-count half-life | 15 min | `configs/phase2.yml` | mentor section 9.5 | confirmed |
| B7 | Routed signal counts recommendations, not observed movements | — | `multi_env.py` | privacy: no per-visitor tracking (mentor section 12) | design decision |
| B8 | App-user arrival | hourly timed-entry slot + uniform 0–15 min | `configs/phase2.yml` | mentor section 5 (timed entry since Dec 2025); jitter ours | placeholder |
| B9 | App users waiting in a queue count toward the hall's occupancy | — | `multi_env.py` | queues form at the hall entrance and add to perceived crowding | placeholder |
| B10 | Hall capacities | Phase 1 values unchanged (`configs/crowd.yml`) | `crowd.yml` | calibrated for 5,000/day; at 19,000/day galleries reach full occupancy for long periods. **Ask the mentor whether the real comfortable capacities are higher.** | ask |
| B11 | Overcrowded threshold for system metric | occupancy ≥ 0.90 | `configs/phase2.yml` | mentor section 5 ("70 % to 90 % feels much worse") | placeholder |
| B12 | Scenario volumes in Phase 2 | scaled from 19,000 in proportion to Phase 1 scenario volumes (low season 13,300, Ramadan 15,200, extended hours 20,900) | `scripts/phase2_sweeps.py` | ratios from `configs/crowd.yml` | placeholder |
| B13 | Training length | 150 simulated days per seed (~90k decisions) | `scripts/phase2_train.py` | learning curves flatten by ~day 125 | design decision |
| B14 | PPO hyper-parameters | lr 1e-3, 8 epochs, minibatch 64, clip 0.2, entropy 0.01, GAE λ 0.95 | `phase2/agents.py` | lr 3e-4 learned slower in a 150-day pilot (0.31 vs 0.43 at 19,000/day) | placeholder |
| B15 | Capacity sensitivity scale | `capacity_scale` 1.0 (default; reset option alias `capacity_multiplier`); tested at 1.5 and 2.0 in E10 | `configs/phase2.yml`, `multi_env.py`, `phase2_sweeps.py` | B10 is uncertain, so we check whether the conclusions still hold with larger halls | design decision |
| B16 | Forecast baseline uses an oracle forecast of the background crowd | exact tour-group + timed-entry schedule, no forecast error | `phase2/forecast_baseline.py` | gives the planner the best information it could have; a real forecast would be less accurate | design decision |
| B17 | PPO hyper-parameters chosen by sweep | lr {5e-4, 1e-3, 2e-3} × entropy {0, 0.01, 0.03} (6 configs), 2 seeds, validation days 900–901 only | `results_phase2/ppo_sweep/` | best setting was lr 1e-3 with entropy 0.01, the same as B14 | confirmed by sweep |
| B18 | Exit categories | *on time*: exited with 0–15 min left (`min_viable_visit`); *early*: exited with ≥ 15 min unused; *late or out*: exited after the budget or ran out inside | `multi_env.py` (`exit_category`) | separates visitors who left early from those who left on time | design decision |

- `B19` | Observation noise & sensor delay options (`E4`) | `obs_noise_sd` / `noise_sd` (`0.0` default; tested `0.0-0.20`), `delay_min` (`0.0` default; tested `0-30` min) | `multi_env.py`, `phase2_proposal_experiments.py` | Proposal H4 / E4 (crowd observations only; physical queue waits reflect true crowd) | design decision |
| `B20` | E3 reward-weight variants | `balanced (1.00, 0.50)`, `interest_heavy (1.50, 0.35)`, `wait_averse (0.80, 0.80)` | `phase2_proposal_experiments.py` | Proposal E3 & section 9 #6 trade-off | design decision |
| `B21` | E6 unseen shift test | `unseen_routes` (shifted windows + Khufu/10-12 routes); `unseen_personas` (`10/15/45/30` % mix) | `phase2_proposal_experiments.py` | Proposal E6 generalization check | design decision |

## Change log

| Date | Change | By |
|---|---|---|
| 2026-12-10 | First Phase 2 version | |
| 2026-12-10 | Added B15–B18 (capacity scaling, forecast baseline, PPO settings, exit categories) | |
| 2026-12-13 | Fixed `_routed_at()` future clock jump and terminal timeout bootstrap; added `InterestsOnlyPolicy` and B19–B21 (`E2`, `E3`, `E4`, `E6`) | |
