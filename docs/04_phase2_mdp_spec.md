# MDP Specification, Phase 2: Multi-Visitor Crowd-Aware Routing

**Status:** Phase 2. Builds on `docs/01_mdp_spec.md` (Phase 1) without changing any Phase 1 file.
Code: `src/gemrl/phase2/`, config: `configs/phase2.yml`, assumptions: `docs/05_phase2_assumptions.md`.

## 1. What changes from Phase 1

| | Phase 1 | Phase 2 |
|---|---|---|
| Who is routed | one app user per episode | **every app user of the day, simultaneously** |
| Episode | one visit (60–180 min) | **one museum day** (9:00–18:00 in peak season) |
| Crowd | fixed background (tour groups + timed entry) | background **+ the app users themselves**: recommendations change the crowd |
| Daily volume | 5,000 | curriculum **5,000 → 9,500 → 14,000 → 19,000** (mentor section 10) |
| Policy | one DQN | **one shared policy** (parameter sharing) for all app users |
| Crowd signal | occupancy per hall | occupancy **+ mean-field signal**: decayed count of recent recommendations per hall (half-life 15 min, mentor 9.5) |
| Compliance | fixed per run | sampled per training day in `[0.2, 1.0]` and **given to the policy as an input** |
| Adoption | n/a | share of independent visitors using the app, sampled in `[0.1, 0.5]` per training day |

## 2. Population model (one day)

For a day with `D` visitors (`D` from the load stage, scenario `tour_group_share = s`):

* **Tour groups:** `D * s` visitors, generated exactly as in Phase 1 (`generate_crowd_timeline`, groups of 15–40 on fixed routes in 9:30–11:00 and 13:00–14:30). They never use the app (mentor section 6).
* **Independent visitors:** `D * (1 - s)`. A share `adoption` of them use the app; the rest are timed-entry background as in Phase 1.
* **App users** are simulated as `N = round(D (1-s) adoption / k)` agents, each standing for `k = 10` real users (`agent_scale`). Their headcount contribution is `k` per agent.
* The background generator is called with `daily_visitors = D - N k` and a tour share rescaled so that the **absolute** number of tour visitors stays `D * s`. Total volume is therefore preserved.
* Each app user gets a Phase 1 visitor profile (`sample_visitor`: type, budget, mobility, interests). Their arrival is snapped into an hourly timed-entry slot plus 0–15 min jitter (mentor section 5).

## 3. Decision process

The simulation is event-driven. A priority queue holds the next decision time of every app user (arrival, then end of each hall visit or break). The environment always serves the **earliest** pending decision, so the policy sees the crowd as it is at that moment, including the visitors that earlier recommendations already sent somewhere.

When a visitor moves to hall `j`, the interval `[arrive, arrive + wait + dwell]` is added to the app-crowd ledger. Occupancy is then

```
occ_j(t) = clip( (background_j(t) + k * app_present_j(t)) / capacity_j + noise_j , 0, 1 )
```

and waits follow the same exponential curve as Phase 1. This is the source of non-stationarity: if the policy sends everyone to Tutankhamun, Tutankhamun's wait rises for everyone.

## 4. State (`5n + 11 = 61` for `n = 10`)

| Group | Dim | Notes |
|---|---:|---|
| **Phase 1 block** (identical layout and normalisation to `MuseumEnv`) | `4n + 8` | position one-hot, visited, interest, occupancy (**now including app users**), remaining budget, time of day, fatigue, mobility flag, visitor-type one-hot |
| Mean-field routed signal | `n` | `R_j(t) / capacity_j`, where `R_j` = number of real users recommended hall `j`, decayed with `exp(-ln2 * Δt / 15 min)` |
| Day context | 3 | `D / 19,000`, compliance, adoption |

The first `4n + 8` entries are exactly the Phase 1 observation, so the Phase 1 DQN can be run inside Phase 2 by slicing (`phase1_dqn` transfer baseline).

**Why "recommended" and not "actually went":** the system knows its own recommendations but does not track visitors (privacy, mentor section 12). The routed signal therefore uses only information the deployed system would really have.

## 5. Actions

Unchanged from Phase 1: `n + 2` discrete actions (go to hall `0..n-1`, `rest`, `exit`) with the same mask rules (corridors, visited halls, one Tutankhamun revisit, max 2 rests). With probability `1 - compliance` a hall recommendation is ignored and the visitor picks another valid hall weighted by interest × popularity (Phase 1 rule).

## 6. Reward

**Per visitor, identical to Phase 1** (time-aware enjoyment, `tanh(wait / 30)` penalty, walking cost, exit-timing bonus / penalties, stranded penalty). This keeps Phase 1 and Phase 2 returns on the same scale: at 5,000/day and compliance 1.0 the Phase 1 baselines score the same in both simulators (orienteering 0.98 vs 0.99, random −0.20 vs −0.25).

We did not add a separate "spread the crowd" bonus. Crowding already shows up in each visitor's wait penalty, so sending everyone to the same hall hurts the visitors the policy is routing. Museum-wide crowding is reported as a separate metric.

## 7. Learning

* **Shared Double-DQN** (`gemrl.agents.dqn.DoubleDQNAgent`, unchanged Phase 1 class, γ = 0.96, (128, 128) MLP). Transitions are stitched per visitor: the next state of visitor *i* is their own next decision, which can come after many other visitors' decisions (`agent_done` terminates both exits and budget timeouts cleanly without future bootstrapping). ε decays over the first 60 % of days.
* **Shared masked PPO** (comparison / fallback, mentor 9): GAE (λ = 0.95), clip 0.2, lr 1e-3, 8 epochs, minibatch 64, one update per simulated day.
* **Sensor noise & delay support (`E4`):** `MultiVisitorMuseumEnv.reset(..., options={"obs_noise_sd": ..., "delay_min": ...})` perturbs/lags observed occupancy in `_obs()` while physical queue waits in `step()` still reflect the true crowd.
* **Non-stationarity handling** (mentor 9.7): (1) mean-field routed signal in the state, (2) Double-DQN target network, (3) load curriculum from 5,000 to 19,000/day so the simulator is validated at low load first, (4) compliance and adoption randomised so one policy handles realistic deployment uncertainty.
* 150 simulated days per seed (~90k decisions), 10 seeds.

## 8. Metrics

* **Visitor level (app users):** return, top-3 interest halls visited, total wait, exit rate, inference ms per recommendation.
* **System level (all visitors):** overcrowded hall-time = share of (visitable hall, 5-min) samples with occupancy ≥ 0.90; peak and mean Tutankhamun occupancy; spread of load across halls (std of occupancy).

## 9. Where it lives

| Part | File |
|---|---|
| Phase 2 settings | `configs/phase2.yml`, `src/gemrl/phase2/config.py` |
| Multi-visitor environment, mean-field state, Phase 1-compatible visitor view | `src/gemrl/phase2/multi_env.py` |
| Shared DQN, shared PPO, Phase 1 transfer, curriculum | `src/gemrl/phase2/agents.py` |
| Day-level evaluation and tables | `src/gemrl/phase2/evaluation.py` |
| Scripts | `scripts/phase2_train.py`, `scripts/phase2_eval.py`, `scripts/phase2_sweeps.py` |
| Tests | `tests/test_phase2.py` |
