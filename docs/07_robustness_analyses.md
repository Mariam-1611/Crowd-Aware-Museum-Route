# Robustness Checks and Additional Analyses

After the main evaluation we wanted to know how far the results can be trusted. Is RL winning because it learned something, or only because the baselines are weak? Does the result depend on numbers we had to guess? This document collects those checks. All of them use the same trained policies as the main results. Each method runs on exactly the same simulated days, so we use paired tests (paired t-test and Wilcoxon signed-rank) with Holm correction within each table.

| Check | Script | Output |
|---|---|---|
| Forecast-aware orienteering baseline | `src/gemrl/phase2/forecast_baseline.py` | in all Phase 2 tables |
| Phase 1 setting with the new baseline | `scripts/phase1_recheck.py` | `results_phase2/analysis/phase1_revisited.md` |
| How visits end (on time / early / late or out) | `src/gemrl/phase2/multi_env.py` | in all Phase 2 tables |
| Hall capacity ×1, ×1.5, ×2 (E10) | `scripts/phase2_sweeps.py` | `results_phase2/phase2_sweeps.md` |
| PPO settings | `scripts/phase2_train.py --lr --ent` | `results_phase2/ppo_sweep/` |
| Results by visit length, tour-group encounters | `scripts/budget_and_surge_analysis.py` | `results_phase2/analysis/budget_and_surge.md` |

---

## 1. A planner that knows the crowd forecast

Our strongest baseline, orienteering, plans the best tour from the crowd as it is at the moment of the decision. But tour-group arrivals and timed-entry slots are known in advance, so a real system could forecast them. If RL only wins because it sees the future, a planner with a forecast should be just as good.

`forecast_orienteering` is the same branch-and-bound planner, but it estimates the wait at every hall from the expected crowd at the time the visitor would get there. The forecast is exact for the background crowd (tour groups and timed entry), so if anything this baseline is stronger than a real one could be. In Phase 2 it also sees the visitors that earlier recommendations already sent somewhere, but not the ones still waiting for advice.

### 1.1 One visitor (Phase 1 setting)

Unchanged Phase 1 environment, 10 seeds × 50 visits, compliance 1.0. The DQN is the Phase 1 DQN retrained with the Phase 1 script (return 1.045; the original run gave 1.061).

| Method | Return | On time / early / late or out (%) | Top-3 % | Wait (min) | p vs DQN (paired t, Holm) |
|---|---:|---:|---:|---:|---:|
| dqn | 1.045 ± 0.088 | 36 / 55 / 9 | 36.7 | 5.1 | — |
| forecast_orienteering | **1.091 ± 0.077** | 45 / 35 / 20 | **45.6** | 6.5 | 0.026 (Wilcoxon 0.055) |
| orienteering | 0.994 ± 0.063 | 42 / 38 / 19 | 44.9 | 9.7 | 0.096 |

For a single visitor, the forecast planner is slightly better than the DQN, and with paired tests the DQN is not significantly better than plain orienteering. The DQN avoids being late by leaving early more often, and that costs some value. At compliance 0.3 none of the methods differs significantly from the DQN except random.

So for one visitor and a crowd that is known in advance, a good planner with a forecast is enough. This is the reason Phase 2 matters.

### 1.2 Many visitors (Phase 2)

| Compliance 1.0 | 5,000 | 9,500 | 14,000 | 19,000 |
|---|---:|---:|---:|---:|
| shared_dqn | 0.999 | **0.779** | **0.660** | **0.550** |
| forecast_orienteering | **1.000** (tie, p = 1.0) | 0.700 | 0.556 | 0.443 |
| orienteering | 0.940 (p = 0.11) | 0.612 | 0.480 | 0.389 |
| phase1_dqn | 0.995 (tie) | 0.715 | 0.524 | 0.385 |

From 9,500 visitors/day the shared DQN is better on all 10 seeds (Wilcoxon p = 0.016 after Holm, the smallest possible). The forecast covers the background crowd perfectly, but it cannot know where the other app users are about to be sent, so everyone gets the same plan. The adoption sweep shows the effect: from 10 % to 70 % adoption, the forecast planner drops from 0.560 to 0.306 (−45 %) and ends level with plain orienteering (0.307). The shared DQN drops from 0.617 to 0.375 (−39 %).

---

## 2. How visits end

The return mixes two things: how much the visitor enjoyed the halls, and whether the visit ended well. To separate them, we put every visit into one of three groups:

* **on time:** left with 0–15 minutes of the budget unused (the intended ending),
* **early:** left with 15 minutes or more unused,
* **late or out:** left after the budget ran out, or the budget ran out inside the museum.

A first version had only two groups (left in time / timed out). It counted early exits as "in time", which hid the difference: at 19,000 visitors/day and compliance 0.3, more than half of the shared DQN's "in time" visitors had actually left early.

19,000 visitors/day. Each cell is the share of visits / the mean return of those visits:

| | On time | Early | Late or out | Total return |
|---|---:|---:|---:|---:|
| **c=1.0** shared_dqn | **55 %** / 0.817 | 30 % / 0.445 | 14 % / −0.250 | **0.550** |
| c=1.0 forecast_orienteering | 34 % / **0.868** | 45 % / 0.472 | 21 % / −0.310 | 0.443 |
| c=1.0 orienteering | 33 % / 0.818 | 44 % / 0.470 | 23 % / −0.401 | 0.389 |
| **c=0.3** shared_dqn | **32 %** / 0.509 | 57 % / 0.051 | **11 %** / −0.635 | **0.123** |
| c=0.3 forecast_orienteering | 18 % / 0.475 | 38 % / 0.119 | 44 % / −1.006 | −0.312 |
| c=0.3 orienteering | 19 % / 0.467 | 39 % / 0.114 | 43 % / −1.005 | −0.300 |

Inside each group the methods are close, and among on-time visits the forecast planner is even a little better. The shared DQN wins because more of its visits end on time and far fewer end late. At compliance 0.3 it also sends many visitors out early, which is safe but not worth much.

So the skill the shared DQN learned is planning the whole visit so that it ends well inside the time budget, with a crowded museum and visitors who may not follow the advice. This is a sequential, long-horizon problem, which is what RL is designed for and what a planner that decides one tour from a snapshot does not handle. It is not better at choosing individual halls.

---

## 3. Hall capacities (E10)

The Phase 1 capacities were set for 5,000 visitors/day, so at 19,000 the galleries are near full for much of the day. We multiplied every capacity by 1.5 and 2, without retraining, at 19,000 visitors/day (10 seeds):

| Compliance | ×1.0 | ×1.5 | ×2.0 |
|---|---|---|---|
| 1.0, shared_dqn vs next best | 0.560 vs 0.448 (forecast) | 0.677 vs 0.565 (forecast) | 0.774 vs 0.714 (Phase 1 DQN) |
| 0.3, shared_dqn vs next best | 0.116 vs 0.070 (PPO) | 0.202 vs 0.143 (PPO) | 0.259 vs 0.216 (PPO) |

The shared DQN stays first everywhere (largest Holm-corrected Wilcoxon p = 0.049, against PPO at ×1.0 and compliance 0.3; all others ≤ 0.008). The gap shrinks with bigger halls, as expected: less crowding leaves less to gain from routing. The conclusion does not depend on the capacity values.

---

## 4. PPO settings

To make the DQN vs PPO comparison fair, we tried six PPO settings (2 seeds × 150 days each) and picked the best one on validation days that are not used in any test:

| lr | entropy | validation @5,000 | validation @19,000 |
|---:|---:|---:|---:|
| **1e-3** | **0.01** | **0.875** | **0.402** |
| 5e-4 | 0.01 | 0.879 | 0.368 |
| 1e-3 | 0.03 | 0.858 | 0.389 |
| 1e-3 | 0.00 | 0.780 | 0.345 |
| 2e-3 | 0.03 | 0.722 | 0.323 |
| 2e-3 | 0.01 | 0.745 | 0.276 |

The default setting was already the best, so the PPO results did not change. We only varied the learning rate and the entropy coefficient, not the clip range, the number of epochs or the network size.

---

## 5. Visit length

A 60-minute visit has about 4 decisions and a 180-minute visit about 12. The mentor pointed out that this spread can make training unstable (section 9.7). We checked the trained policies by visit length:

| Setting | Method | Short (60–90) | Medium (90–120) | Long (120–180) |
|---|---|---:|---:|---:|
| Phase 1, c=1.0 | dqn | 0.644 | 0.865 | 1.294 |
| | forecast_orienteering | 0.650 (p=1) | 0.885 (p=0.77) | 1.372 (p=0.055) |
| Phase 2 19k, c=1.0 | **shared_dqn** | 0.184 | **0.577** | **0.722** |
| | forecast_orienteering | 0.210 (p=1) | 0.455 (p=0.010) | 0.552 (p=0.010) |
| | orienteering | 0.193 (p=1) | 0.404 (p=0.010) | 0.469 (p=0.010) |
| Phase 2 19k, c=0.3 | **shared_dqn** | **−0.106** | **0.171** | **0.218** |
| | forecast_orienteering | −0.538 (p=0.010) | −0.091 (p=0.010) | −0.332 (p=0.010) |

The policies behave sensibly at every visit length in both phases, and the return grows with the budget as it should. Since we see no sign of instability, we did not normalise rewards by episode length or train separate policies for short and long visits.

In Phase 2 with full compliance, the shared DQN's advantage is in medium and long visits; on short visits it ties with the planners. That fits the picture from section 2: longer visits have more decisions to plan. With compliance 0.3 it is better at every length.

---

## 6. Tour-group encounters

The mentor suggested measuring how well the agent avoids tour-group surges compared with a naive baseline (section 6). For every hall visit we check whether at least one tour group is inside that hall when the visitor arrives.

To know exactly where the tour groups are, the script saves the simulator's random-number state just before the day's crowd is generated and replays the tour-group part of the generator from it. The replay is checked against the number of groups and visitors the simulator recorded, and the script stops if they differ (`test_tour_group_replay_matches_simulator`).

| Setting | Method | Hall visits during a tour group | Tutankhamun visits during a tour group | Wait then (min) |
|---|---|---:|---:|---:|
| Phase 1, c=1.0 | **dqn** | **44 %** | **67 %** | **3.7** |
| | forecast_orienteering | 50 % (p=0.02) | 73 % | 4.0 |
| | orienteering | 49 % (p=0.02) | 74 % | 7.1 |
| | most_popular | 65 % (p=0.008) | 78 % | 10.7 |
| Phase 2 19k, c=1.0 | **shared_dqn** | **39 %** | **32 %** | **12.4** |
| | forecast_orienteering | 44 % (p=0.010) | 57 % | 12.9 |
| | orienteering | 48 % (p=0.010) | 55 % | 15.2 |
| | most_popular | 64 % (p=0.010) | 74 % | 26.2 |
| Phase 2 19k, c=0.3 | **shared_dqn** | **33 %** | 81 % | **20.7** |
| | orienteering | 39 % (p=0.010) | 85 % | 23.5 |

Compared with "most popular", the RL policies cut tour-group encounters from 65 % to 44 % of hall visits in Phase 1 and from 64 % to 39 % in Phase 2. They also do better than both planners. For Tutankhamun in Phase 2 with full compliance, only 32 % of the shared DQN's visits meet a tour group, against 55–57 % for the planners and 74 % for "most popular".

Two things to keep in mind. The shared DQN makes fewer hall visits per visitor (1.34 against about 1.6 for the planners), partly because it ends more visits on time. The encounter rate is a share of the visits that were made, so it is not inflated by this, but the number of halls seen is lower. At compliance 0.3, almost every method meets tour groups at Tutankhamun (80–85 %): when most visitors ignore the advice, there is little room to time the visit.

---

## 7. Notes on Phase 1 files

We left the Phase 1 files as they were submitted. While working on Phase 2 we noticed a few small inconsistencies in them:

| File | Note |
|---|---|
| `scripts/train_dqn.py` | The `--steps` default is 40,000, but the Phase 1 results used 18,000 (the README command passes `--steps 18000`). |
| `docs/02_assumptions.md` (A17) | Lists hall capacities as 180–1200; the largest value in `configs/crowd.yml` is 800. |
| `docs/03_checkpoint2_report.md` | States that the DQN outperforms all five baselines. With paired tests the difference from orienteering is not significant (section 1.1 above). |
