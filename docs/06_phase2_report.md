# Phase 2 Report: Routing Many Visitors at Once (GEM-RL)

**Date:** December 10, 2026
**Scope:** Phase 2, where all app users of a day are routed at the same time and the daily load grows from 5,000 to 19,000 visitors.

We kept Phase 1 exactly as it was submitted and added Phase 2 in separate files. The 29 Phase 1 tests still pass, and the project now has 53 tests in total.

---

## 1. Summary

In Phase 1 the crowd was fixed: whatever the agent recommended, the other visitors behaved the same way. That is not true for a real app. If it tells a few thousand people that Tutankhamun B is quiet right now, it will not stay quiet for long. Phase 2 is about this feedback loop, which the mentor described as the non-stationarity problem (section 9.7).

What we did:

* We built a simulator of a full museum day. App users arrive in their timed-entry slots and ask for a recommendation every time they finish a hall or a break. Tour groups and visitors who do not use the app come from the Phase 1 crowd generator, and the total number of visitors per day stays the same.
* All app users share one policy. Its input is the Phase 1 observation plus, for each hall, the number of visitors we recently sent there (a count that halves every 15 minutes, as the mentor suggested in 9.5), and the day's load, adoption and compliance. This is our mean-field signal, 61 inputs in total.
* We trained a shared Double-DQN (the same class as in Phase 1) and a shared PPO, 10 seeds each, 150 simulated days per seed. Training started at 5,000 visitors/day and moved up to 19,000. Compliance (20–100 %) and adoption (10–50 %) changed from day to day.
* We compared them with the Phase 1 DQN used as it is, the five Phase 1 baselines, and a sixth baseline: orienteering that plans with the expected crowd at each arrival time instead of the current crowd.

Main results (10 seeds × 2 days, paired t-test and Wilcoxon with Holm correction):

| 19,000 visitors/day | Shared DQN | Forecast orienteering | Phase 1 DQN | Orienteering |
|---|---:|---:|---:|---:|
| Return, compliance 1.0 | **0.550 ± 0.033** | 0.443 ± 0.023 | 0.385 ± 0.055 | 0.389 ± 0.029 |
| Visits ending on time, compliance 1.0 | **55 %** | 34 % | 29 % | 33 % |
| Wait per user, compliance 1.0 (min) | **14.4** | 18.9 | 18.9 | 21.2 |
| Return, compliance 0.3 | **0.123 ± 0.021** | −0.312 | −0.226 ± 0.067 | −0.300 ± 0.024 |
| Late or out of time, compliance 0.3 | **11 %** | 44 % | 40 % | 43 % |

* From 9,500 visitors/day upward the shared DQN is better than every other method on all 10 seeds, including the forecast planner (Wilcoxon p = 0.016 after Holm correction, the smallest value possible with 10 seeds). At 5,000/day the museum is not crowded enough to separate them: with full compliance it ties with the forecast planner and the Phase 1 DQN (p = 1.0), and the difference from plain orienteering is not significant (p = 0.11).
* The gap grows with the crowd. The planners keep sending visitors to the same "best" hall, so the queue there grows because of the plan itself.
* Looking at how visits end explains where the gain comes from. Within each type of ending (on time, early, late or out) the methods score about the same. The shared DQN simply makes more visits end well. In other words, it learned to fit the whole visit into the time budget while the museum is busy and visitors do not always follow the advice. It did not learn to pick better halls one at a time.
* The more visitors use the app, the more they compete with each other. From 10 % to 70 % adoption the forecast planner loses 45 % of its return (0.560 → 0.306) and ends at the level of plain orienteering. The Phase 1 DQN loses 48 % and the shared DQN 39 %. Knowing the background crowd perfectly does not help once many app users get the same plan.
* The policy was trained on peak season only and is still the best method in low season, Ramadan and extended hours.
* γ = 0.95, 0.96 and 0.97 give similar results (no significant difference after Holm correction).
* A recommendation takes about 0.05 ms, faster than the orienteering planners.

---

## 2. Files

| File | Purpose |
|---|---|
| `configs/phase2.yml` | Load stages, adoption, compliance ranges, agent scale, half-life, capacity multiplier |
| `src/gemrl/phase2/multi_env.py` | Day simulator with many app users, crowd bookkeeping, mean-field observation, and a visitor view with the same attribute names as Phase 1 so the Phase 1 baselines run unchanged |
| `src/gemrl/phase2/agents.py` | Load curriculum, shared Double-DQN training, shared PPO, wrapper that runs the Phase 1 DQN inside Phase 2 |
| `src/gemrl/phase2/forecast_baseline.py` | Baseline 6, orienteering with a crowd forecast |
| `src/gemrl/phase2/evaluation.py` | Running whole days, aggregating seeds, visitor- and museum-level metrics, paired tests, tables |
| `scripts/phase2_train.py`, `phase2_eval.py`, `phase2_sweeps.py` | Training, main evaluation, experiments E5b, E8, E9, E10 |
| `scripts/phase1_recheck.py`, `budget_and_surge_analysis.py` | Phase 1 setting with the forecast baseline; results by visit length and tour-group encounters |
| `tests/test_phase2.py`, `tests/test_analyses.py` | 24 tests for Phase 2 |
| `docs/04_phase2_mdp_spec.md`, `docs/05_phase2_assumptions.md` | Phase 2 MDP and assumptions (B1–B18) |
| `docs/07_robustness_analyses.md` | Extra baselines, robustness checks and analyses |

Before trusting the new simulator we checked it against Phase 1. At 5,000 visitors/day, full compliance and almost no app users, the Phase 1 baselines score the same in both simulators (orienteering 0.98 vs 0.99, most popular 0.74 vs 0.67, random −0.20 vs −0.25). The Phase 1 DQN used as a baseline was retrained with the Phase 1 script into `results_phase2/phase1_reference/`.

---

## 3. Learning curves

![Shared DQN](../results_phase2/figures/shared_dqn_learning_curve.png)
![Shared PPO](../results_phase2/figures/shared_ppo_learning_curve.png)

The shared DQN goes from −0.23 to about 0.57 at 19,000 visitors/day and to about 1.0 at 5,000/day over 150 days, with little spread between seeds. PPO also learns but levels off lower (about 0.38 and 0.87). We tried six PPO settings on separate validation days and the default ones were the best, so we keep DQN as the main method, as in Phase 1.

---

## 4. Results across load stages

All tables are in `results_phase2/phase2_results.md`.

![Load scaling](../results_phase2/figures/phase2_load_scaling.png)

* **Return and wait.** The shared DQN is the best method from 9,500 visitors/day upward and ties at 5,000/day with full compliance. The gap gets bigger as the museum fills up.
* **Top-3 interest.** Orienteering gets more visitors into their three favourite halls (31.6 % vs 23.2 % at 19,000/day), but it pays for this with longer waits and more late exits, which lower the return. At compliance 0.3 the shared DQN recommends a break or the exit more often when the visitor is likely to go somewhere else anyway, so its top-3 rate is lower. If seeing specific halls matters more than waiting less, `w_enjoyment` in `reward.yml` should go up. This is something we would like to decide together with the mentor.
* **Museum-wide crowding.** With 30 % adoption, app users are only about 20 % of all visitors, so the share of time halls spend above 90 % occupancy changes little (47.6 % for the shared DQN vs 52.8 % for orienteering at compliance 0.3; about 43 % for all methods at compliance 1.0). The Phase 1 capacities make the galleries close to full at 19,000/day, so this number is near its ceiling anyway (assumption B10).

---

## 5. Experiment E5b: adoption × compliance (19,000/day)

![Adoption × compliance](../results_phase2/figures/phase2_adoption_compliance.png)

Mean app-user return, 5 seeds:

| Adoption | Shared DQN c=0.3 | Shared DQN c=1.0 | Forecast orient. c=1.0 | Phase 1 DQN c=1.0 | Orienteering c=1.0 |
|---:|---:|---:|---:|---:|---:|
| 10 % | 0.206 | 0.617 | 0.560 | 0.448 | 0.465 |
| 30 % | 0.112 | 0.525 | 0.431 | 0.364 | 0.371 |
| 50 % | 0.086 | 0.443 | 0.352 | 0.285 | 0.327 |
| 70 % | 0.067 | 0.375 | 0.306 | 0.233 | 0.307 |

Compliance matters most: going from 0.3 to 1.0 multiplies the benefit by about five, which agrees with the mentor's point that the compliance curve is one of the key results. Higher adoption helps less and less per user, because app users start competing for the same quiet halls.

## 6. Experiment E8: seasons and schedules

The policies were trained on peak season only.

| Scenario | visitors/day | Shared DQN | Shared PPO | Phase 1 DQN | Forecast orient. | Orienteering | Random |
|---|---:|---:|---:|---:|---:|---:|---:|
| Peak season | 19,000 | **0.525** | 0.391 | 0.364 | 0.431 | 0.371 | −0.511 |
| Low season (heat) | 13,300 | **0.634** | 0.480 | 0.516 | 0.555 | 0.448 | −0.450 |
| Ramadan (9–16) | 15,200 | **0.501** | 0.406 | 0.393 | 0.471 | 0.369 | −0.485 |
| Extended hours | 20,900 | **0.612** | 0.422 | 0.468 | 0.531 | 0.435 | −0.482 |

(Compliance 1.0; compliance 0.3 results are in `phase2_sweeps.md`.) The policy also works on the shorter Ramadan day and with the summer heat penalty on the Khufu trip, neither of which it saw during training.

## 7. Experiment E9: discount factor

| γ | Return (c=1.0) | Return (c=0.3) | paired t p vs 0.96 |
|---:|---:|---:|---:|
| 0.95 | 0.553 ± 0.026 | 0.131 ± 0.009 | 0.29 |
| 0.96 | 0.531 ± 0.013 | 0.120 ± 0.036 | — |
| 0.97 | 0.560 ± 0.026 | 0.131 ± 0.017 | 0.041 (0.08 after Holm) |

4 seeds per value, 19,000 visitors/day. None of the differences is significant after correction. γ = 0.97 might be worth another look with 10 seeds.

## 8. Experiment E10 and other checks

Experiment E10 multiplies every hall capacity by 1.5 and 2 without retraining. The shared DQN stays first in every case. We also looked at results by visit length and at how often visitors walk into a hall while a tour group is inside. These are described in `docs/07_robustness_analyses.md`. In short:

* The policy works for short, medium and long visits, and its advantage over the planners comes from the medium and long ones.
* 39 % of the shared DQN's hall visits arrive while a tour group is inside, against 64 % for "most popular" and 44–48 % for the planners. For Tutankhamun it is 32 % against 55–74 %.

---

## 9. Limitations and open questions

1. **Hall capacities at 19,000/day (B10).** The Phase 1 capacities were set for 5,000/day, and at 19,000 the galleries are at or above 90 % occupancy for about 45 % of the day. The conclusions hold with capacities ×1.5 and ×2, but the absolute numbers depend on this. Are the real comfortable capacities higher?
2. **Adoption (B2).** 30 % is our guess for a QR web app. We do not know of a real figure for app or audio-guide use at GEM.
3. **Agent scale (B5).** One simulated agent stands for 10 real users. This keeps a day at 0.1–0.5 s on a laptop, but visitors move in groups of 10.
4. **Visitors without the app do not react to crowds.** They follow fixed routes, as in Phase 1. Making them react would be a natural next step.
5. **The reward is per visitor.** We report museum-wide crowding but do not optimise it. Adding a small congestion term would be easy if the museum cares about the overall picture.
6. **Top-3 vs return.** How much should the reward favour seeing specific halls over waiting less? (Section 4.)
7. **The forecast baseline knows the background crowd exactly.** A real forecast would make mistakes, so this baseline is if anything too strong.
8. **PPO tuning** covered the learning rate and the entropy coefficient only.

---

## 10. Reproducing the results

```powershell
pytest -v                                         # 53 tests
python scripts/train_dqn.py --steps 18000 --out-dir results_phase2/phase1_reference   # Phase 1 DQN used as a baseline
python scripts/phase2_train.py --algo dqn          # 10 seeds x 150 days
python scripts/phase2_train.py --algo ppo
python scripts/phase2_train.py --algo dqn --gamma 0.95 --tag g095 --seeds 0 1 2 3
python scripts/phase2_train.py --algo dqn --gamma 0.97 --tag g097 --seeds 0 1 2 3
python scripts/phase2_eval.py                      # main tables and load-scaling figure
python scripts/phase2_sweeps.py                    # E5b, E8, E9, E10
python scripts/phase1_recheck.py                   # Phase 1 setting with the forecast baseline
python scripts/budget_and_surge_analysis.py        # visit length and tour groups
```

Everything takes about 90 minutes on a 2-core CPU. The trained checkpoints are in `results_phase2/checkpoints/`, so the evaluation scripts can be run without training again.
