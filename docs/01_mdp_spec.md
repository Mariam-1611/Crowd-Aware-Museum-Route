# MDP Specification, Phase 1: Personalized Crowd-Aware Museum Route Planner

**Status:** draft v0.1, Phase 1 (one visitor at a time), built from the mentor's Phase 1 feedback.
Items marked **[SET]** are assumptions that must be fixed and recorded in `02_assumptions.md`.

## 1. Problem in two sentences

A visitor enters the Grand Egyptian Museum and wants a good tour in limited time. The agent recommends the next hall so that the visitor sees what they like while avoiding crowded halls, using only cheap signals (cameras, entry data, a short interest questionnaire) and no per-visitor Wi-Fi or Bluetooth tracking.

## 2. Decision point

The agent decides each time the visitor finishes a hall and needs the next recommendation. The time between decisions varies (walking time plus dwell time).

## 3. State

| Group | Variables |
|---|---|
| Position | current hall (one-hot over the GEM graph) |
| Time | minutes since entry, time of day, minutes left until closing or the visitor's stay budget |
| Progress | halls already visited (binary vector) |
| Visitor | interest vector (8 to 12 values, from the questionnaire), visitor type, mobility flag, fatigue in [0, 1] |
| Crowd | estimated crowd level per hall, and decayed routed counts (visitors recently sent to each hall, half-life about 15 min) |

The state only uses information the museum can measure cheaply.

## 4. Actions

- Go to a hall connected to the current one (the graph only allows legal moves; the Grand Staircase is a mandatory transition).
- Rest.
- Return to the Grand Hall (start of the exit).
- Revisit a Tutankhamun hall.

Illegal moves are masked out rather than punished.

## 5. Dynamics

- **Compliance:** the visitor follows the recommendation with probability c (baseline 20 to 30 %, swept in experiments) **[SET]**; otherwise they choose another connected hall.
- **Walking time:** taken from the graph, not constant (depends on crowd and mobility) **[SET]**.
- **Dwell time:** random, from a per-hall distribution **[SET]**.
- **Crowd:** follows time of day and scenario (peak or low season, Ramadan, extended hours), plus tour-group background crowd and timed-entry batch arrivals **[SET]**.
- **Fatigue:** rises with walking and dwell time, falls with rest **[SET]**.

The transition is stochastic. Real GEM data cannot be shared, so every number above is a documented synthetic assumption that the mentor can sanity-check.

## 6. Reward

```
r = w1 * interest[hall] * (hall is new) - w2 * tanh(wait_time / tau) + w3 * exit_timing_bonus
```

- **Enjoyment:** reward for visiting a new hall, weighted by the visitor's interest, so revisiting gives nothing.
- **Crowd and waiting:** a penalty capped with tanh, so one extreme wait cannot dominate.
- **Exit timing:** a bonus for leaving at a good time, which gives the agent time awareness.
- The weights w1, w2, w3 and tau are parameters (`configs/reward.yml`), and several reward versions are tested **[SET]**.

## 7. Discount and episode end

- **Discount:** gamma = 0.96 (range 0.95 to 0.97).
- **Episode ends** when the visitor exits through the Grand Hall or the time budget runs out. Every episode is finite.

## 8. Checks

1. **Markov:** the next step can be predicted from the state alone, because fatigue, time and routed counts carry the history.
2. **Shortcuts:** resting forever is stopped by the time budget, sending everyone to one hall by the routed-count penalty, and repeating a hall by the "new hall" condition.
3. **Observability:** no variable needs per-visitor tracking.

## 9. Where each part lives in the code

| MDP part | File |
|---|---|
| Graph (halls, walking times) | `configs/graph.yml`, `src/gemrl/graph.py` |
| Visitor profiles, compliance | `configs/visitors.yml` |
| Crowd curves, tour groups, scenarios | `configs/crowd.yml` |
| Reward weights | `configs/reward.yml` |
| State, actions, dynamics, reward | `src/gemrl/envs/museum_env.py` |

## 10. Open questions for the mentor

- Is the visitor's own stay budget realistic, or should every visit have one fixed length?
- Which crowd sources can GEM realistically provide (cameras, entry counts)?
