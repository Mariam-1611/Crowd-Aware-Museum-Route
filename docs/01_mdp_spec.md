# MDP Specification, Phase 1: Personalized Crowd-Aware Museum Route Planner

**Status:** Phase 1 v1.0 (one independent visitor at a time against background tour groups and timed-entry crowds), updated to match the GEM graph, mentor Section 9 corrections, and `museum_env.py`.
Items marked **[SET]** are documented synthetic assumptions stored in `configs/*.yml` and `docs/02_assumptions.md`.

## 1. Problem in two sentences

A visitor enters the Grand Egyptian Museum and wants a rewarding tour within a limited time budget. The agent recommends the next hall (or a break / exit) so that the visitor sees what they care about while avoiding peak crowd waits and exhaustion, using only cheap aggregate signals and a short entry preference profile (no per-visitor Wi-Fi or Bluetooth tracking).

## 2. Decision point

The agent makes a decision at entry (`Grand Hall`) and each time the visitor finishes a hall or rest break. Step duration varies (`walking_time + wait_time + dwell_time`, or `rest_time`).

## 3. State

The Phase 1 observation vector has shape `(4n + 8,)` in `[0, 1]` (with `n = 10` nodes by default, or `9` if the Children's Museum is disabled):

| Group | Variables | Dimensions |
|---|---|---|
| Position | One-hot encoding of current node on the GEM graph | `n` |
| Progress | Binary visited vector per node (`grand_hall` starts visited) | `n` |
| Visitor preferences | Interest score per node in `[0, 1]` (`0` for non-visitable transit nodes) | `n` |
| Crowd | Current estimated occupancy ratio in `[0, 1]` per node (from tour-group waves + timed-entry background) | `n` |
| Time & state scalars | Remaining budget (`max(budget - t, 0) / 180.0`), normalized time of day (`0.0 = opening`, `1.0 = closing`), `fatigue` in `[0, 1]`, `limited_mobility` flag (`0` or `1`) | `4` |
| Visitor type | One-hot encoding of `visitor_type` (`solo`, `couple`, `family`, `elderly`) | `4` |

**Phase 2 note:** *Decayed routed counts* (half-life ~15 min) are deferred to Phase 2 (multi-visitor routing), because in a single-visitor Phase 1 episode there are no concurrent app-routed visitors.

## 4. Actions

Discrete action space of size `n + 2`:

- `0 .. n - 1`: Walk along a connected corridor to node `j` (the Grand Staircase is a mandatory chokepoint to/from the upper galleries; `grand_hall` and `grand_staircase` can always be re-entered mid-visit to rest or regroup).
- `n` (`rest_action`): Take a 15–20 minute break (up to `max_rests = 2` per visit) to reduce fatigue and optionally wait out a crowd surge.
- `n + 1` (`exit_action`): End the tour and walk back to `grand_hall` along the shortest path (including Grand Staircase transit if on the upper floor).

`info["action_mask"]` masks out disconnected moves, already-visited galleries (except up to 1 revisit across `tutankhamun_a` / `tutankhamun_b`), and `rest_action` once `max_rests` is reached. If an unmasked agent selects an invalid action, `step()` applies `illegal_penalty` and advances time by 1 minute.

## 5. Dynamics

- **Visitor profile:** Sampled at `reset()` from `configs/visitors.yml`: `visitor_type` (`solo` / `couple` / `family` / `elderly`), `budget` in `[60, 180]` min, arrival window, `limited_mobility` flag, walk/fatigue multipliers, and interest vector (85% rate Tutankhamun in `[0.8, 1.0]`) **[SET]**.
- **Compliance:** With probability `c` (`compliance`, default `1.0` for training validation and `0.20–0.30` / swept in Experiment E5), the visitor follows a recommended hall move; otherwise they pick another valid connected hall weighted by interest and popularity **[SET]**.
- **Walking time:** Taken from the graph edge weights (`configs/graph.yml`), scaled by `visitor_type` walk speed and `limited_mobility` multiplier (`1.3x`) **[SET]**.
- **Dwell time:** Sampled per node from `configs/graph.yml` (LogNormal for Tutankhamun, truncated Normal for other nodes; limited-mobility elevator distribution on the Grand Staircase) **[SET]**.
- **Crowd & waits:** Generated per episode in `src/gemrl/generators/crowd.py` from `configs/crowd.yml` scenarios (`peak_season`, `low_season`, `ramadan`, `extended_hours`), combining timed-entry pulses and organized tour groups (`15–40` people on fixed routes during `9:30–11:00` and `13:00–14:30`). Wait time grows exponentially with occupancy up to per-node `max_wait` **[SET]**.
- **Fatigue:** Increases non-linearly during walking (`fatigue_per_walk_min * walk * (1 + 2 * fatigue) * outdoor_factor`), increases linearly with dwell, and decreases by `rest_fatigue_drop` on rest **[SET]**.

## 6. Reward

All reward terms are configured in `configs/reward.yml` and scaled roughly to `[-1, 1]`:

- **On a visitable hall (`gallery`, `special`, `optional`):**
  ```
  enjoyment = interest[j] * novelty * (1 - 0.5 * fatigue_arrival) * time_factor
  time_factor = 0.5 + 0.5 * max(budget - (t + walk + wait), 0) / budget
  r = w_enjoyment * enjoyment - w_wait * tanh(wait / wait_tau) - move_cost_per_min * walk * (0.5 + fatigue_arrival)
  ```
  where `novelty = 1.0` on first visit and `revisit_factor = 0.3` on a Tutankhamun revisit.
- **Return-margin check:** After moving to `j`, if `budget - t < exit_minutes_estimate(j)`, subtract `cannot_return_penalty`.
- **On `exit_action` (`left = budget - t_after_exit`):**
  - `left < 0`: `-0.5 * stranded_penalty` (returned late)
  - `0 <= left < min_viable_visit`: `+exit_bonus` (graceful exit)
  - `left >= min_viable_visit`: `-early_exit_penalty * (left / budget)` (left early with unused time)
- **On truncation away from `grand_hall`:** `-stranded_penalty`.

## 7. Discount and episode end

- **Discount:** `gamma = 0.96` (range `0.95` to `0.97`).
- **Episode ends** when `exit_action` is taken (`terminated = True`) or `t >= budget` (`truncated = True`). Every episode is finite.

## 8. Where each part lives in the code

| MDP part | File |
|---|---|
| Graph (halls, edges, dwell distributions) | `configs/graph.yml`, `src/gemrl/graph.py` |
| Visitor profiles, compliance, fatigue config | `configs/visitors.yml`, `src/gemrl/generators/visitors.py` |
| Crowd curves, tour groups, scenarios | `configs/crowd.yml`, `src/gemrl/generators/crowd.py` |
| Reward weights | `configs/reward.yml` |
| Config loader & dataclasses | `src/gemrl/config.py` |
| State, actions, dynamics, reward | `src/gemrl/envs/museum_env.py` |
