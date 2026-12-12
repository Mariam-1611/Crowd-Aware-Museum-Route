"""Baseline 6: forecast-aware orienteering.

Same exact branch-and-bound tour planner as Phase 1 `OrienteeringPolicy`, with one change:
the wait at each hall is estimated from the crowd **forecast at the visitor's expected
arrival time** at that hall, not from a snapshot of the crowd right now.

Why it matters: tour-group waves and timed-entry pulses are scheduled in advance, so a
real deployment could forecast them. This baseline answers the question "does RL add
value beyond simply using the crowd forecast?"

The forecast is an *oracle* for the background crowd (it reads the simulator's
pre-generated tour-group and timed-entry schedule exactly, with no forecast error).
In Phase 2 it also sees app users that earlier recommendations already sent somewhere,
but not the decisions of app users who have not been routed yet. That makes it a strong,
slightly optimistic heuristic.

It works unchanged in the Phase 1 `MuseumEnv` and in the Phase 2 `AppVisitor` view,
because both expose `_occupancy(t_relative)`.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from gemrl.baselines.policies import OrienteeringPolicy, _expected_dwell, _move_toward


@dataclass
class ForecastOrienteeringPolicy(OrienteeringPolicy):
    name: str = "forecast_orienteering"
    max_tour_halls: int = 7
    time_resolution_min: float = 1.0       # forecast cache granularity

    def select_action(self, obs, info, env, rng) -> int:
        remaining = env.budget - env.t
        if remaining <= env._exit_minutes_estimate(env.pos) + 1.0:
            return env.exit_action

        expected_dwell = _expected_dwell(env)
        sp = env._sp * env.walk_mult
        cache: dict[int, np.ndarray] = {}

        def occ_at(dt: float) -> np.ndarray:          # dt = minutes from now
            key = int(round(dt / self.time_resolution_min))
            if key not in cache:
                cache[key] = env._occupancy(env.t + key * self.time_resolution_min)
            return cache[key]

        def wait_at(j: int, dt: float) -> float:
            return env._wait_minutes(j, float(occ_at(dt)[j]))

        targets = [
            j for j in range(env.n)
            if env._visitable[j] and (not env.visited[j] or (env._is_tut[j] and env.tut_revisits < 1))
        ]
        node_value = np.array([
            env.interest[j] * (1.0 if not env.visited[j] else env._ep_cfg.revisit_factor)
            for j in range(env.n)
        ])

        def transit(cur: int, nxt: int) -> float:
            crosses = (env._needs_stairs[cur] != env._needs_stairs[nxt]) and (cur != env.stairs)
            return float(sp[cur, nxt]) + (expected_dwell[env.stairs] if crosses else 0.0)

        def exit_cost(j: int) -> float:
            return float(sp[j, env.hall]) + (expected_dwell[env.stairs] if env._needs_stairs[j] else 0.0)

        # rank candidates by value per minute using the forecast at direct arrival
        direct_cost = {j: expected_dwell[j] + wait_at(j, transit(env.pos, j)) for j in targets}
        targets.sort(key=lambda j: node_value[j] / max(direct_cost[j], 1.0), reverse=True)
        targets = targets[: self.max_tour_halls]

        best_val = 0.0
        best_first: int | None = None

        def dfs(cur: int, used_t: float, val: float, first: int | None, used: set[int]) -> None:
            nonlocal best_val, best_first
            if used_t + exit_cost(cur) > remaining:
                return
            if val > best_val + 1e-9:
                best_val, best_first = val, first
            if val + sum(node_value[t] for t in targets if t not in used) <= best_val + 1e-9:
                return
            for nxt in targets:
                if nxt in used:
                    continue
                arrive = used_t + transit(cur, nxt)
                step_end = arrive + wait_at(nxt, arrive) + expected_dwell[nxt]
                if step_end + exit_cost(nxt) <= remaining:
                    used.add(nxt)
                    dfs(nxt, step_end, val + float(node_value[nxt]), nxt if first is None else first, used)
                    used.remove(nxt)

        dfs(env.pos, 0.0, 0.0, None, set())
        if best_first is None:
            return env.exit_action
        return _move_toward(best_first, info["action_mask"], env)
