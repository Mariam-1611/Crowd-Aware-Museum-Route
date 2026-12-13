"""Five Phase 1 baseline policies for the GEM museum environment."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from gemrl.envs.museum_env import MuseumEnv


class BasePolicy:
    name: str = "base"

    def select_action(self, obs: np.ndarray, info: dict, env: MuseumEnv, rng: np.random.Generator) -> int:
        raise NotImplementedError


def _expected_dwell(env: MuseumEnv) -> np.ndarray:
    return np.array([
        float(
            env.g._limited[nd.id]["mean"]
            if (env.limited and nd.id in env.g._limited)
            else nd.dwell["mean"]
        )
        for nd in env.g.nodes
    ])


def _feasible_targets(env: MuseumEnv, expected_dwell: np.ndarray) -> list[int]:
    """Unvisited visitable halls that fit within remaining budget with time to exit."""
    remaining = env.budget - env.t
    sp = env._sp * env.walk_mult
    feasible = []
    for j in range(env.n):
        if not env._visitable[j] or env.visited[j]:
            continue
        crosses_stairs = (env._needs_stairs[env.pos] != env._needs_stairs[j]) and (env.pos != env.stairs)
        transit = float(sp[env.pos, j]) + (expected_dwell[env.stairs] if crosses_stairs else 0.0)
        occ = env._occupancy(env.t + transit)[j]
        wait = env._wait_minutes(j, occ)
        exit_cost = float(sp[j, env.hall]) + (expected_dwell[env.stairs] if env._needs_stairs[j] else 0.0)
        if transit + wait + expected_dwell[j] + exit_cost <= remaining:
            feasible.append(j)
    return feasible


def _move_toward(target: int, mask: np.ndarray, env: MuseumEnv) -> int:
    """Take one valid step along the shortest path toward target."""
    if mask[target]:
        return int(target)
    valid_neighbors = [j for j in range(env.n) if mask[j]]
    if not valid_neighbors:
        return env.exit_action
    sp = env._sp
    best_hop = min(valid_neighbors, key=lambda j: float(sp[env.pos, j] + sp[j, target]))
    return int(best_hop)


class RandomPolicy(BasePolicy):
    """Baseline 1: Uniform random choice over valid actions."""

    name = "random"

    def select_action(self, obs: np.ndarray, info: dict, env: MuseumEnv, rng: np.random.Generator) -> int:
        valid = np.flatnonzero(info["action_mask"])
        return int(rng.choice(valid))


class MostPopularPolicy(BasePolicy):
    """Baseline 2: Head toward the most popular feasible unvisited gallery."""

    name = "most_popular"

    def select_action(self, obs: np.ndarray, info: dict, env: MuseumEnv, rng: np.random.Generator) -> int:
        dwell = _expected_dwell(env)
        targets = _feasible_targets(env, dwell)
        if not targets:
            return env.exit_action
        target = max(targets, key=lambda j: float(env._pop[j]) + 1e-6 * float(rng.random()))
        return _move_toward(target, info["action_mask"], env)


class ShortestWaitPolicy(BasePolicy):
    """Baseline 3: Head toward the feasible unvisited gallery with lowest current wait."""

    name = "shortest_wait"

    def select_action(self, obs: np.ndarray, info: dict, env: MuseumEnv, rng: np.random.Generator) -> int:
        dwell = _expected_dwell(env)
        targets = _feasible_targets(env, dwell)
        if not targets:
            return env.exit_action
        sp = env._sp * env.walk_mult

        def _est_wait(j: int) -> float:
            occ = env._occupancy(env.t + float(sp[env.pos, j]))[j]
            return env._wait_minutes(j, occ) + 1e-6 * float(rng.random())

        target = min(targets, key=_est_wait)
        return _move_toward(target, info["action_mask"], env)


class ShortestPathPolicy(BasePolicy):
    """Baseline 4: Head toward the nearest feasible unvisited gallery by walking time."""

    name = "shortest_path"

    def select_action(self, obs: np.ndarray, info: dict, env: MuseumEnv, rng: np.random.Generator) -> int:
        dwell = _expected_dwell(env)
        targets = _feasible_targets(env, dwell)
        if not targets:
            return env.exit_action
        target = min(targets, key=lambda j: float(env._sp[env.pos, j]) + 1e-6 * float(rng.random()))
        return _move_toward(target, info["action_mask"], env)


@dataclass
class OrienteeringPolicy(BasePolicy):
    """Baseline 5: Exact static orienteering-style tour optimizer (branch-and-bound).

    Plans a tour over unvisited visitable halls starting at the current position and
    returning to Grand Hall within the remaining budget, using expected dwell times,
    walking times, and a static snapshot of current waits (no future wave lookahead).
    """

    name: str = "orienteering"
    max_tour_halls: int = 7

    def select_action(self, obs: np.ndarray, info: dict, env: MuseumEnv, rng: np.random.Generator) -> int:
        remaining = env.budget - env.t
        if remaining <= env._exit_minutes_estimate(env.pos) + 1.0:
            return env.exit_action

        occ_now = env._occupancy(env.t)
        expected_dwell = _expected_dwell(env)
        expected_wait = np.array([env._wait_minutes(j, occ_now[j]) for j in range(env.n)])
        sp = env._sp * env.walk_mult

        targets = [
            j for j in range(env.n)
            if env._visitable[j] and (not env.visited[j] or (env._is_tut[j] and env.tut_revisits < 1))
        ]
        node_cost = expected_dwell + expected_wait
        node_value = np.array([
            env.interest[j] * (1.0 if not env.visited[j] else env._ep_cfg.revisit_factor)
            for j in range(env.n)
        ])
        targets.sort(key=lambda j: node_value[j] / max(node_cost[j], 1.0), reverse=True)
        targets = targets[: self.max_tour_halls]

        best_val = 0.0
        best_next_target: int | None = None

        def _dfs(cur: int, time_used: float, val: float, first_target: int | None, used: set[int]) -> None:
            nonlocal best_val, best_next_target
            exit_cost = float(sp[cur, env.hall]) + (expected_dwell[env.stairs] if env._needs_stairs[cur] else 0.0)
            if time_used + exit_cost > remaining:
                return
            if val > best_val + 1e-9:
                best_val = val
                best_next_target = first_target

            rem_bound = sum(node_value[t] for t in targets if t not in used)
            if val + rem_bound <= best_val + 1e-9:
                return

            for nxt in targets:
                if nxt in used:
                    continue
                crosses_stairs = (env._needs_stairs[cur] != env._needs_stairs[nxt]) and (cur != env.stairs)
                transit = float(sp[cur, nxt]) + (expected_dwell[env.stairs] if crosses_stairs else 0.0)
                step_cost = transit + float(node_cost[nxt])
                nxt_exit = float(sp[nxt, env.hall]) + (expected_dwell[env.stairs] if env._needs_stairs[nxt] else 0.0)
                if time_used + step_cost + nxt_exit <= remaining:
                    used.add(nxt)
                    _dfs(
                        nxt,
                        time_used + step_cost,
                        val + float(node_value[nxt]),
                        nxt if first_target is None else first_target,
                        used,
                    )
                    used.remove(nxt)

        _dfs(env.pos, 0.0, 0.0, None, set())

        if best_next_target is None:
            return env.exit_action
        return _move_toward(best_next_target, info["action_mask"], env)


class InterestsOnlyPolicy(BasePolicy):
    """Greedy by visitor interest match, ignoring crowd waits (Proposal baseline / H2)."""

    name = "interests_only"

    def select_action(self, obs: np.ndarray, info: dict, env: MuseumEnv, rng: np.random.Generator) -> int:
        dwell = _expected_dwell(env)
        remaining = env.budget - env.t
        sp = env._sp * env.walk_mult
        targets = []
        for j in range(env.n):
            if not env._visitable[j] or env.visited[j]:
                continue
            crosses = (env._needs_stairs[env.pos] != env._needs_stairs[j]) and (env.pos != env.stairs)
            transit = float(sp[env.pos, j]) + (dwell[env.stairs] if crosses else 0.0)
            exit_cost = float(sp[j, env.hall]) + (dwell[env.stairs] if env._needs_stairs[j] else 0.0)
            if transit + dwell[j] + exit_cost <= remaining:
                targets.append(j)
        if not targets:
            return env.exit_action
        target = max(targets, key=lambda j: float(env.interest[j]) + 1e-6 * float(rng.random()))
        return _move_toward(target, info["action_mask"], env)


ALL_BASELINES: dict[str, BasePolicy] = {
    "random": RandomPolicy(),
    "most_popular": MostPopularPolicy(),
    "interests_only": InterestsOnlyPolicy(),
    "shortest_wait": ShortestWaitPolicy(),
    "shortest_path": ShortestPathPolicy(),
    "orienteering": OrienteeringPolicy(),
}
