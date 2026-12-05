"""Gymnasium environment: one independent visitor in the GEM museum (Phase 1).

Every number in EnvConfig is an assumption (see docs/02_assumptions.md).
Actions: 0..n-1 go to a hall, n = rest, n+1 = exit through the Grand Hall.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from gemrl.graph import MuseumGraph, load_graph

VISITABLE_KINDS = ("gallery", "special", "optional")   # halls that give enjoyment


@dataclass
class EnvConfig:
    # visit
    budget_range: tuple = (60.0, 180.0)        # total visit time in minutes (mentor)
    opening_window: float = 540.0              # 9 AM to 6 PM
    p_limited_mobility: float = 0.10
    limited_mobility_walk_multiplier: float = 1.3
    # crowd: tour-group surges around 10:15 and 13:45 (mentor: 9:30-11:00 and 13:00-14:30)
    surge_centers: tuple = (75.0, 285.0)
    surge_width: float = 30.0
    crowd_sharpness: float = 3.0               # non-linear crowding (mentor: exponential)
    base_popularity: dict = field(default_factory=lambda: {
        "grand_hall": 0.6, "grand_staircase": 0.5, "galleries_1_3": 0.35, "galleries_4_6": 0.35,
        "galleries_7_9": 0.6, "galleries_10_12": 0.3, "tutankhamun_a": 0.9, "tutankhamun_b": 0.9,
        "khufu_ships": 0.25, "childrens_museum": 0.3})
    max_wait: dict = field(default_factory=lambda: {
        "grand_hall": 0.0, "grand_staircase": 8.0, "tutankhamun_a": 45.0, "tutankhamun_b": 45.0})
    default_max_wait: float = 15.0
    # fatigue
    fatigue_per_walk_min: float = 0.004
    fatigue_per_dwell_min: float = 0.001
    outdoor_fatigue_factor: float = 1.5
    rest_minutes: tuple = (15.0, 20.0)
    rest_fatigue_drop: float = 0.35
    max_rests: int = 2
    # reward (all terms roughly in [-1, 1], mentor section 9)
    w_enjoyment: float = 1.0
    w_wait: float = 0.5
    wait_tau: float = 30.0                     # tanh(wait / tau)
    move_cost_per_min: float = 0.01
    revisit_factor: float = 0.3                # second visit to Tutankhamun
    illegal_penalty: float = -0.1
    min_viable_visit: float = 15.0
    exit_bonus: float = 0.3
    early_exit_penalty: float = 0.2
    cannot_return_penalty: float = 0.3
    stranded_penalty: float = 1.0


class MuseumEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, graph: MuseumGraph | None = None, config: EnvConfig | None = None):
        super().__init__()
        self.g = graph if graph is not None else load_graph()
        self.cfg = config if config is not None else EnvConfig()
        self.n = self.g.n_nodes
        self.rest_action, self.exit_action = self.n, self.n + 1
        self.action_space = spaces.Discrete(self.n + 2)
        self.observation_space = spaces.Box(0.0, 1.0, shape=(4 * self.n + 4,), dtype=np.float32)
        self.rng = np.random.default_rng()

        self.hall = self.g.index_of(self.g.entry_id)
        self.stairs = self.g.index_of(self.g.mandatory_id)
        self._sp = self.g.shortest_walk_minutes()
        below = self.g.reachable_from(self.g.entry_id, avoid_id=self.g.mandatory_id)
        self._needs_stairs = np.array([(nd.id not in below) and nd.index != self.stairs for nd in self.g.nodes])
        self._visitable = np.array([nd.kind in VISITABLE_KINDS for nd in self.g.nodes])
        self._is_tut = np.array([nd.id.startswith("tutankhamun_") for nd in self.g.nodes])
        self._pop = np.array([self.cfg.base_popularity.get(nd.id, 0.4) for nd in self.g.nodes])
        self._maxwait = np.array([self.cfg.max_wait.get(nd.id, self.cfg.default_max_wait) for nd in self.g.nodes])
        self._adj = self.g.adjacency()
        self._stairs_mean = float(self.g.nodes[self.stairs].dwell["mean"])

    # ------------------------------------------------------------ helpers
    def _surge(self, minutes_since_opening: float) -> float:
        c = self.cfg
        return max(math.exp(-0.5 * ((minutes_since_opening - m) / c.surge_width) ** 2) for m in c.surge_centers)

    def _occupancy(self, t_abs: float) -> np.ndarray:
        occ = self._pop * (0.5 + 0.9 * self._surge(self.arrival + t_abs)) + self._node_noise
        return np.clip(occ, 0.0, 1.0)

    def _wait_minutes(self, j: int, occupancy_j: float) -> float:
        k = self.cfg.crowd_sharpness
        return float(self._maxwait[j] * (math.exp(k * occupancy_j) - 1.0) / (math.exp(k) - 1.0))

    def _mult(self) -> float:
        return self.cfg.limited_mobility_walk_multiplier if self.limited else 1.0

    def _exit_minutes_estimate(self, pos: int) -> float:
        extra = self._stairs_mean if self._needs_stairs[pos] else 0.0
        return float(self._sp[pos, self.hall]) * self._mult() + extra

    def action_masks(self) -> np.ndarray:
        mask = np.zeros(self.n + 2, dtype=bool)
        for j in range(self.n):
            if not self._adj[self.pos, j]:
                continue
            transit = not self._visitable[j]                 # hall and staircase can always be re-entered
            if transit or not self.visited[j]:
                mask[j] = True
            elif self._is_tut[j] and self.tut_revisits < 1:  # one revisit to Tutankhamun
                mask[j] = True
        mask[self.rest_action] = self.rests < self.cfg.max_rests
        mask[self.exit_action] = True
        return mask

    def _obs(self) -> np.ndarray:
        occ = self._occupancy(self.t)
        tod = min((self.arrival + self.t) / self.cfg.opening_window, 1.0)
        vec = np.concatenate([
            np.eye(self.n)[self.pos],
            self.visited,
            self.interest,
            occ,
            [max(self.budget - self.t, 0.0) / 180.0, tod, self.fatigue, float(self.limited)],
        ])
        return np.clip(vec, 0.0, 1.0).astype(np.float32)

    def _summary(self) -> dict:
        seen = float(np.sum(self.visited * self._visitable))
        order = np.argsort(-(self.interest * self._visitable))[:3]
        top3 = float(np.mean([self.visited[i] for i in order]))
        return {"return": self.ret, "halls_seen": seen, "top3_interest_visited": top3,
                "total_wait": self.total_wait, "visit_minutes": self.t, "budget": self.budget,
                "fatigue": self.fatigue, "exited": self.exited}

    # ------------------------------------------------------------ gym API
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        c = self.cfg
        self.budget = float(self.rng.uniform(*c.budget_range))
        self.arrival = float(self.rng.uniform(0.0, max(c.opening_window - self.budget, 1.0)))
        self.limited = bool(self.rng.random() < c.p_limited_mobility)
        self._node_noise = self.rng.normal(0.0, 0.05, self.n)
        # interest per hall in [0, 1]; most visitors prioritise Tutankhamun (mentor: 80 to 90 %)
        interest = self.rng.uniform(0.1, 1.0, self.n) * self._visitable
        if self.rng.random() < 0.85:
            interest[self._is_tut] = self.rng.uniform(0.8, 1.0, int(self._is_tut.sum()))
        self.interest = interest
        self.t, self.pos, self.fatigue = 0.0, self.hall, 0.0
        self.visited = np.zeros(self.n)
        self.visited[self.hall] = 1.0
        self.rests, self.tut_revisits = 0, 0
        self.ret, self.total_wait, self.exited = 0.0, 0.0, False
        return self._obs(), {"action_mask": self.action_masks()}

    def step(self, action):
        action = int(action)
        c = self.cfg
        reward, terminated = 0.0, False

        if not self.action_masks()[action]:
            self.t += 1.0
            reward = c.illegal_penalty
        elif action == self.rest_action:
            self.t += float(self.rng.uniform(*c.rest_minutes))
            self.fatigue = max(0.0, self.fatigue - c.rest_fatigue_drop)
            self.rests += 1
        elif action == self.exit_action:
            exit_time = float(self._sp[self.pos, self.hall]) * self._mult()
            if self._needs_stairs[self.pos]:
                exit_time += self.g.sample_dwell(self.stairs, self.rng, self.limited)
            self.t += exit_time
            self.pos, terminated, self.exited = self.hall, True, True
            left = self.budget - self.t
            if left < 0:
                reward -= c.stranded_penalty * 0.5                         # came back late
            elif left < c.min_viable_visit:
                reward += c.exit_bonus                                     # graceful ending
            else:
                reward -= c.early_exit_penalty * left / self.budget        # left a lot of time unused
        else:
            j = action
            walk = float(self.g.walk[self.pos, j]) * self._mult()
            outdoor = c.outdoor_fatigue_factor if self.g.nodes[j].outdoor_trip else 1.0
            self.fatigue = min(1.0, self.fatigue + c.fatigue_per_walk_min * walk * (1.0 + 2.0 * self.fatigue) * outdoor)
            fatigue_arrival = self.fatigue
            wait = self._wait_minutes(j, self._occupancy(self.t + walk)[j])
            dwell = self.g.sample_dwell(j, self.rng, self.limited)
            self.total_wait += wait
            if self._visitable[j]:
                novelty = 1.0 if not self.visited[j] else c.revisit_factor
                if self.visited[j]:
                    self.tut_revisits += 1
                time_factor = 0.5 + 0.5 * max(self.budget - (self.t + walk + wait), 0.0) / self.budget
                enjoyment = self.interest[j] * novelty * (1.0 - 0.5 * fatigue_arrival) * time_factor
                reward += c.w_enjoyment * enjoyment
            reward -= c.w_wait * math.tanh(wait / c.wait_tau)
            reward -= c.move_cost_per_min * walk * (0.5 + fatigue_arrival)
            self.t += walk + wait + dwell
            self.fatigue = min(1.0, self.fatigue + c.fatigue_per_dwell_min * dwell)
            self.visited[j] = 1.0
            self.pos = j
            if self.budget - self.t < self._exit_minutes_estimate(j):
                reward -= c.cannot_return_penalty                           # no time left to get back

        truncated = (not terminated) and self.t >= self.budget
        if truncated and self.pos != self.hall:
            reward -= c.stranded_penalty                                     # time ran out far from the exit
        self.ret += reward
        info = {"action_mask": self.action_masks()}
        if terminated or truncated:
            info["episode"] = self._summary()
        return self._obs(), float(reward), terminated, truncated, info
