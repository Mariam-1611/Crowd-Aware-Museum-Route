"""Gymnasium environment: one independent visitor in the GEM museum (Phase 1).

Configuration is loaded from configs/{graph,visitors,crowd,reward}.yml
(see docs/01_mdp_spec.md and docs/02_assumptions.md).
Actions: 0..n-1 go to a hall, n = rest, n+1 = exit through the Grand Hall.
"""
from __future__ import annotations

import copy
import math

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from gemrl.config import VISITOR_TYPES, EnvConfig, load_env_config
from gemrl.generators.crowd import generate_crowd_timeline
from gemrl.generators.visitors import sample_visitor
from gemrl.graph import MuseumGraph, load_graph

VISITABLE_KINDS = ("gallery", "special", "optional")   # halls that give enjoyment


class MuseumEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, graph: MuseumGraph | None = None, config: EnvConfig | None = None):
        super().__init__()
        self.g = graph if graph is not None else load_graph()
        self.cfg = config if config is not None else load_env_config()
        self.n = self.g.n_nodes
        self.rest_action, self.exit_action = self.n, self.n + 1
        self.action_space = spaces.Discrete(self.n + 2)
        self.observation_space = spaces.Box(0.0, 1.0, shape=(4 * self.n + 8,), dtype=np.float32)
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
    def _occupancy(self, t_abs: float) -> np.ndarray:
        return self.crowd.occupancy(self.arrival + t_abs)

    def _wait_minutes(self, j: int, occupancy_j: float) -> float:
        k = self._ep_cfg.crowd_sharpness
        return float(self._maxwait[j] * (math.exp(k * occupancy_j) - 1.0) / (math.exp(k) - 1.0))

    def _exit_minutes_estimate(self, pos: int) -> float:
        extra = self._stairs_mean if self._needs_stairs[pos] else 0.0
        return float(self._sp[pos, self.hall]) * self.walk_mult + extra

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
        mask[self.rest_action] = self.rests < self._ep_cfg.max_rests
        mask[self.exit_action] = True
        return mask

    def _obs(self) -> np.ndarray:
        occ = self._occupancy(self.t)
        tod = min((self.arrival + self.t) / self._ep_cfg.opening_window, 1.0)
        vtype_oh = np.eye(len(VISITOR_TYPES), dtype=np.float32)[self.visitor_type_idx]
        vec = np.concatenate([
            np.eye(self.n)[self.pos],
            self.visited,
            self.interest,
            occ,
            [max(self.budget - self.t, 0.0) / 180.0, tod, self.fatigue, float(self.limited)],
            vtype_oh,
        ])
        return np.clip(vec, 0.0, 1.0).astype(np.float32)

    def _summary(self) -> dict:
        seen = float(np.sum(self.visited * self._visitable))
        order = np.argsort(-(self.interest * self._visitable))[:3]
        top3 = float(np.mean([self.visited[i] for i in order]))
        return {
            "return": self.ret,
            "halls_seen": seen,
            "top3_interest_visited": top3,
            "total_wait": self.total_wait,
            "visit_minutes": self.t,
            "budget": self.budget,
            "fatigue": self.fatigue,
            "exited": self.exited,
            "visitor_type": self.visitor_type,
            "scenario": self._ep_cfg.scenario,
            "compliance_rate": self._ep_compliance,
        }

    def _maybe_deviate(self, action: int, mask: np.ndarray) -> tuple[int, bool]:
        """Apply visitor compliance to hall moves (0..n-1)."""
        if action >= self.n or self._ep_compliance >= 1.0:
            return action, True
        if self.rng.random() <= self._ep_compliance:
            return action, True
        alternatives = [j for j in range(self.n) if mask[j] and j != action]
        if not alternatives:
            return action, True
        weights = np.array([max(self.interest[j], 0.05) * max(self._pop[j], 0.1) for j in alternatives])
        weights /= weights.sum()
        chosen = int(self.rng.choice(alternatives, p=weights))
        return chosen, False

    # ------------------------------------------------------------ gym API
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        ep_cfg = copy.copy(self.cfg)
        if options:
            if "scenario" in options and options["scenario"] is not None:
                ep_cfg.apply_scenario(options["scenario"])
        self._ep_cfg = ep_cfg
        self._ep_compliance = float(options["compliance"]) if (options and "compliance" in options) else ep_cfg.compliance

        profile = sample_visitor(self.g, ep_cfg, self.rng, self._visitable, self._is_tut)
        self.visitor = profile
        self.visitor_type = profile.visitor_type
        self.visitor_type_idx = profile.type_index
        self.budget = profile.budget
        self.arrival = profile.arrival
        self.limited = profile.limited_mobility
        self.walk_mult = profile.walk_multiplier
        self.fatigue_mult = profile.fatigue_multiplier
        self.interest = profile.interest

        self.crowd = generate_crowd_timeline(self.g, ep_cfg, self.rng, shortest_walk=self._sp)
        self._node_noise = self.crowd.node_noise

        self.t, self.pos, self.fatigue = 0.0, self.hall, 0.0
        self.visited = np.zeros(self.n)
        self.visited[self.hall] = 1.0
        self.rests, self.tut_revisits = 0, 0
        self.ret, self.total_wait, self.exited = 0.0, 0.0, False
        return self._obs(), {
            "action_mask": self.action_masks(),
            "visitor_type": self.visitor_type,
            "scenario": ep_cfg.scenario,
        }

    def step(self, action):
        action = int(action)
        c = self._ep_cfg
        mask = self.action_masks()
        reward, terminated = 0.0, False
        complied = True
        executed_action = action

        if not mask[action]:
            self.t += 1.0
            reward = c.illegal_penalty
        elif action == self.rest_action:
            self.t += float(self.rng.uniform(*c.rest_minutes))
            self.fatigue = max(0.0, self.fatigue - c.rest_fatigue_drop)
            self.rests += 1
        elif action == self.exit_action:
            exit_time = float(self._sp[self.pos, self.hall]) * self.walk_mult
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
            j, complied = self._maybe_deviate(action, mask)
            executed_action = j
            walk = float(self.g.walk[self.pos, j]) * self.walk_mult
            outdoor = c.outdoor_fatigue_factor if self.g.nodes[j].outdoor_trip else 1.0
            walk_fatigue = c.fatigue_per_walk_min * walk * (1.0 + 2.0 * self.fatigue) * outdoor * self.fatigue_mult
            self.fatigue = min(1.0, self.fatigue + walk_fatigue)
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
            self.fatigue = min(1.0, self.fatigue + c.fatigue_per_dwell_min * dwell * self.fatigue_mult)
            self.visited[j] = 1.0
            self.pos = j
            if self.budget - self.t < self._exit_minutes_estimate(j):
                reward -= c.cannot_return_penalty                           # no time left to get back

        truncated = (not terminated) and self.t >= self.budget
        if truncated and self.pos != self.hall:
            reward -= c.stranded_penalty                                     # time ran out far from the exit
        self.ret += reward
        info = {
            "action_mask": self.action_masks(),
            "complied": complied,
            "executed_action": executed_action,
            "visitor_type": self.visitor_type,
        }
        if terminated or truncated:
            info["episode"] = self._summary()
        return self._obs(), float(reward), terminated, truncated, info
