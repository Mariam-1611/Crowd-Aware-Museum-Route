"""Phase 2: many app users routed at the same time by one shared policy.

One episode = one museum day. The background crowd (tour groups + independent visitors
who do not use the app) comes from the UNCHANGED Phase 1 generator. On top of it, app
users arrive in their timed-entry slots and ask the shared policy for a recommendation
every time they finish a hall or a break. Their own presence is added to the crowd, so
the recommendations change the crowd, which changes the best recommendation
(mentor section 9.7, non-stationarity).

Mean-field state (mentor sections 9.5 and 9.7): instead of tracking other app users
individually, every observation carries the exponentially decayed number of recent
recommendations per hall (half-life 15 min), plus the daily load, adoption and
compliance levels.

Per-visitor dynamics and reward follow Phase 1 `MuseumEnv.step` exactly, so Phase 1
and Phase 2 returns are on the same scale. The Phase 1 file is not modified.

API (decision-event driven, not plain Gymnasium, because many visitors act per day):
    agent_id, obs, info = env.reset(seed=..., options=...)
    while True:
        out = env.step(action)          # action for the visitor `agent_id`
        ...                              # out["reward"], out["agent_done"], ...
        if out["day_done"]: break
        agent_id, obs, info = out["next"]
"""
from __future__ import annotations

import copy
import heapq
import math

import numpy as np

from gemrl.config import VISITOR_TYPES, EnvConfig, load_env_config
from gemrl.envs.museum_env import VISITABLE_KINDS
from gemrl.generators.crowd import CrowdTimeline, generate_crowd_timeline
from gemrl.generators.visitors import VisitorProfile, sample_visitor
from gemrl.graph import MuseumGraph, load_graph
from gemrl.phase2.config import Phase2Config, load_phase2_config


class AppVisitor:
    """State of one app user. Also exposes the same attribute names as Phase 1
    `MuseumEnv`, so the five Phase 1 baseline policies run on it unchanged."""

    def __init__(self, env: "MultiVisitorMuseumEnv", agent_id: int, profile: VisitorProfile):
        self._env = env
        self.agent_id = agent_id
        self.visitor = profile
        self.visitor_type = profile.visitor_type
        self.visitor_type_idx = profile.type_index
        self.budget = profile.budget
        self.arrival = profile.arrival
        self.limited = profile.limited_mobility
        self.walk_mult = profile.walk_multiplier
        self.fatigue_mult = profile.fatigue_multiplier
        self.interest = profile.interest
        self.t = 0.0
        self.pos = env.hall
        self.fatigue = 0.0
        self.visited = np.zeros(env.n)
        self.visited[env.hall] = 1.0
        self.rests = 0
        self.tut_revisits = 0
        self.ret = 0.0
        self.total_wait = 0.0
        self.exited = False
        self.minutes_left_at_end: float | None = None
        self.done = False
        self.n_decisions = 0
        self.n_complied = 0
        self.n_hall_moves = 0

    # ---- Phase 1 compatible view (read by gemrl.baselines.policies) ----
    @property
    def g(self) -> MuseumGraph:
        return self._env.g

    @property
    def n(self) -> int:
        return self._env.n

    @property
    def hall(self) -> int:
        return self._env.hall

    @property
    def stairs(self) -> int:
        return self._env.stairs

    @property
    def rest_action(self) -> int:
        return self._env.n

    @property
    def exit_action(self) -> int:
        return self._env.n + 1

    @property
    def _sp(self) -> np.ndarray:
        return self._env._sp

    @property
    def _needs_stairs(self) -> np.ndarray:
        return self._env._needs_stairs

    @property
    def _visitable(self) -> np.ndarray:
        return self._env._visitable

    @property
    def _is_tut(self) -> np.ndarray:
        return self._env._is_tut

    @property
    def _pop(self) -> np.ndarray:
        return self._env._pop

    @property
    def _ep_cfg(self) -> EnvConfig:
        return self._env._ep_cfg

    def _occupancy(self, t_rel: float) -> np.ndarray:
        return self._env.occupancy_at(self.arrival + t_rel)

    def _wait_minutes(self, j: int, occupancy_j: float) -> float:
        return self._env.wait_minutes(j, occupancy_j)

    def _exit_minutes_estimate(self, pos: int) -> float:
        extra = self._env._stairs_mean if self._env._needs_stairs[pos] else 0.0
        return float(self._env._sp[pos, self._env.hall]) * self.walk_mult + extra

    def action_masks(self) -> np.ndarray:
        e = self._env
        mask = np.zeros(e.n + 2, dtype=bool)
        for j in range(e.n):
            if not e._adj[self.pos, j]:
                continue
            transit = not e._visitable[j]
            if transit or not self.visited[j]:
                mask[j] = True
            elif e._is_tut[j] and self.tut_revisits < 1:
                mask[j] = True
        mask[e.n] = self.rests < e._ep_cfg.max_rests
        mask[e.n + 1] = True
        return mask

    def exit_category(self) -> str:
        """How the visit ended. Three classes, so that leaving early is not counted as leaving on time:
          on_time       exited with 0 <= minutes left < min_viable_visit (the intended ending)
          early         exited with >= min_viable_visit minutes still unused
          late_or_out   exited after the budget, or the budget ran out inside the museum"""
        if not self.exited or self.minutes_left_at_end is None or self.minutes_left_at_end < 0:
            return "late_or_out"
        if self.minutes_left_at_end < self._env._ep_cfg.min_viable_visit:
            return "on_time"
        return "early"

    def summary(self) -> dict:
        e = self._env
        seen = float(np.sum(self.visited * e._visitable))
        order = np.argsort(-(self.interest * e._visitable))[:3]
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
            "exit_category": self.exit_category(),
            "visitor_type": self.visitor_type,
            "compliance_observed": self.n_complied / max(self.n_hall_moves, 1),
        }


class MultiVisitorMuseumEnv:
    """One museum day with many concurrent app users sharing one policy."""

    def __init__(
        self,
        graph: MuseumGraph | None = None,
        config: EnvConfig | None = None,
        p2: Phase2Config | None = None,
    ):
        self.g = graph if graph is not None else load_graph()
        self.cfg = config if config is not None else load_env_config()
        self.p2 = p2 if p2 is not None else load_phase2_config()
        self.n = self.g.n_nodes
        self.n_actions = self.n + 2
        self.phase1_obs_dim = 4 * self.n + 8
        self.obs_dim = 5 * self.n + 11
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
        self._decay_rate = math.log(2.0) / self.p2.routed_half_life_min

    # ------------------------------------------------------------ crowd model
    def _app_headcounts(self, t_abs: float) -> np.ndarray:
        m = self._n_iv
        if m == 0:
            return np.zeros(self.n)
        active = (self._iv_start[:m] <= t_abs) & (t_abs < self._iv_end[:m])
        counts = np.bincount(self._iv_node[:m][active], minlength=self.n).astype(np.float64)
        return counts * self.p2.agent_scale

    def occupancy_at(self, t_abs: float, include_app: bool = True) -> np.ndarray:
        head = self.crowd.headcounts(t_abs)
        if include_app:
            head = head + self._app_headcounts(t_abs)
        return np.clip(head / self.crowd.capacities + self.crowd.node_noise, 0.0, 1.0)

    def wait_minutes(self, j: int, occupancy_j: float) -> float:
        k = self._ep_cfg.crowd_sharpness
        return float(self._maxwait[j] * (math.exp(k * occupancy_j) - 1.0) / (math.exp(k) - 1.0))

    def _add_interval(self, node: int, start: float, end: float) -> None:
        if self._n_iv >= self._iv_node.size:
            grow = self._iv_node.size
            self._iv_node = np.concatenate([self._iv_node, np.zeros(grow, dtype=np.int64)])
            self._iv_start = np.concatenate([self._iv_start, np.zeros(grow)])
            self._iv_end = np.concatenate([self._iv_end, np.zeros(grow)])
        self._iv_node[self._n_iv] = node
        self._iv_start[self._n_iv] = start
        self._iv_end[self._n_iv] = end
        self._n_iv += 1

    def _advance_routed(self, t_abs: float) -> np.ndarray:
        dt = max(t_abs - self._routed_t, 0.0)
        if dt > 0.0:
            self._routed *= math.exp(-self._decay_rate * dt)
            self._routed_t = t_abs
        return self._routed

    def _routed_at(self, t_abs: float) -> np.ndarray:
        """Read-only decayed routed counts at `t_abs` (never mutates `_routed_t`)."""
        dt = max(t_abs - self._routed_t, 0.0)
        return self._routed * math.exp(-self._decay_rate * dt)

    # ------------------------------------------------------------ observation
    def _obs(self, a: AppVisitor) -> np.ndarray:
        t_abs = a.arrival + a.t
        t_obs = max(t_abs - self.delay_min, 0.0) if self.delay_min > 0.0 else t_abs
        occ = self.occupancy_at(t_obs)
        if self.obs_noise_sd > 0.0:
            occ = np.clip(occ + self.rng.normal(0.0, self.obs_noise_sd, self.n), 0.0, 1.0)
        tod = min(t_abs / self._ep_cfg.opening_window, 1.0)
        vtype_oh = np.eye(len(VISITOR_TYPES))[a.visitor_type_idx]
        routed = self._routed_at(t_abs) / self.crowd.capacities
        vec = np.concatenate([
            # ---- identical layout to Phase 1 (4n + 8) ----
            np.eye(self.n)[a.pos],
            a.visited,
            a.interest,
            occ,
            [max(a.budget - a.t, 0.0) / 180.0, tod, a.fatigue, float(a.limited)],
            vtype_oh,
            # ---- Phase 2 mean-field additions (n + 3) ----
            routed,
            [self.daily_visitors / self.p2.reference_daily_visitors, self.compliance, self.adoption],
        ])
        return np.clip(vec, 0.0, 1.0).astype(np.float32)

    def phase1_obs(self, obs: np.ndarray) -> np.ndarray:
        """Slice of the observation with exactly the Phase 1 layout (for Phase 1 policies)."""
        return obs[: self.phase1_obs_dim]

    # ------------------------------------------------------------ episode
    def reset(self, seed: int | None = None, options: dict | None = None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        options = options or {}
        ep_cfg = copy.copy(self.cfg)
        if options.get("scenario"):
            ep_cfg.apply_scenario(options["scenario"])
        self._ep_cfg = ep_cfg

        self.daily_visitors = int(options.get("daily_visitors") or ep_cfg.daily_visitors)
        self.adoption = float(options.get("adoption", self.p2.adoption))
        self.compliance = float(options.get("compliance", self.p2.compliance))
        self.delay_min = float(options.get("delay_min", 0.0))
        self.obs_noise_sd = float(options.get("obs_noise_sd", options.get("noise_sd", 0.0)))
        if self.delay_min < 0.0 or self.obs_noise_sd < 0.0:
            raise ValueError("delay_min and obs_noise_sd must be non-negative")
        k = self.p2.agent_scale

        # Split the day: tour groups / independent non-app (background) / independent app users.
        tour_real = self.daily_visitors * ep_cfg.tour_group_share
        indep_real = self.daily_visitors - tour_real
        n_agents = int(round(indep_real * self.adoption / k))
        app_real = n_agents * k
        bg_total = max(self.daily_visitors - app_real, 1)
        bg_cfg = copy.copy(ep_cfg)
        bg_cfg.daily_visitors = int(round(bg_total))
        bg_cfg.tour_group_share = min(tour_real / bg_total, 1.0)
        self.crowd: CrowdTimeline = generate_crowd_timeline(self.g, bg_cfg, self.rng, shortest_walk=self._sp)
        # Capacity sensitivity: Phase 1 capacities were tuned at 5,000/day, so we can scale them here.
        # Default 1.0 keeps the Phase 1 values. "capacity_multiplier" is accepted as another name for the option.
        self.capacity_scale = float(options.get("capacity_scale", options.get("capacity_multiplier", self.p2.capacity_scale)))
        if self.capacity_scale <= 0.0:
            raise ValueError("capacity_scale / capacity_multiplier must be positive")
        if self.capacity_scale != 1.0:
            self.crowd.capacities = self.crowd.capacities * self.capacity_scale
        self.n_tour_groups = self.crowd.n_tour_groups

        cap = max(n_agents * 16, 64)
        self._iv_node = np.zeros(cap, dtype=np.int64)
        self._iv_start = np.zeros(cap)
        self._iv_end = np.zeros(cap)
        self._n_iv = 0
        self._routed = np.zeros(self.n)
        self._routed_t = 0.0

        # App users: Phase 1 profile sampler, arrival snapped into a timed-entry slot.
        self.agents: list[AppVisitor] = []
        self._heap: list[tuple[float, int, int]] = []
        interval = ep_cfg.timed_entry_interval
        for i in range(n_agents):
            prof = sample_visitor(self.g, ep_cfg, self.rng, self._visitable, self._is_tut)
            latest = max(ep_cfg.opening_window - prof.budget, 0.0)
            slot = math.floor(prof.arrival / interval) * interval
            arrival = min(slot + float(self.rng.uniform(0.0, self.p2.arrival_jitter_min)), latest)
            prof = VisitorProfile(**{**prof.__dict__, "arrival": float(arrival)})
            ag = AppVisitor(self, i, prof)
            self.agents.append(ag)
            heapq.heappush(self._heap, (ag.arrival, i, i))
        self._seq = n_agents
        self._current: AppVisitor | None = None
        if not self._heap:
            raise RuntimeError("No app users this day: increase daily_visitors or adoption, or lower agent_scale.")
        return self._next_decision()

    def _next_decision(self):
        _, _, aid = heapq.heappop(self._heap)
        a = self.agents[aid]
        self._current = a
        info = {"action_mask": a.action_masks(), "agent_id": aid, "visitor_type": a.visitor_type}
        return aid, self._obs(a), info

    @property
    def current(self) -> AppVisitor:
        return self._current

    def _deviate(self, a: AppVisitor, action: int, mask: np.ndarray) -> tuple[int, bool]:
        if self.compliance >= 1.0 or self.rng.random() <= self.compliance:
            return action, True
        alternatives = [j for j in range(self.n) if mask[j] and j != action]
        if not alternatives:
            return action, True
        w = np.array([max(a.interest[j], 0.05) * max(self._pop[j], 0.1) for j in alternatives])
        return int(self.rng.choice(alternatives, p=w / w.sum())), False

    def step(self, action: int) -> dict:
        a = self._current
        assert a is not None and not a.done, "step() called without a pending decision"
        action = int(action)
        c = self._ep_cfg
        mask = a.action_masks()
        reward, terminated = 0.0, False
        a.n_decisions += 1

        if action < self.n and mask[action]:
            self._advance_routed(a.arrival + a.t)
            self._routed[action] += self.p2.agent_scale          # the system only knows what it recommended

        if not mask[action]:
            a.t += 1.0
            reward = c.illegal_penalty
        elif action == self.n:                                     # rest
            a.t += float(self.rng.uniform(*c.rest_minutes))
            a.fatigue = max(0.0, a.fatigue - c.rest_fatigue_drop)
            a.rests += 1
        elif action == self.n + 1:                                 # exit
            exit_time = float(self._sp[a.pos, self.hall]) * a.walk_mult
            if self._needs_stairs[a.pos]:
                exit_time += self.g.sample_dwell(self.stairs, self.rng, a.limited)
            a.t += exit_time
            a.pos, terminated, a.exited = self.hall, True, True
            left = a.budget - a.t
            a.minutes_left_at_end = left
            if left < 0:
                reward -= c.stranded_penalty * 0.5
            elif left < c.min_viable_visit:
                reward += c.exit_bonus
            else:
                reward -= c.early_exit_penalty * left / a.budget
        else:                                                      # move to hall j
            j, complied = self._deviate(a, action, mask)
            a.n_hall_moves += 1
            a.n_complied += int(complied)
            walk = float(self.g.walk[a.pos, j]) * a.walk_mult
            outdoor = c.outdoor_fatigue_factor if self.g.nodes[j].outdoor_trip else 1.0
            a.fatigue = min(1.0, a.fatigue + c.fatigue_per_walk_min * walk * (1.0 + 2.0 * a.fatigue) * outdoor * a.fatigue_mult)
            fatigue_arrival = a.fatigue
            t_arrive_abs = a.arrival + a.t + walk
            wait = self.wait_minutes(j, self.occupancy_at(t_arrive_abs)[j])
            dwell = self.g.sample_dwell(j, self.rng, a.limited)
            a.total_wait += wait
            if self._visitable[j]:
                novelty = 1.0 if not a.visited[j] else c.revisit_factor
                if a.visited[j]:
                    a.tut_revisits += 1
                time_factor = 0.5 + 0.5 * max(a.budget - (a.t + walk + wait), 0.0) / a.budget
                reward += c.w_enjoyment * a.interest[j] * novelty * (1.0 - 0.5 * fatigue_arrival) * time_factor
            reward -= c.w_wait * math.tanh(wait / c.wait_tau)
            reward -= c.move_cost_per_min * walk * (0.5 + fatigue_arrival)
            self._add_interval(j, t_arrive_abs, t_arrive_abs + wait + dwell)   # this visitor now adds to the crowd
            a.t += walk + wait + dwell
            a.fatigue = min(1.0, a.fatigue + c.fatigue_per_dwell_min * dwell * a.fatigue_mult)
            a.visited[j] = 1.0
            a.pos = j
            if a.budget - a.t < a._exit_minutes_estimate(j):
                reward -= c.cannot_return_penalty

        truncated = (not terminated) and a.t >= a.budget
        if truncated and a.pos != self.hall:
            reward -= c.stranded_penalty
        a.ret += reward
        done = terminated or truncated
        out = {"agent_id": a.agent_id, "reward": float(reward), "terminated": terminated,
               "truncated": truncated, "agent_done": done}
        if done:
            a.done = True
            out["final_obs"] = self._obs(a)
            out["final_mask"] = a.action_masks()
            out["episode"] = a.summary()
        else:
            self._seq += 1
            heapq.heappush(self._heap, (a.arrival + a.t, self._seq, a.agent_id))

        if self._heap:
            out["next"] = self._next_decision()
            out["day_done"] = False
        else:
            self._current = None
            out["next"] = None
            out["day_done"] = True
            out["day"] = self.day_summary()
        return out

    # ------------------------------------------------------------ metrics
    def day_summary(self) -> dict:
        eps = [a.summary() for a in self.agents]
        keys = ("return", "top3_interest_visited", "halls_seen", "total_wait", "visit_minutes", "exited")
        res = {k: float(np.mean([float(e[k]) for e in eps])) for k in keys}
        res["exit_rate"] = res.pop("exited")
        # Return of visitors who exited vs. those who ran out of time inside.
        rets = np.array([float(e["return"]) for e in eps])
        ex = np.array([bool(e["exited"]) for e in eps])
        res["return_if_exited"] = float(rets[ex].mean()) if ex.any() else float("nan")
        res["return_if_stranded"] = float(rets[~ex].mean()) if (~ex).any() else float("nan")
        res["stranded_frac"] = float((~ex).mean())
        # How visits ended (on time / early / late or out): share of visitors and their mean return (NaN if none).
        cats = np.array([e["exit_category"] for e in eps])
        for k in ("on_time", "early", "late_or_out"):
            m = cats == k
            res[f"{k}_frac"] = float(m.mean())
            res[f"return_{k}"] = float(rets[m].mean()) if m.any() else float("nan")
        step = self.p2.metric_sample_every_min
        times = np.arange(0.0, self._ep_cfg.opening_window, step)
        occ = np.array([self.occupancy_at(t) for t in times])                  # (T, n)
        vis = self._visitable
        res["overcrowded_frac"] = float(np.mean(occ[:, vis] >= self.p2.overcrowded_threshold))
        res["peak_tut_occupancy"] = float(occ[:, self._is_tut].max())
        res["mean_tut_occupancy"] = float(occ[:, self._is_tut].mean())
        # how unevenly the visitable halls are loaded over the day (lower = better spread)
        res["occupancy_std_across_halls"] = float(np.mean(occ[:, vis].std(axis=1)))
        res["n_app_agents"] = len(self.agents)
        res["app_users_real"] = len(self.agents) * self.p2.agent_scale
        res["daily_visitors"] = self.daily_visitors
        res["n_tour_groups"] = self.n_tour_groups
        return res
