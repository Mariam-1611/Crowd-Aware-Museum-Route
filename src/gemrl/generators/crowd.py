"""Background crowd generator: organized tour groups + timed-entry pulses."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from gemrl.config import EnvConfig, TourRouteConfig
from gemrl.graph import MuseumGraph


@dataclass
class CrowdTimeline:
    """Pre-generated background headcount intervals per node for one episode."""

    starts: list[np.ndarray]
    ends: list[np.ndarray]
    counts: list[np.ndarray]
    capacities: np.ndarray
    node_noise: np.ndarray
    n_tour_groups: int
    total_tour_visitors: int

    def headcounts(self, t_abs: float) -> np.ndarray:
        out = np.zeros(len(self.capacities), dtype=np.float64)
        for i in range(len(self.capacities)):
            s = self.starts[i]
            if s.size:
                active = (s <= t_abs) & (t_abs < self.ends[i])
                if active.any():
                    out[i] = float(self.counts[i][active].sum())
        return out

    def occupancy(self, t_abs: float) -> np.ndarray:
        occ = self.headcounts(t_abs) / self.capacities + self.node_noise
        return np.clip(occ, 0.0, 1.0)


def _resolve_route(graph: MuseumGraph, route_ids: tuple[str, ...]) -> tuple[int, ...]:
    id_set = set(graph.ids)
    return tuple(graph.index_of(nid) for nid in route_ids if nid in id_set)


def _propagate_indices(
    graph: MuseumGraph,
    shortest_walk: np.ndarray,
    route_idxs: tuple[int, ...],
    start_time: float,
    headcount: float,
    dwell_scale: float,
    buckets: list[list[tuple[float, float, float]]],
    rng: np.random.Generator | None = None,
) -> None:
    """Propagate a group/batch along pre-resolved node indices and record intervals."""
    t = start_time
    prev_idx: int | None = None
    for idx in route_idxs:
        if prev_idx is not None:
            t += float(shortest_walk[prev_idx, idx])
        if rng is not None:
            dwell = graph.sample_dwell(idx, rng) * dwell_scale
        else:
            dwell = float(graph.nodes[idx].dwell["mean"]) * dwell_scale
        buckets[idx].append((t, t + dwell, headcount))
        t += dwell
        prev_idx = idx


def _default_independent_templates(graph: MuseumGraph) -> list[tuple[float, tuple[int, ...]]]:
    ids = set(graph.ids)
    raw: list[tuple[float, tuple[str, ...]]] = [
        (0.55, ("grand_hall", "grand_staircase", "tutankhamun_a", "tutankhamun_b", "galleries_7_9", "grand_staircase", "grand_hall")),
        (0.30, ("grand_hall", "grand_staircase", "galleries_1_3", "galleries_4_6", "tutankhamun_a", "tutankhamun_b", "grand_staircase", "grand_hall")),
        (0.10, ("grand_hall", "grand_staircase", "galleries_1_3", "galleries_10_12", "grand_staircase", "grand_hall", "khufu_ships", "grand_hall")),
    ]
    if "childrens_museum" in ids:
        raw.append((0.05, ("grand_hall", "childrens_museum", "grand_hall")))
    else:
        raw[2] = (0.15, raw[2][1])
    return [(share, _resolve_route(graph, route_ids)) for share, route_ids in raw]


def generate_crowd_timeline(
    graph: MuseumGraph,
    cfg: EnvConfig,
    rng: np.random.Generator,
    shortest_walk: np.ndarray | None = None,
) -> CrowdTimeline:
    """Simulate a day of tour groups (15-40 people) and timed-entry pulses."""
    n = graph.n_nodes
    sp = shortest_walk if shortest_walk is not None else graph.shortest_walk_minutes()
    buckets: list[list[tuple[float, float, float]]] = [[] for _ in range(n)]

    # 1. Organized tour groups in the configured arrival windows
    tour_target = cfg.daily_visitors * cfg.tour_group_share
    raw_routes = cfg.tour_routes or (
        TourRouteConfig(
            weight=1.0,
            nodes=("grand_hall", "grand_staircase", "galleries_7_9", "tutankhamun_a", "tutankhamun_b", "grand_staircase", "grand_hall"),
        ),
    )
    resolved_routes = [_resolve_route(graph, rt.nodes) for rt in raw_routes]
    route_weights = np.array([rt.weight for rt in raw_routes], dtype=np.float64)
    route_weights /= route_weights.sum()

    windows = [
        (w_start, max(w_start + 15.0, min(w_end, cfg.opening_window - 45.0)))
        for w_start, w_end in cfg.tour_group_windows
        if w_start < cfg.opening_window - 30.0
    ]
    if not windows:
        windows = [(30.0, max(60.0, cfg.opening_window - 60.0))]

    n_tour_groups = 0
    total_tour_visitors = 0
    low_size, high_size = cfg.tour_group_size_range
    while total_tour_visitors < tour_target:
        size = int(rng.integers(low_size, high_size + 1))
        w_start, w_end = windows[int(rng.integers(0, len(windows)))]
        t_arr = float(rng.uniform(w_start, w_end))
        r_idx = int(rng.choice(len(resolved_routes), p=route_weights))
        _propagate_indices(graph, sp, resolved_routes[r_idx], t_arr, float(size), cfg.tour_group_dwell_scale, buckets, rng=rng)
        n_tour_groups += 1
        total_tour_visitors += size

    # 2. Timed-entry independent visitor pulses
    indep_total = max(cfg.daily_visitors - total_tour_visitors, 0)
    last_slot = max(cfg.opening_window - cfg.timed_entry_last_slot_before_close, 0.0)
    slot_starts = np.arange(0.0, last_slot + 1e-6, cfg.timed_entry_interval)
    if slot_starts.size == 0:
        slot_starts = np.array([0.0])

    templates = _default_independent_templates(graph)
    per_slot = indep_total / len(slot_starts)
    for t_slot in slot_starts:
        for share, route_idxs in templates:
            count = per_slot * share
            if count <= 0 or not route_idxs:
                continue
            for sub_offset in (2.0, 8.0, 14.0):
                _propagate_indices(graph, sp, route_idxs, float(t_slot) + sub_offset, count / 3.0, 1.0, buckets, rng=None)

    starts, ends, counts = [], [], []
    for i in range(n):
        if buckets[i]:
            arr = np.asarray(buckets[i], dtype=np.float64)
            starts.append(arr[:, 0])
            ends.append(arr[:, 1])
            counts.append(arr[:, 2])
        else:
            empty = np.empty(0, dtype=np.float64)
            starts.append(empty)
            ends.append(empty)
            counts.append(empty)

    capacities = np.array([cfg.node_capacity.get(nd.id, cfg.default_capacity) for nd in graph.nodes], dtype=np.float64)
    node_noise = rng.normal(0.0, cfg.node_noise_sd, n)
    return CrowdTimeline(
        starts=starts,
        ends=ends,
        counts=counts,
        capacities=capacities,
        node_noise=node_noise,
        n_tour_groups=n_tour_groups,
        total_tour_visitors=total_tour_visitors,
    )
