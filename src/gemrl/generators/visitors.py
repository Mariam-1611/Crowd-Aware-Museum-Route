"""Visitor profile generator (type, budget, arrival, mobility, interests)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from gemrl.config import VISITOR_TYPES, EnvConfig
from gemrl.graph import MuseumGraph


@dataclass(frozen=True)
class VisitorProfile:
    visitor_type: str
    type_index: int
    budget: float
    arrival: float
    limited_mobility: bool
    walk_multiplier: float
    fatigue_multiplier: float
    interest: np.ndarray


def sample_visitor(
    graph: MuseumGraph,
    cfg: EnvConfig,
    rng: np.random.Generator,
    visitable_mask: np.ndarray,
    tut_mask: np.ndarray,
) -> VisitorProfile:
    """Sample one independent visitor profile for an episode."""
    if cfg.visitor_types:
        names = [t for t in VISITOR_TYPES if t in cfg.visitor_types]
        shares = np.array([cfg.visitor_types[t].share for t in names], dtype=np.float64)
        shares /= shares.sum()
        vtype = str(rng.choice(names, p=shares))
        type_cfg = cfg.visitor_types[vtype]
        type_index = VISITOR_TYPES.index(vtype)
        p_mob = type_cfg.p_limited_mobility
        base_walk_mult = type_cfg.walk_multiplier
        fatigue_mult = type_cfg.fatigue_multiplier
        boosts = type_cfg.interest_boost
    else:
        vtype = "solo"
        type_index = 0
        p_mob = cfg.p_limited_mobility
        base_walk_mult = 1.0
        fatigue_mult = 1.0
        boosts = {}

    budget = float(rng.uniform(*cfg.budget_range))
    arrival = float(rng.uniform(0.0, max(cfg.opening_window - budget, 1.0)))
    limited = bool(rng.random() < p_mob)
    walk_mult = base_walk_mult * (cfg.limited_mobility_walk_multiplier if limited else 1.0)

    low, high = cfg.base_interest_range
    interest = rng.uniform(low, high, graph.n_nodes) * visitable_mask
    if rng.random() < cfg.tutankhamun_priority_prob:
        t_low, t_high = cfg.tutankhamun_interest_range
        interest[tut_mask] = rng.uniform(t_low, t_high, int(tut_mask.sum()))

    for node_id, factor in boosts.items():
        if node_id in graph.ids:
            idx = graph.index_of(node_id)
            if visitable_mask[idx]:
                interest[idx] = float(np.clip(interest[idx] * factor, 0.0, 1.0))

    return VisitorProfile(
        visitor_type=vtype,
        type_index=type_index,
        budget=budget,
        arrival=arrival,
        limited_mobility=limited,
        walk_multiplier=float(walk_mult),
        fatigue_multiplier=float(fatigue_mult),
        interest=interest.astype(np.float64),
    )
