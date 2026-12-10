"""Load the GEM museum graph from configs/graph.yml."""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

DEFAULT_PATH = Path(__file__).resolve().parents[2] / "configs" / "graph.yml"


@dataclass(frozen=True)
class Node:
    index: int
    id: str
    name: str
    kind: str
    area_sqm: float | None
    requires_dedicated_trip: bool
    outdoor_trip: bool
    dwell: dict


def _sample(spec: dict, rng: np.random.Generator) -> float:
    family = spec["family"]
    if family == "normal":
        x = rng.normal(spec["mean"], spec["sd"])
    elif family == "lognormal":
        sigma = spec["sigma"]
        mu = math.log(spec["mean"]) - sigma ** 2 / 2      # so that the mean of the distribution is spec["mean"]
        x = rng.lognormal(mu, sigma)
    elif family == "fixed":
        x = spec["mean"]
    else:
        raise ValueError(f"unknown dwell family: {family}")
    return float(min(max(x, spec.get("min", 0.0)), spec.get("max", math.inf)))


class MuseumGraph:
    """Nodes, walking times and dwell-time distributions of the museum."""

    def __init__(self, nodes, walk, entry_id, exit_id, mandatory_id, limited_mobility):
        self.nodes = list(nodes)
        self.walk = walk                      # (n, n) minutes; np.inf = no direct corridor; 0 on the diagonal
        self.entry_id = entry_id
        self.exit_id = exit_id
        self.mandatory_id = mandatory_id
        self._limited = limited_mobility      # dict: node id -> dwell spec for limited-mobility visitors
        self._index = {n.id: n.index for n in self.nodes}

    @property
    def n_nodes(self) -> int:
        return len(self.nodes)

    @property
    def ids(self) -> list[str]:
        return [n.id for n in self.nodes]

    def index_of(self, node_id: str) -> int:
        return self._index[node_id]

    def adjacency(self) -> np.ndarray:
        adj = np.isfinite(self.walk)
        np.fill_diagonal(adj, False)
        return adj

    def neighbors(self, i: int) -> np.ndarray:
        return np.flatnonzero(self.adjacency()[i])

    def walk_minutes(self, i: int, j: int) -> float:
        return float(self.walk[i, j])

    def reachable_from(self, start_id: str, avoid_id: str | None = None) -> set[str]:
        # nodes reachable from start without passing through avoid_id
        adj = self.adjacency()
        start = self.index_of(start_id)
        avoid = self.index_of(avoid_id) if avoid_id else None
        seen, stack = {start}, [start]
        while stack:
            cur = stack.pop()
            for nxt in np.flatnonzero(adj[cur]):
                if nxt != avoid and nxt not in seen:
                    seen.add(int(nxt))
                    stack.append(int(nxt))
        return {self.nodes[k].id for k in seen}

    def shortest_walk_minutes(self) -> np.ndarray:
        # Floyd-Warshall: fastest walking time between every pair of nodes
        d = self.walk.copy()
        for k in range(self.n_nodes):
            d = np.minimum(d, d[:, [k]] + d[[k], :])
        return d

    def sample_dwell(self, i: int, rng: np.random.Generator, limited_mobility: bool = False) -> float:
        node = self.nodes[i]
        if limited_mobility and node.id in self._limited:
            return _sample(self._limited[node.id], rng)
        return _sample(node.dwell, rng)


def load_graph(path=None, include_childrens_museum: bool | None = None) -> MuseumGraph:
    path = Path(path) if path else DEFAULT_PATH
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))

    if include_childrens_museum is None:
        include_childrens_museum = cfg.get("options", {}).get("include_childrens_museum", True)

    all_ids = [n["id"] for n in cfg["nodes"]]
    if len(set(all_ids)) != len(all_ids):
        raise ValueError("graph.yml: duplicate node ids")
    kept = [n for n in cfg["nodes"] if include_childrens_museum or not n.get("optional", False)]
    dropped = set(all_ids) - {n["id"] for n in kept}

    nodes = []
    for i, n in enumerate(kept):
        if "family" not in n.get("dwell", {}):
            raise ValueError(f"graph.yml: node {n['id']} has no dwell distribution")
        nodes.append(Node(
            index=i, id=n["id"], name=n["name"], kind=n["kind"],
            area_sqm=n.get("area_sqm"),
            requires_dedicated_trip=bool(n.get("requires_dedicated_trip", False)),
            outdoor_trip=bool(n.get("outdoor_trip", False)),
            dwell=n["dwell"],
        ))
    index = {n.id: n.index for n in nodes}

    walk = np.full((len(nodes), len(nodes)), np.inf)
    np.fill_diagonal(walk, 0.0)
    for a, b, minutes in cfg["edges"]:
        if a in dropped or b in dropped:
            continue
        if a not in index or b not in index:
            raise ValueError(f"graph.yml: edge uses unknown node: {a} - {b}")
        if minutes <= 0:
            raise ValueError(f"graph.yml: walking time must be positive: {a} - {b}")
        walk[index[a], index[b]] = walk[index[b], index[a]] = float(minutes)

    entry, exit_, mandatory = cfg["entry_node"], cfg["exit_node"], cfg["mandatory_transition"]
    for key in (entry, exit_, mandatory):
        if key not in index:
            raise ValueError(f"graph.yml: unknown node in entry/exit/mandatory settings: {key}")

    limited = {
        "grand_staircase": cfg["accessibility"]["limited_mobility"]["grand_staircase_transit"]
    } if "accessibility" in cfg else {}

    graph = MuseumGraph(nodes, walk, entry, exit_, mandatory, limited)
    unreachable = set(graph.ids) - graph.reachable_from(entry)
    if unreachable:
        raise ValueError(f"graph.yml: nodes not reachable from the entry: {sorted(unreachable)}")
    return graph
