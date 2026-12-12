"""Two extra analyses: results by visit length, and how often visitors run into tour groups.

A. Variable episode length (mentor 9.7): a 60-min visit is ~4 decisions, a 180-min visit ~12.
   Results are split by visit budget, short (60-90 min), medium (90-120) and long (120-180),
   to check that the policy performs well across episode lengths and is not only good on one of them.

B. Tour-group surge avoidance (mentor section 6): "how much better does the RL agent do at avoiding
   tour group surge windows compared to a naive baseline?"
   For every hall visit by a routed visitor we check whether at least one tour group is inside that
   hall at the moment the visitor arrives (a "tour-group collision"), and record the wait.
   Tour-group intervals are reconstructed exactly: the generator's random-number state is captured
   just before the day's crowd is generated, and the (deterministic) tour-group part of
   `generate_crowd_timeline` is replayed from it. Every replay is checked against the number of groups
   and visitors that the simulator itself recorded, and the script stops if they differ.

Both settings: Phase 1 (one visitor, unchanged MuseumEnv) and Phase 2 (19,000/day, many app users).
No simulator file is modified; the capture hook only wraps the crowd function while the analysis runs.

    python scripts/budget_and_surge_analysis.py
"""
from __future__ import annotations

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import copy
import json
from multiprocessing import Pool
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import gemrl.envs.museum_env as p1_env_mod
import gemrl.phase2.multi_env as p2_env_mod
from gemrl.agents.dqn import DoubleDQNAgent
from gemrl.baselines import ALL_BASELINES
from gemrl.config import TourRouteConfig
from gemrl.envs.museum_env import MuseumEnv
from gemrl.generators import crowd as crowd_mod
from gemrl.phase2.evaluation import holm, load_method, paired_tests
from gemrl.phase2.forecast_baseline import ForecastOrienteeringPolicy
from gemrl.phase2.multi_env import MultiVisitorMuseumEnv

BUCKETS = (("short (60-90 min)", 60.0, 90.0), ("medium (90-120 min)", 90.0, 120.0), ("long (120-180 min)", 120.0, 180.01))
P1_METHODS = ["dqn", "forecast_orienteering", "orienteering", "most_popular", "random"]
P2_METHODS = ["shared_dqn", "shared_ppo", "phase1_dqn", "forecast_orienteering", "orienteering", "most_popular"]


# ------------------------------------------------------------------ tour-group reconstruction
_ORIG_GEN = crowd_mod.generate_crowd_timeline
_CAPTURE: dict = {}


def _capturing_generate(graph, cfg, rng, shortest_walk=None):
    _CAPTURE["rng"] = copy.deepcopy(rng)
    _CAPTURE["cfg"] = cfg
    _CAPTURE["sp"] = shortest_walk if shortest_walk is not None else graph.shortest_walk_minutes()
    _CAPTURE["graph"] = graph
    out = _ORIG_GEN(graph, cfg, rng, shortest_walk=shortest_walk)
    _CAPTURE["tour"] = _replay_tour_groups(out)
    return out


def _replay_tour_groups(timeline) -> list[np.ndarray]:
    """Replay the tour-group loop of generate_crowd_timeline with the captured RNG state.
    Returns, per node, an array of (start, end) intervals occupied by tour groups."""
    graph, cfg, sp, rng = _CAPTURE["graph"], _CAPTURE["cfg"], _CAPTURE["sp"], _CAPTURE["rng"]
    buckets: list[list[tuple[float, float, float]]] = [[] for _ in range(graph.n_nodes)]
    tour_target = cfg.daily_visitors * cfg.tour_group_share
    raw_routes = cfg.tour_routes or (TourRouteConfig(weight=1.0, nodes=(
        "grand_hall", "grand_staircase", "galleries_7_9", "tutankhamun_a", "tutankhamun_b", "grand_staircase", "grand_hall")),)
    resolved = [crowd_mod._resolve_route(graph, rt.nodes) for rt in raw_routes]
    w = np.array([rt.weight for rt in raw_routes], dtype=np.float64)
    w /= w.sum()
    windows = [(ws, max(ws + 15.0, min(we, cfg.opening_window - 45.0)))
               for ws, we in cfg.tour_group_windows if ws < cfg.opening_window - 30.0]
    if not windows:
        windows = [(30.0, max(60.0, cfg.opening_window - 60.0))]
    n_groups = total = 0
    lo, hi = cfg.tour_group_size_range
    while total < tour_target:
        size = int(rng.integers(lo, hi + 1))
        ws, we = windows[int(rng.integers(0, len(windows)))]
        t_arr = float(rng.uniform(ws, we))
        r_idx = int(rng.choice(len(resolved), p=w))
        crowd_mod._propagate_indices(graph, sp, resolved[r_idx], t_arr, float(size), cfg.tour_group_dwell_scale, buckets, rng=rng)
        n_groups += 1
        total += size
    if n_groups != timeline.n_tour_groups or total != timeline.total_tour_visitors:
        raise RuntimeError(f"tour replay mismatch: {n_groups}/{total} vs {timeline.n_tour_groups}/{timeline.total_tour_visitors}")
    return [np.array([(s, e) for s, e, _ in b]) if b else np.zeros((0, 2)) for b in buckets]


def _tour_inside(node: int, t_abs: float) -> bool:
    iv = _CAPTURE["tour"][node]
    return bool(iv.size and np.any((iv[:, 0] <= t_abs) & (t_abs < iv[:, 1])))


def _install_hook() -> None:
    p1_env_mod.generate_crowd_timeline = _capturing_generate
    p2_env_mod.generate_crowd_timeline = _capturing_generate


# ------------------------------------------------------------------ per-visitor records
def _bucket(budget: float) -> str:
    for name, lo, hi in BUCKETS:
        if lo <= budget < hi:
            return name
    return BUCKETS[-1][0]


def _p1_policy(name, seed, ckpt_dir):
    if name == "dqn":
        return DoubleDQNAgent.load(ckpt_dir / f"dqn_seed{seed}.pt")
    if name == "forecast_orienteering":
        return ForecastOrienteeringPolicy()
    return ALL_BASELINES[name]


def _p1_job(job):
    name, seed, episodes, ckpt_dir = job
    _install_hook()
    pol, env, rng = _p1_policy(name, seed, Path(ckpt_dir)), MuseumEnv(), np.random.default_rng(seed + 100)
    visitors, visits = [], []
    for i in range(episodes):
        obs, info = env.reset(seed=(seed + 100) * 1000 + i, options={"compliance": 1.0})
        done = False
        while not done:
            pos0, t0, w0 = env.pos, env.t, env.total_wait
            a = pol.select_action(obs, info, env, rng)
            obs, _, te, tr, info = env.step(a)
            done = te or tr
            if env.pos != pos0 and env._visitable[env.pos]:
                t_arr = env.arrival + t0 + float(env.g.walk[pos0, env.pos]) * env.walk_mult
                visits.append({"node": int(env.pos), "tour": _tour_inside(env.pos, t_arr),
                               "wait": env.total_wait - w0, "tut": bool(env._is_tut[env.pos])})
        visitors.append({"budget": env.budget, "return": info["episode"]["return"]})
    return (name, seed), {"visitors": visitors, "visits": visits}


def _p2_job(job):
    name, seed, comp, load, results_dir = job
    _install_hook()
    env = MultiVisitorMuseumEnv()
    pol = load_method(name, seed, results_dir)
    rng = np.random.default_rng(seed + 7)
    aid, obs, info = env.reset(seed=(seed + 100) * 1000, options={"daily_visitors": load, "compliance": comp})
    visits = []
    while True:
        a_obj, n_iv0, w0 = env.current, env._n_iv, env.current.total_wait
        out = env.step(pol.select_action(obs, info, env.current, rng))
        if env._n_iv > n_iv0:
            node, t_arr = int(env._iv_node[n_iv0]), float(env._iv_start[n_iv0])
            if env._visitable[node]:
                visits.append({"node": node, "tour": _tour_inside(node, t_arr),
                               "wait": a_obj.total_wait - w0, "tut": bool(env._is_tut[node])})
        if out["day_done"]:
            break
        aid, obs, info = out["next"]
    visitors = [{"budget": a.budget, "return": a.ret} for a in env.agents]
    return (name, comp, seed), {"visitors": visitors, "visits": visits}


# ------------------------------------------------------------------ aggregation
def _seed_stats(rec) -> dict:
    v, h = rec["visitors"], rec["visits"]
    out = {}
    for b, _, _ in BUCKETS:
        r = [x["return"] for x in v if _bucket(x["budget"]) == b]
        out[f"ret|{b}"] = float(np.mean(r)) if r else float("nan")
        out[f"n|{b}"] = len(r)
    tour = [x for x in h if x["tour"]]
    free = [x for x in h if not x["tour"]]
    tut = [x for x in h if x["tut"]]
    out["collision_rate"] = len(tour) / max(len(h), 1)
    out["tut_collision_rate"] = float(np.mean([x["tour"] for x in tut])) if tut else float("nan")
    out["wait_tour"] = float(np.mean([x["wait"] for x in tour])) if tour else float("nan")
    out["wait_free"] = float(np.mean([x["wait"] for x in free])) if free else float("nan")
    out["visits_per_visitor"] = len(h) / max(len(v), 1)
    return out


def _agg(per_seed: list[dict], key: str) -> tuple[float, float]:
    a = np.array([p[key] for p in per_seed], dtype=float)
    a = a[np.isfinite(a)]
    return (float(a.mean()), float(a.std(ddof=1)) if a.size > 1 else 0.0) if a.size else (float("nan"), 0.0)


def _section(title, methods, stats, ref):
    md = [f"### {title}", "", "**A. Return by visit length** (mean ± std over seeds; Wilcoxon p vs "
          f"`{ref}`, Holm-corrected within each column)", "",
          "| Method | " + " | ".join(b for b, _, _ in BUCKETS) + " |", "|---|" + "---:|" * len(BUCKETS)]
    pv = {}
    for b, _, _ in BUCKETS:
        others = [m for m in methods if m != ref]
        refv = [p[f"ret|{b}"] for p in stats[ref]]
        raw = [paired_tests(refv, [p[f"ret|{b}"] for p in stats[m]])["wilcoxon_p"] for m in others]
        pv[b] = dict(zip(others, holm(raw)))
    for m in methods:
        cells = []
        for b, _, _ in BUCKETS:
            mu, sd = _agg(stats[m], f"ret|{b}")
            p = "" if m == ref else f" (p={pv[b][m]:.2g})"
            cells.append(f"{mu:.3f} ± {sd:.3f}{p}")
        md.append(f"| {m} | " + " | ".join(cells) + " |")
    n_each = [int(np.mean([p[f"n|{b}"] for p in stats[ref]])) for b, _, _ in BUCKETS]
    md += ["", f"Visitors per seed in each bucket: {', '.join(f'{b.split()[0]} ≈ {n}' for (b, _, _), n in zip(BUCKETS, n_each))}.", "",
           "**B. Tour-group surge avoidance** (share of hall visits that arrive while a tour group is in the same hall)", "",
           "| Method | Hall visits during a tour group | Tutankhamun visits during a tour group | Wait when a tour group is inside (min) | Wait otherwise (min) | Hall visits per visitor |",
           "|---|---:|---:|---:|---:|---:|"]
    for m in methods:
        f = lambda k, s=1.0, d=1: "{:.{d}f} ± {:.{d}f}".format(*(s * x for x in _agg(stats[m], k)), d=d)
        md.append(f"| {m} | {f('collision_rate', 100)} % | {f('tut_collision_rate', 100)} % | {f('wait_tour')} | "
                  f"{f('wait_free')} | {f('visits_per_visitor', 1, 2)} |")
    refc = [p["collision_rate"] for p in stats[ref]]
    others = [m for m in methods if m != ref]
    adj = dict(zip(others, holm([paired_tests(refc, [p["collision_rate"] for p in stats[m]])["wilcoxon_p"] for m in others])))
    md += ["", "Collision-rate Wilcoxon p vs " + f"`{ref}` (Holm): " + ", ".join(f"{m} {adj[m]:.2g}" for m in others) + ".", ""]
    return md


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    p.add_argument("--episodes", type=int, default=50)
    p.add_argument("--load", type=int, default=19000)
    p.add_argument("--workers", type=int, default=os.cpu_count() or 2)
    p.add_argument("--results-dir", type=Path, default=Path("results_phase2"))
    return p.parse_args()


def main():
    a = parse_args()
    ckpt = a.results_dir / "phase1_reference" / "checkpoints"
    with Pool(a.workers) as pool:
        p1 = dict(pool.map(_p1_job, [(m, s, a.episodes, str(ckpt)) for m in P1_METHODS for s in a.seeds]))
        p2 = dict(pool.map(_p2_job, [(m, s, c, a.load, str(a.results_dir)) for c in (1.0, 0.3) for m in P2_METHODS for s in a.seeds]))
    s1 = {m: [_seed_stats(p1[(m, s)]) for s in a.seeds] for m in P1_METHODS}
    s2 = {c: {m: [_seed_stats(p2[(m, c, s)]) for s in a.seeds] for m in P2_METHODS} for c in (1.0, 0.3)}

    md = ["# Visit-length and tour-surge analysis", "",
          "Answers two mentor points: **9.7 variable episode length** and **section 6 tour-group surge metric**. "
          f"{len(a.seeds)} seeds; same episodes/days for every method (paired tests). Tour-group intervals are replayed from the "
          "simulator's own RNG state and checked against its recorded group counts.", "",
          "## Phase 1 setting (one visitor, compliance 1.0, 50 visits per seed)", ""]
    md += _section("Phase 1", P1_METHODS, s1, "dqn")
    for c in (1.0, 0.3):
        md += [f"## Phase 2 ({a.load:,} visitors/day, compliance {c:.1f}, 1 day per seed)", ""]
        md += _section(f"Phase 2, compliance {c:.1f}", P2_METHODS, s2[c], "shared_dqn")
    out = a.results_dir / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    (out / "budget_and_surge.md").write_text("\n".join(md), encoding="utf-8")
    (out / "budget_and_surge.json").write_text(json.dumps({"phase1": s1, "phase2": {str(c): v for c, v in s2.items()}}, indent=2), encoding="utf-8")

    fig, axes = plt.subplots(1, 3, figsize=(17, 4.4))
    x = np.arange(len(BUCKETS))
    for ax, (title, methods, st) in zip(axes[:2], (("Phase 1 (one visitor)", P1_METHODS, s1),
                                                   (f"Phase 2, {a.load:,}/day, compliance 1.0", P2_METHODS, s2[1.0]))):
        wdt = 0.8 / len(methods)
        for i, m in enumerate(methods):
            ax.bar(x + i * wdt, [_agg(st[m], f"ret|{b}")[0] for b, _, _ in BUCKETS], wdt,
                   yerr=[_agg(st[m], f"ret|{b}")[1] for b, _, _ in BUCKETS], capsize=2, label=m)
        ax.set_xticks(x + 0.4 - wdt / 2, [b for b, _, _ in BUCKETS])
        ax.set_ylabel("Mean return")
        ax.set_title(f"Return by visit length: {title}")
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=7)
    ax = axes[2]
    for c, hatch in ((1.0, ""), (0.3, "//")):
        ms = P2_METHODS
        ax.bar(np.arange(len(ms)) + (0 if c == 1.0 else 0.4), [100 * _agg(s2[c][m], "collision_rate")[0] for m in ms], 0.4,
               hatch=hatch, label=f"compliance {c:.1f}", alpha=0.85)
    ax.set_xticks(np.arange(len(P2_METHODS)) + 0.2, P2_METHODS, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("Hall visits during a tour group (%)")
    ax.set_title(f"Tour-group surge exposure, Phase 2 {a.load:,}/day")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(a.results_dir / "figures" / "budget_and_surge.png", dpi=150)
    print("\n".join(md))


if __name__ == "__main__":
    main()
