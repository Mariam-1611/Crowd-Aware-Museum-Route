"""Phase 2 evaluation: run whole museum days with one shared policy and aggregate
visitor-level and system-level metrics over seeds (mentor section 9.8)."""
from __future__ import annotations

import time
from typing import Callable

import numpy as np

from gemrl.phase2.multi_env import MultiVisitorMuseumEnv

DAY_METRICS = (
    "return", "top3_interest_visited", "halls_seen", "total_wait", "exit_rate",
    "overcrowded_frac", "peak_tut_occupancy", "mean_tut_occupancy",
    "occupancy_std_across_halls", "inference_ms",
    "return_if_exited", "return_if_stranded", "stranded_frac",
    "on_time_frac", "early_frac", "late_or_out_frac", "return_on_time", "return_early", "return_late_or_out",
)


def _nanmean(xs) -> float:
    a = np.asarray(xs, dtype=np.float64)
    return float(np.nanmean(a)) if np.isfinite(a).any() else float("nan")


def _nanstd(xs) -> float:
    a = np.asarray(xs, dtype=np.float64)
    a = a[np.isfinite(a)]
    return float(np.std(a, ddof=1)) if a.size > 1 else 0.0


def paired_tests(ref_values, other_values) -> dict:
    """Paired comparison on per-seed means (both methods ran on the same simulated days).
    Returns paired t-test and Wilcoxon signed-rank p-values (unadjusted)."""
    from scipy import stats
    a = np.asarray(ref_values, dtype=np.float64)
    b = np.asarray(other_values, dtype=np.float64)
    d = a - b
    t_p = float(stats.ttest_rel(a, b).pvalue) if np.any(d != 0) else 1.0
    w_p = float(stats.wilcoxon(a, b).pvalue) if np.any(d != 0) else 1.0
    return {"diff_mean": float(d.mean()), "paired_t_p": t_p if np.isfinite(t_p) else 1.0,
            "wilcoxon_p": w_p if np.isfinite(w_p) else 1.0}


def holm(pvals: list[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values (controls family-wise error across one table)."""
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * pvals[idx])
        adj[idx] = min(running, 1.0)
    return adj.tolist()


def run_day(policy, env: MultiVisitorMuseumEnv, seed: int, options: dict | None = None) -> dict:
    """Simulate one day; every app user is served by `policy`."""
    rng = np.random.default_rng(seed + 7)
    aid, obs, info = env.reset(seed=seed, options=options)
    inf = []
    while True:
        t0 = time.perf_counter()
        action = policy.select_action(obs, info, env.current, rng)
        inf.append((time.perf_counter() - t0) * 1000.0)
        out = env.step(action)
        if out["day_done"]:
            day = out["day"]
            day["inference_ms"] = float(np.mean(inf))
            day["decisions"] = len(inf)
            return day
        aid, obs, info = out["next"]


def evaluate_days(
    policy,
    env_fn: Callable[[], MultiVisitorMuseumEnv],
    seeds: list[int],
    days_per_seed: int = 2,
    options: dict | None = None,
) -> dict:
    env = env_fn()
    per_seed = []
    for s in seeds:
        days = [run_day(policy, env, seed=s * 1000 + d, options=options) for d in range(days_per_seed)]
        per_seed.append({"seed": s, **{m: _nanmean([d[m] for d in days]) for m in DAY_METRICS}})
    agg = {
        m: {
            "mean": _nanmean([p[m] for p in per_seed]),
            "std": _nanstd([p[m] for p in per_seed]),
            "values": [p[m] for p in per_seed],
        }
        for m in DAY_METRICS
    }
    return {"name": getattr(policy, "name", "policy"), "aggregate": agg, "per_seed": per_seed}


def aggregate_per_seed(name: str, per_seed: list[dict]) -> dict:
    agg = {
        m: {
            "mean": _nanmean([p[m] for p in per_seed]),
            "std": _nanstd([p[m] for p in per_seed]),
            "values": [p[m] for p in per_seed],
        }
        for m in DAY_METRICS
    }
    return {"name": name, "aggregate": agg, "per_seed": per_seed}


def markdown_table(results: list[dict], reference: str = "shared_dqn") -> str:
    """Main table. p-values: paired t-test and Wilcoxon signed-rank on per-seed mean return vs the
    reference (same simulated days for every method), Holm-corrected across the rows of this table."""
    ref = next((r for r in results if r["name"] == reference), None)
    others = [r for r in results if ref is not None and r["name"] != reference]
    tests = {r["name"]: paired_tests(ref["aggregate"]["return"]["values"], r["aggregate"]["return"]["values"]) for r in others}
    t_adj = dict(zip(tests, holm([t["paired_t_p"] for t in tests.values()]))) if tests else {}
    w_adj = dict(zip(tests, holm([t["wilcoxon_p"] for t in tests.values()]))) if tests else {}
    lines = [
        "| Method | Visitor return | On time: % / return | Early: % / return | Late or out: % / return | Top-3 interest (%) | Total wait (min) | Overcrowded hall-time (%) | ms/rec | paired t p (Holm) | Wilcoxon p (Holm) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        a = r["aggregate"]
        f = lambda k, s=1.0, d=3: f"{s * a[k]['mean']:.{d}f} ± {s * a[k]['std']:.{d}f}"
        cat = lambda k: f"{100 * a[k + '_frac']['mean']:.1f} / {a['return_' + k]['mean']:.3f}"
        if r["name"] in tests:
            tp, wp = f"{t_adj[r['name']]:.1e}", f"{w_adj[r['name']]:.1e}"
        else:
            tp, wp = "—", "—"
        lines.append(
            f"| {r['name']} | {f('return')} | {cat('on_time')} | {cat('early')} | {cat('late_or_out')} | "
            f"{f('top3_interest_visited', 100, 1)} | {f('total_wait', 1, 1)} | {f('overcrowded_frac', 100, 1)} | "
            f"{a['inference_ms']['mean']:.3f} | {tp} | {wp} |"
        )
    return "\n".join(lines)


# ---------------------------------------------------------------- method loading
def load_method(name: str, seed: int, results_dir, phase1_ckpt_dir=None):
    """Return a policy object for `name` ('shared_dqn[_tag]', 'shared_ppo', 'phase1_dqn',
    or a Phase 1 baseline name). Learned methods use the checkpoint of training seed `seed`."""
    from pathlib import Path

    from gemrl.agents.dqn import DoubleDQNAgent
    from gemrl.baselines import ALL_BASELINES
    from gemrl.phase2.agents import Phase1Transfer, SharedDQNPolicy, SharedPPOAgent

    results_dir = Path(results_dir)
    if name in ALL_BASELINES:
        return ALL_BASELINES[name]
    if name == "forecast_orienteering":
        from gemrl.phase2.forecast_baseline import ForecastOrienteeringPolicy
        return ForecastOrienteeringPolicy()
    if name.startswith("shared_dqn"):
        pol = SharedDQNPolicy(DoubleDQNAgent.load(results_dir / "checkpoints" / f"{name}_seed{seed}.pt"))
        pol.name = name
        return pol
    if name.startswith("shared_ppo"):
        pol = SharedPPOAgent.load(results_dir / "checkpoints" / f"{name}_seed{seed}.pt")
        pol.name = name
        return pol
    if name == "phase1_dqn":
        d = Path(phase1_ckpt_dir) if phase1_ckpt_dir else results_dir / "phase1_reference" / "checkpoints"
        agent = DoubleDQNAgent.load(d / f"dqn_seed{seed}.pt")
        return Phase1Transfer(agent, phase1_obs_dim=agent.obs_dim)
    raise ValueError(f"unknown method {name!r}")


def evaluate_method(name: str, train_seeds: list[int], results_dir, days_per_seed: int, options: dict,
                    eval_seed_offset: int = 100) -> dict:
    """One policy per training seed, each evaluated on its own held-out day seeds."""
    per_seed = []
    for s in train_seeds:
        pol = load_method(name, s, results_dir)
        r = evaluate_days(pol, MultiVisitorMuseumEnv, seeds=[s + eval_seed_offset],
                          days_per_seed=days_per_seed, options=options)
        per_seed.append({**r["per_seed"][0], "seed": s})
    return aggregate_per_seed(name, per_seed)
