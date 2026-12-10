"""Multi-seed evaluation, inference timing, and statistical comparison utilities."""
from __future__ import annotations

import time
from typing import Callable

import numpy as np
from scipy import stats

from gemrl.envs.museum_env import MuseumEnv


def evaluate_policy(
    policy,
    env_fn: Callable[[], MuseumEnv],
    seeds: list[int],
    episodes_per_seed: int = 50,
    reset_options: dict | None = None,
) -> dict:
    """Evaluate a policy over multiple seeds, tracking metrics and inference latency."""
    env = env_fn()
    seed_summaries = []

    for seed in seeds:
        rng = np.random.default_rng(seed)
        rets, top3s, halls, waits, exits, durations, inf_ms = [], [], [], [], [], [], []
        for ep_i in range(episodes_per_seed):
            ep_seed = seed * 1000 + ep_i
            obs, info = env.reset(seed=ep_seed, options=reset_options)
            done = False
            while not done:
                t0 = time.perf_counter()
                action = policy.select_action(obs, info, env, rng)
                inf_ms.append((time.perf_counter() - t0) * 1000.0)
                obs, _, terminated, truncated, info = env.step(action)
                done = terminated or truncated
            ep = info["episode"]
            rets.append(ep["return"])
            top3s.append(ep["top3_interest_visited"])
            halls.append(ep["halls_seen"])
            waits.append(ep["total_wait"])
            exits.append(float(ep["exited"]))
            durations.append(ep["visit_minutes"])

        seed_summaries.append({
            "seed": seed,
            "return": float(np.mean(rets)),
            "top3_interest_visited": float(np.mean(top3s)),
            "halls_seen": float(np.mean(halls)),
            "total_wait": float(np.mean(waits)),
            "exit_rate": float(np.mean(exits)),
            "visit_minutes": float(np.mean(durations)),
            "inference_ms": float(np.mean(inf_ms)),
        })

    metrics = ("return", "top3_interest_visited", "halls_seen", "total_wait", "exit_rate", "visit_minutes", "inference_ms")
    agg = {
        m: {
            "mean": float(np.mean([s[m] for s in seed_summaries])),
            "std": float(np.std([s[m] for s in seed_summaries], ddof=1)) if len(seed_summaries) > 1 else 0.0,
            "values": [s[m] for s in seed_summaries],
        }
        for m in metrics
    }
    return {"name": getattr(policy, "name", "policy"), "aggregate": agg, "per_seed": seed_summaries}


def compare_methods(
    primary_values: list[float],
    baseline_values: list[float],
) -> dict[str, float]:
    """Run Welch's t-test and Mann-Whitney U test across per-seed metrics."""
    a = np.asarray(primary_values, dtype=np.float64)
    b = np.asarray(baseline_values, dtype=np.float64)
    t_stat, t_p = stats.ttest_ind(a, b, equal_var=False)
    u_stat, u_p = stats.mannwhitneyu(a, b, alternative="two-sided")
    return {
        "diff_mean": float(np.mean(a) - np.mean(b)),
        "welch_t": float(t_stat) if np.isfinite(t_stat) else 0.0,
        "welch_p": float(t_p) if np.isfinite(t_p) else 1.0,
        "mannwhitney_u": float(u_stat),
        "mannwhitney_p": float(u_p),
    }


def format_markdown_table(results: list[dict], reference_name: str = "dqn") -> str:
    """Format multi-seed results and statistical comparisons into a Markdown table."""
    ref = next((r for r in results if r["name"] == reference_name), None)
    lines = [
        "| Method | Return | Top-3 Interest (%) | Halls Seen | Total Wait (min) | Exit Rate (%) | Inference (ms/step) | Welch p vs DQN | Mann-Whitney p |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        agg = r["aggregate"]
        ret_str = f"{agg['return']['mean']:.3f} ± {agg['return']['std']:.3f}"
        top3_str = f"{100 * agg['top3_interest_visited']['mean']:.1f} ± {100 * agg['top3_interest_visited']['std']:.1f}"
        halls_str = f"{agg['halls_seen']['mean']:.2f} ± {agg['halls_seen']['std']:.2f}"
        wait_str = f"{agg['total_wait']['mean']:.1f} ± {agg['total_wait']['std']:.1f}"
        exit_str = f"{100 * agg['exit_rate']['mean']:.1f}"
        inf_str = f"{agg['inference_ms']['mean']:.3f}"
        if ref is not None and r["name"] != reference_name:
            cmp = compare_methods(ref["aggregate"]["return"]["values"], agg["return"]["values"])
            wp = f"{cmp['welch_p']:.2e}"
            mp = f"{cmp['mannwhitney_p']:.2e}"
        else:
            wp, mp = "—", "—"
        lines.append(
            f"| {r['name']} | {ret_str} | {top3_str} | {halls_str} | {wait_str} | {exit_str} | {inf_str} | {wp} | {mp} |"
        )
    return "\n".join(lines)
