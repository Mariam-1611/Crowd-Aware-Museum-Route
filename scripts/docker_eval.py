"""Deterministic CPU-only evaluation entrypoint for Docker submission.

Loads saved Phase 1 and Phase 2 model checkpoints (no training at runtime) and
evaluates them against baselines on fixed seeds in well under 5 minutes on CPU.

    python scripts/docker_eval.py
"""
from __future__ import annotations

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

from gemrl.agents.dqn import DoubleDQNAgent
from gemrl.baselines import ALL_BASELINES
from gemrl.envs.museum_env import MuseumEnv
from gemrl.evaluation import evaluate_policy, format_markdown_table
from gemrl.graph import load_graph
from gemrl.phase2.agents import SharedDQNPolicy, make_obs_mask
from gemrl.phase2.evaluation import aggregate_per_seed, evaluate_days, evaluate_method, markdown_table
from gemrl.phase2.multi_env import MultiVisitorMuseumEnv


def _p2_job(job: tuple) -> tuple[tuple[float, str], dict]:
    comp, method, seeds, p2_dir = job
    opts = {"daily_visitors": 19000, "compliance": comp, "adoption": 0.30}
    return (comp, method), evaluate_method(method, seeds, p2_dir, days_per_seed=1, options=opts)


def main() -> None:
    t_start = time.perf_counter()
    torch.set_num_threads(1)
    torch.manual_seed(0)
    np.random.seed(0)

    p1_ckpt_dir = Path("results_phase2/phase1_reference/checkpoints")
    p2_dir = Path("results_phase2")
    p2_ckpt_dir = p2_dir / "checkpoints"
    workers = min(4, max(1, os.cpu_count() or 1))

    print("=" * 80)
    print("GEM-RL: Personalized Crowd-Aware Museum Route Planner (CPU Evaluation)")
    print("Loading saved model weights (no training at demo time)...")
    print("=" * 80)

    # 1. Phase 1 single-visitor evaluation (10 seeds x 20 episodes, compliance = 1.0)
    p1_seeds = list(range(10))
    p1_per_seed = []
    for s in p1_seeds:
        ag = DoubleDQNAgent.load(p1_ckpt_dir / f"dqn_seed{s}.pt")
        r = evaluate_policy(ag, MuseumEnv, seeds=[s + 100], episodes_per_seed=20, reset_options={"compliance": 1.0})
        p1_per_seed.append({**r["per_seed"][0], "seed": s})
    p1_results = [aggregate_per_seed_p1("dqn", p1_per_seed)]
    p1_eval_seeds = [s + 100 for s in p1_seeds]
    for name in ("orienteering", "interests_only", "shortest_path", "most_popular", "shortest_wait", "random"):
        p1_results.append(evaluate_policy(ALL_BASELINES[name], MuseumEnv, seeds=p1_eval_seeds, episodes_per_seed=20, reset_options={"compliance": 1.0}))

    print("\n[1/3] Phase 1: Single Visitor (5,000 visitors/day, compliance = 1.0, 10 seeds x 20 eps)")
    print(format_markdown_table(p1_results, reference_name="dqn"))

    # 2. Phase 2 multi-visitor evaluation at peak capacity (19,000/day, 10 seeds x 1 day)
    p2_methods = [
        "shared_dqn", "shared_ppo", "phase1_dqn", "forecast_orienteering",
        "orienteering", "interests_only", "shortest_path", "most_popular", "shortest_wait", "random",
    ]
    jobs = [(comp, m, p1_seeds, p2_dir) for comp in (1.0, 0.3) for m in p2_methods]
    if workers > 1:
        with Pool(workers) as pool:
            p2_out = dict(pool.map(_p2_job, jobs))
    else:
        p2_out = dict(_p2_job(j) for j in jobs)

    for comp in (1.0, 0.3):
        rows = [p2_out[(comp, m)] for m in p2_methods]
        print(f"\n[2/3] Phase 2: Multi-Visitor at 19,000/day, compliance = {comp:.2f} (10 seeds x 1 day)")
        print(markdown_table(rows, reference="shared_dqn"))

    # 3. Proposal Highlights: E2 Ablations (5 seeds x 1 day) & E4 Sensor Noise+Delay (5 seeds x 1 day)
    g = load_graph()
    e2_seeds = list(range(5))
    e2_rows = []
    for mode in ("shared_dqn", "no_routed", "no_crowd", "no_personalization"):
        per_s = []
        for s in e2_seeds:
            if mode == "shared_dqn":
                pol = SharedDQNPolicy(DoubleDQNAgent.load(p2_ckpt_dir / f"shared_dqn_seed{s}.pt"), name="shared_dqn")
            else:
                pol = SharedDQNPolicy(
                    DoubleDQNAgent.load(p2_ckpt_dir / f"shared_dqn_{mode}_seed{s}.pt"),
                    obs_mask=make_obs_mask(g.n_nodes, mode),
                    name=mode,
                )
            r = evaluate_days(
                pol,
                MultiVisitorMuseumEnv,
                seeds=[s + 400],
                days_per_seed=1,
                options={"daily_visitors": 19000, "compliance": 1.0, "adoption": 0.30},
            )
            per_s.append({**r["per_seed"][0], "seed": s})
        e2_rows.append(aggregate_per_seed(mode, per_s))

    print("\n[3/3] Proposal E2 Ablations at 19,000/day, compliance = 1.00 (5 seeds x 1 day)")
    print(markdown_table(e2_rows, reference="shared_dqn"))

    e4_per_s = []
    for s in e2_seeds:
        pol = SharedDQNPolicy(DoubleDQNAgent.load(p2_ckpt_dir / f"shared_dqn_seed{s}.pt"))
        r = evaluate_days(
            pol,
            MultiVisitorMuseumEnv,
            seeds=[s + 600],
            days_per_seed=1,
            options={"daily_visitors": 19000, "compliance": 1.0, "adoption": 0.30, "obs_noise_sd": 0.10, "delay_min": 15.0},
        )
        e4_per_s.append({**r["per_seed"][0], "seed": s})
    e4_agg = aggregate_per_seed("shared_dqn_noisy_delayed", e4_per_s)["aggregate"]
    print(
        f"\nE4 Robustness Check (noise_sd=0.10, delay=15 min @ 19,000/day, 5 seeds): "
        f"return={e4_agg['return']['mean']:.3f} ± {e4_agg['return']['std']:.3f}, "
        f"wait={e4_agg['total_wait']['mean']:.1f} min"
    )
    print(f"\nCompleted deterministic CPU evaluation in {time.perf_counter() - t_start:.1f}s.")


def aggregate_per_seed_p1(name: str, per_seed: list[dict]) -> dict:
    metrics = ("return", "top3_interest_visited", "halls_seen", "total_wait", "exit_rate", "visit_minutes", "inference_ms")
    agg = {
        m: {
            "mean": float(np.mean([s[m] for s in per_seed])),
            "std": float(np.std([s[m] for s in per_seed], ddof=1)) if len(per_seed) > 1 else 0.0,
            "values": [s[m] for s in per_seed],
        }
        for m in metrics
    }
    return {"name": name, "aggregate": agg, "per_seed": per_seed}


if __name__ == "__main__":
    main()
