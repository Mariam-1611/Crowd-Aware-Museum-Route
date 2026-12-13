"""Experiment E2 (Proposal H3): Phase 2 observation ablations.

Trains and evaluates Shared Double-DQN with feature groups masked out:
  - shared_dqn        : full 5n + 11 observation (uses existing checkpoints if --eval-only)
  - no_routed         : zeros out the n mean-field routed-count inputs (tests H3)
  - no_crowd          : zeros out both occupancy (n) and routed counts (n)
  - no_personalization: zeros out visitor interest vector (n)

    python scripts/phase2_ablations.py
"""
from __future__ import annotations

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from gemrl.agents.dqn import DoubleDQNAgent, DQNConfig
from gemrl.graph import load_graph
from gemrl.phase2.agents import SharedDQNPolicy, make_obs_mask, train_shared_dqn
from gemrl.phase2.evaluation import aggregate_per_seed, evaluate_days, markdown_table
from gemrl.phase2.multi_env import MultiVisitorMuseumEnv

ABLATIONS = ("no_routed", "no_crowd", "no_personalization")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run Experiment E2 ablations on Phase 2 Shared DQN.")
    p.add_argument("--seeds", type=int, nargs="+", default=list(range(5)))
    p.add_argument("--days", type=int, default=150, help="Training days per seed")
    p.add_argument("--eval-days", type=int, default=3, help="Evaluation days per seed")
    p.add_argument("--load", type=int, default=19000)
    p.add_argument("--compliance", type=float, nargs="+", default=[1.0, 0.3])
    p.add_argument("--workers", type=int, default=max(1, os.cpu_count() or 2))
    p.add_argument("--eval-only", action="store_true")
    p.add_argument("--out-dir", type=Path, default=Path("results_phase2"))
    return p.parse_args()


def _train_one(job: tuple) -> str:
    mode, seed, days, ckpt_path = job
    g = load_graph()
    obs_mask = make_obs_mask(g.n_nodes, mode)
    agent, _ = train_shared_dqn(
        MultiVisitorMuseumEnv,
        n_days=days,
        config=DQNConfig(),
        seed=seed,
        eval_every_days=days,
        obs_mask=obs_mask,
        policy_name=f"shared_dqn_{mode}",
    )
    agent.save(ckpt_path)
    return f"{mode} seed {seed}"


def _eval_one(job: tuple) -> tuple[tuple[str, float, int], dict]:
    mode, seed, eval_days, load, comp, ckpt_dir = job
    g = load_graph()
    if mode == "shared_dqn":
        ckpt = ckpt_dir / f"shared_dqn_seed{seed}.pt"
        pol = SharedDQNPolicy(DoubleDQNAgent.load(ckpt), name="shared_dqn")
    else:
        ckpt = ckpt_dir / f"shared_dqn_{mode}_seed{seed}.pt"
        pol = SharedDQNPolicy(DoubleDQNAgent.load(ckpt), obs_mask=make_obs_mask(g.n_nodes, mode), name=mode)
    res = evaluate_days(
        pol,
        MultiVisitorMuseumEnv,
        seeds=[seed + 400],
        days_per_seed=eval_days,
        options={"daily_visitors": load, "compliance": comp, "adoption": 0.30},
    )
    return (mode, comp, seed), {**res["per_seed"][0], "seed": seed}


def main() -> None:
    a = parse_args()
    ckpt_dir = a.out_dir / "checkpoints"
    fig_dir = a.out_dir / "figures"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    if not a.eval_only:
        train_jobs = [
            (mode, s, a.days, ckpt_dir / f"shared_dqn_{mode}_seed{s}.pt")
            for mode in ABLATIONS
            for s in a.seeds
        ]
        with Pool(min(a.workers, len(train_jobs))) as pool:
            for done_msg in pool.imap_unordered(_train_one, train_jobs):
                print(f"[ablations] trained {done_msg}", flush=True)

    methods = ("shared_dqn", *ABLATIONS)
    eval_jobs = [
        (m, s, a.eval_days, a.load, c, ckpt_dir)
        for c in a.compliance
        for m in methods
        for s in a.seeds
    ]
    with Pool(min(a.workers, len(eval_jobs))) as pool:
        raw = dict(pool.map(_eval_one, eval_jobs))

    md = [
        "# Experiment E2: Phase 2 Observation Ablations (H3)",
        "",
        f"- **Seeds:** {len(a.seeds)} per ablation x {a.eval_days} simulated days at {a.load:,} visitors/day (`adoption = 0.30`)",
        "- Tests isolated feature removal: `no_routed` (zeros out mean-field routed counts), `no_crowd` (zeros out occupancy + routed), and `no_personalization` (zeros out visitor interest).",
        "",
    ]
    json_out: dict = {}
    agg_by_comp: dict[float, list[dict]] = {}
    for c in a.compliance:
        rows = [aggregate_per_seed(m, [raw[(m, c, s)] for s in a.seeds]) for m in methods]
        agg_by_comp[c] = rows
        md += [f"## Compliance {c:.2f} · {a.load:,} visitors/day", "", markdown_table(rows, reference="shared_dqn"), ""]
        json_out[f"{c:.2f}"] = rows

    (a.out_dir / "phase2_ablations.md").write_text("\n".join(md), encoding="utf-8")
    (a.out_dir / "phase2_ablations.json").write_text(json.dumps(json_out, indent=2), encoding="utf-8")

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.3))
    c_main = a.compliance[0]
    rows = agg_by_comp[c_main]
    names = [r["name"] for r in rows]
    x = np.arange(len(names))
    panels = [
        (axes[0], "return", 1.0, "Mean visitor return"),
        (axes[1], "peak_tut_occupancy", 100.0, "Peak Tutankhamun occ (%)"),
        (axes[2], "occupancy_std_across_halls", 100.0, "Hall load imbalance std (%)"),
    ]
    colors = ["#1f77b4", "#ff7f0e", "#d62728", "#9467bd"]
    for ax, k, s, title in panels:
        m_vals = [s * r["aggregate"][k]["mean"] for r in rows]
        s_vals = [s * r["aggregate"][k]["std"] for r in rows]
        ax.bar(x, m_vals, yerr=s_vals, capsize=4, color=colors[: len(names)], alpha=0.9)
        ax.set_xticks(x, names, rotation=18, ha="right")
        ax.set_title(f"{title}\n(c={c_main:.2f})")
        ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(fig_dir / "phase2_ablations.png", dpi=150)
    plt.close(fig)
    print("\n".join(md))


if __name__ == "__main__":
    main()
