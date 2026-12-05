"""Evaluate trained Double-DQN and all five baselines across multiple seeds."""
from __future__ import annotations

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from gemrl.agents.dqn import DoubleDQNAgent
from gemrl.baselines import ALL_BASELINES
from gemrl.envs.museum_env import MuseumEnv
from gemrl.evaluation import compare_methods, evaluate_policy, format_markdown_table


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Compare Phase 1 Double-DQN against 5 baselines.")
    p.add_argument("--seeds", type=int, nargs="+", default=list(range(10)), help="Evaluation seeds (>=10 recommended)")
    p.add_argument("--episodes", type=int, default=50, help="Episodes per seed")
    p.add_argument("--scenario", type=str, default=None)
    p.add_argument("--compliance", type=float, default=1.0)
    p.add_argument("--out-dir", type=Path, default=Path("results"))
    return p.parse_args()


def _evaluate_dqn_checkpoints(
    ckpt_dir: Path,
    seeds: list[int],
    episodes_per_seed: int,
    reset_options: dict,
) -> dict:
    """Evaluate per-seed DQN checkpoints (one model per seed, or single fallback checkpoint)."""
    per_seed = []
    for seed in seeds:
        ckpt = ckpt_dir / f"dqn_seed{seed}.pt"
        if not ckpt.exists():
            candidates = sorted(ckpt_dir.glob("dqn_seed*.pt"))
            if not candidates:
                raise FileNotFoundError(f"No DQN checkpoints found in {ckpt_dir}. Run scripts/train_dqn.py first.")
            ckpt = candidates[0]
        agent = DoubleDQNAgent.load(ckpt)
        res = evaluate_policy(agent, MuseumEnv, seeds=[seed + 100], episodes_per_seed=episodes_per_seed, reset_options=reset_options)
        entry = res["per_seed"][0]
        entry["seed"] = seed
        per_seed.append(entry)

    metrics = ("return", "top3_interest_visited", "halls_seen", "total_wait", "exit_rate", "visit_minutes", "inference_ms")
    agg = {
        m: {
            "mean": float(np.mean([s[m] for s in per_seed])),
            "std": float(np.std([s[m] for s in per_seed], ddof=1)) if len(per_seed) > 1 else 0.0,
            "values": [s[m] for s in per_seed],
        }
        for m in metrics
    }
    return {"name": "dqn", "aggregate": agg, "per_seed": per_seed}


def main() -> None:
    args = parse_args()
    out_dir: Path = args.out_dir
    ckpt_dir = out_dir / "checkpoints"
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    reset_opts = {"compliance": args.compliance}
    if args.scenario:
        reset_opts["scenario"] = args.scenario

    eval_seeds = [s + 100 for s in args.seeds]
    results = [_evaluate_dqn_checkpoints(ckpt_dir, args.seeds, args.episodes, reset_opts)]

    for name, policy in ALL_BASELINES.items():
        print(f"[eval_baselines] Evaluating {name} across {len(args.seeds)} seeds x {args.episodes} episodes...")
        res = evaluate_policy(policy, MuseumEnv, seeds=eval_seeds, episodes_per_seed=args.episodes, reset_options=reset_opts)
        results.append(res)

    table = format_markdown_table(results, reference_name="dqn")
    print("\n" + table + "\n")

    dqn_rets = results[0]["aggregate"]["return"]["values"]
    comparisons = {
        r["name"]: compare_methods(dqn_rets, r["aggregate"]["return"]["values"])
        for r in results[1:]
    }

    md_lines = [
        "# Phase 1 Baseline Comparison Results",
        "",
        f"- **Seeds:** {len(args.seeds)} per method x {args.episodes} episodes/seed",
        f"- **Scenario:** {args.scenario or 'default (peak_season)'}",
        f"- **Compliance:** {args.compliance:.2f}",
        "",
        table,
        "",
    ]
    (out_dir / "phase1_results.md").write_text("\n".join(md_lines), encoding="utf-8")
    (out_dir / "phase1_metrics.json").write_text(
        json.dumps({"results": results, "comparisons_vs_dqn": comparisons}, indent=2),
        encoding="utf-8",
    )

    # Bar chart comparison
    names = [r["name"] for r in results]
    x = np.arange(len(names))
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
    panels = [
        (axes[0, 0], "return", 1.0, "Mean Episode Return"),
        (axes[0, 1], "top3_interest_visited", 100.0, "Top-3 Interest Visited (%)"),
        (axes[1, 0], "total_wait", 1.0, "Mean Total Wait (min)"),
        (axes[1, 1], "inference_ms", 1.0, "Inference Time (ms / recommendation)"),
    ]
    colors = ["#1f77b4", "#7f7f7f", "#ff7f0e", "#2ca02c", "#9467bd", "#d62728"]

    for ax, key, scale, title in panels:
        means = [scale * r["aggregate"][key]["mean"] for r in results]
        stds = [scale * r["aggregate"][key]["std"] for r in results]
        ax.bar(x, means, yerr=stds, capsize=4, color=colors[: len(names)], alpha=0.88)
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=20, ha="right")
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(fig_dir / "baseline_comparison.png", dpi=160)
    plt.close(fig)
    print(f"[eval_baselines] Saved report to {out_dir / 'phase1_results.md'} and {fig_dir / 'baseline_comparison.png'}")


if __name__ == "__main__":
    main()
