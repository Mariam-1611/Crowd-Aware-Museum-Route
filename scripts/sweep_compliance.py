"""Experiment E5: Sweep visitor compliance rate across DQN and key baselines."""
from __future__ import annotations

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from gemrl.agents.dqn import DoubleDQNAgent
from gemrl.baselines import ALL_BASELINES
from gemrl.envs.museum_env import MuseumEnv
from gemrl.evaluation import evaluate_policy


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Sweep visitor compliance rates (Experiment E5).")
    p.add_argument("--levels", type=float, nargs="+", default=[0.2, 0.3, 0.5, 0.75, 1.0])
    p.add_argument("--seeds", type=int, nargs="+", default=list(range(5)))
    p.add_argument("--episodes", type=int, default=40)
    p.add_argument("--out-dir", type=Path, default=Path("results"))
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out_dir: Path = args.out_dir
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    ckpt = sorted((out_dir / "checkpoints").glob("dqn_seed*.pt"))[0]
    dqn = DoubleDQNAgent.load(ckpt)
    policies = [dqn, ALL_BASELINES["orienteering"], ALL_BASELINES["most_popular"], ALL_BASELINES["random"]]

    sweep_data: dict[str, list[dict]] = {p.name: [] for p in policies}
    eval_seeds = [s + 200 for s in args.seeds]

    for c in args.levels:
        for p in policies:
            res = evaluate_policy(p, MuseumEnv, seeds=eval_seeds, episodes_per_seed=args.episodes, reset_options={"compliance": c})
            sweep_data[p.name].append({
                "compliance": c,
                "return_mean": res["aggregate"]["return"]["mean"],
                "return_std": res["aggregate"]["return"]["std"],
                "top3_mean": 100.0 * res["aggregate"]["top3_interest_visited"]["mean"],
            })

    (out_dir / "compliance_sweep.json").write_text(json.dumps(sweep_data, indent=2), encoding="utf-8")

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for name, rows in sweep_data.items():
        cs = [r["compliance"] for r in rows]
        means = [r["return_mean"] for r in rows]
        stds = [r["return_std"] for r in rows]
        ax.errorbar(cs, means, yerr=stds, marker="o", capsize=3, linewidth=2, label=name)
    ax.set_title("Experiment E5: Performance vs Visitor Compliance Rate")
    ax.set_xlabel("Compliance Probability (c)")
    ax.set_ylabel("Mean Episode Return")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "compliance_sweep.png", dpi=160)
    plt.close(fig)
    print(f"[sweep_compliance] Saved {fig_dir / 'compliance_sweep.png'}")


if __name__ == "__main__":
    main()
