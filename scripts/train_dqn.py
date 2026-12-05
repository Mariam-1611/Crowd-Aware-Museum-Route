"""Train Masked Double-DQN across multiple seeds and plot learning curves."""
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

from gemrl.agents.dqn import DQNConfig, train_dqn
from gemrl.baselines import RandomPolicy
from gemrl.envs.museum_env import MuseumEnv
from gemrl.evaluation import evaluate_policy


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train Double-DQN on Phase 1 MuseumEnv.")
    p.add_argument("--steps", type=int, default=40_000, help="Environment steps per seed")
    p.add_argument("--seeds", type=int, nargs="+", default=list(range(10)), help="Training seeds")
    p.add_argument("--eval-interval", type=int, default=2_000)
    p.add_argument("--eval-episodes", type=int, default=40)
    p.add_argument("--scenario", type=str, default=None)
    p.add_argument("--compliance", type=float, default=1.0)
    p.add_argument("--out-dir", type=Path, default=Path("results"))
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out_dir: Path = args.out_dir
    ckpt_dir = out_dir / "checkpoints"
    fig_dir = out_dir / "figures"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    reset_opts = {"compliance": args.compliance}
    if args.scenario:
        reset_opts["scenario"] = args.scenario

    all_histories: list[list[dict]] = []
    for seed in args.seeds:
        print(f"[train_dqn] Training seed {seed} for {args.steps} steps...")
        agent, history = train_dqn(
            env_fn=MuseumEnv,
            total_steps=args.steps,
            config=DQNConfig(),
            seed=seed,
            eval_interval=args.eval_interval,
            eval_episodes=args.eval_episodes,
            reset_options=reset_opts,
        )
        agent.save(ckpt_dir / f"dqn_seed{seed}.pt")
        all_histories.append(history)
        last = history[-1]
        print(
            f"  seed {seed} final -> return={last['mean_return']:.3f}, "
            f"top3={100*last['mean_top3']:.1f}%, exit={100*last['exit_rate']:.1f}%"
        )

    # Random baseline reference line
    rand_res = evaluate_policy(RandomPolicy(), MuseumEnv, seeds=args.seeds, episodes_per_seed=40, reset_options=reset_opts)
    rand_ret = rand_res["aggregate"]["return"]["mean"]
    rand_top3 = 100.0 * rand_res["aggregate"]["top3_interest_visited"]["mean"]

    steps = [pt["step"] for pt in all_histories[0]]
    rets = np.array([[pt["mean_return"] for pt in h] for h in all_histories])
    top3s = np.array([[100.0 * pt["mean_top3"] for pt in h] for h in all_histories])

    payload = {
        "seeds": args.seeds,
        "steps": steps,
        "returns": rets.tolist(),
        "top3_pct": top3s.tolist(),
        "random_return": rand_ret,
        "random_top3_pct": rand_top3,
        "histories": all_histories,
    }
    (out_dir / "dqn_training_history.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Plot learning curves
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    ret_m, ret_s = rets.mean(axis=0), rets.std(axis=0)
    top_m, top_s = top3s.mean(axis=0), top3s.std(axis=0)

    axes[0].plot(steps, ret_m, label="Double-DQN (mean)", color="#1f77b4", linewidth=2)
    axes[0].fill_between(steps, ret_m - ret_s, ret_m + ret_s, color="#1f77b4", alpha=0.2)
    axes[0].axhline(rand_ret, color="#7f7f7f", linestyle="--", label=f"Random ({rand_ret:.2f})")
    axes[0].set_title("Phase 1 DQN Learning Curve: Episode Return")
    axes[0].set_xlabel("Training Steps")
    axes[0].set_ylabel("Mean Return")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    axes[1].plot(steps, top_m, label="Double-DQN (mean)", color="#2ca02c", linewidth=2)
    axes[1].fill_between(steps, top_m - top_s, top_m + top_s, color="#2ca02c", alpha=0.2)
    axes[1].axhline(rand_top3, color="#7f7f7f", linestyle="--", label=f"Random ({rand_top3:.1f}%)")
    axes[1].set_title("Top-3 Interest Halls Visited (%)")
    axes[1].set_xlabel("Training Steps")
    axes[1].set_ylabel("Top-3 Visited (%)")
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(fig_dir / "dqn_learning_curve.png", dpi=160)
    plt.close(fig)
    print(f"[train_dqn] Saved learning curve to {fig_dir / 'dqn_learning_curve.png'}")


if __name__ == "__main__":
    main()
