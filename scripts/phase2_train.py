"""Phase 2: train the shared policy (Double-DQN or PPO) on the multi-visitor museum.

Load curriculum 5,000 -> 19,000 visitors/day; adoption and compliance randomised per day.
Learning curves are evaluated greedily at 5,000 and 19,000/day (compliance 1.0 so the
curve shows what the policy learned, not compliance noise; low-compliance results are in
phase2_eval.py / phase2_sweeps.py).

    python scripts/phase2_train.py --algo dqn --seeds 0 1 2 3 4 5 6 7 8 9
    python scripts/phase2_train.py --algo ppo --seeds 0 1 2 3 4 5 6 7 8 9
    python scripts/phase2_train.py --algo dqn --gamma 0.95 --tag g095 --seeds 0 1 2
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

from gemrl.agents.dqn import DQNConfig
from gemrl.phase2.agents import PPOConfig, train_shared_dqn, train_shared_ppo
from gemrl.phase2.evaluation import evaluate_days
from gemrl.phase2.multi_env import MultiVisitorMuseumEnv

CURVE_LOADS = (5000, 19000)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train the Phase 2 shared policy.")
    p.add_argument("--algo", choices=["dqn", "ppo"], default="dqn")
    p.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    p.add_argument("--days", type=int, default=150, help="Simulated museum days per seed")
    p.add_argument("--gamma", type=float, default=0.96)
    p.add_argument("--lr", type=float, default=None, help="PPO only: learning rate (default from PPOConfig)")
    p.add_argument("--ent", type=float, default=None, help="PPO only: entropy coefficient (default from PPOConfig)")
    p.add_argument("--scenario", type=str, default=None)
    p.add_argument("--eval-every", type=int, default=5)
    p.add_argument("--tag", type=str, default="", help="Suffix for checkpoint names (e.g. g095)")
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2)))
    p.add_argument("--out-dir", type=Path, default=Path("results_phase2"))
    return p.parse_args()


def _curve_eval(policy) -> dict:
    out = {}
    for load in CURVE_LOADS:
        r = evaluate_days(policy, MultiVisitorMuseumEnv, seeds=[900, 901], days_per_seed=1,
                          options={"daily_visitors": load, "compliance": 1.0, "adoption": 0.30})
        out[f"ret@{load}"] = r["aggregate"]["return"]["mean"]
        out[f"wait@{load}"] = r["aggregate"]["total_wait"]["mean"]
        out[f"overcrowd@{load}"] = r["aggregate"]["overcrowded_frac"]["mean"]
    return out


def _train_one(job: tuple) -> tuple[int, list[dict]]:
    algo, seed, days, gamma, scenario, eval_every, ckpt_path, ppo_over = job
    log = lambda s: print(f"[{algo} seed {seed}]{s}", flush=True)
    if algo == "dqn":
        agent, hist = train_shared_dqn(MultiVisitorMuseumEnv, n_days=days, config=DQNConfig(gamma=gamma),
                                       seed=seed, eval_every_days=eval_every, eval_fn=_curve_eval,
                                       scenario=scenario, log=log)
    else:
        agent, hist = train_shared_ppo(MultiVisitorMuseumEnv, n_days=days, config=PPOConfig(gamma=gamma, **ppo_over),
                                       seed=seed, eval_every_days=eval_every, eval_fn=_curve_eval,
                                       scenario=scenario, log=log)
    agent.save(ckpt_path)
    return seed, hist


def main() -> None:
    args = parse_args()
    ckpt_dir = args.out_dir / "checkpoints"
    fig_dir = args.out_dir / "figures"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    tag = f"_{args.tag}" if args.tag else ""
    name = f"shared_{args.algo}{tag}"

    ppo_over = {k: v for k, v in (("lr", args.lr), ("ent_coef", args.ent)) if v is not None}
    jobs = [(args.algo, s, args.days, args.gamma, args.scenario, args.eval_every,
             ckpt_dir / f"{name}_seed{s}.pt", ppo_over) for s in args.seeds]
    if args.workers > 1:
        with Pool(min(args.workers, len(jobs))) as pool:
            results = pool.map(_train_one, jobs)
    else:
        results = [_train_one(j) for j in jobs]
    results.sort()
    histories = [h for _, h in results]

    days = [pt["day"] for pt in histories[0]]
    payload = {"algo": args.algo, "gamma": args.gamma, "seeds": args.seeds, "days": days, "histories": histories}
    (args.out_dir / f"{name}_training_history.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    colors = {5000: "#1f77b4", 19000: "#d62728"}
    for load in CURVE_LOADS:
        r = np.array([[pt[f"ret@{load}"] for pt in h] for h in histories])
        w = np.array([[pt[f"wait@{load}"] for pt in h] for h in histories])
        for ax, arr in ((axes[0], r), (axes[1], w)):
            m, s = arr.mean(0), arr.std(0)
            ax.plot(days, m, color=colors[load], lw=2, label=f"{load:,}/day")
            ax.fill_between(days, m - s, m + s, color=colors[load], alpha=0.2)
    axes[0].set_title(f"Phase 2 shared {args.algo.upper()} (γ={args.gamma}): visitor return")
    axes[0].set_ylabel("Mean return per app user")
    axes[1].set_title("Mean total wait per app user (min)")
    for ax in axes:
        ax.set_xlabel("Simulated museum days")
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / f"{name}_learning_curve.png", dpi=160)
    plt.close(fig)
    print(f"[phase2_train] saved {fig_dir / f'{name}_learning_curve.png'}")


if __name__ == "__main__":
    main()
