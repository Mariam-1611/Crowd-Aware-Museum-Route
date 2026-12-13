"""Proposal Experiments E3, E4, and E6 for Phase 2.

E3: Reward-weight sensitivity (balanced vs interest_heavy vs wait_averse).
E4: Crowd observation noise & sensor delay sweep (Hypothesis H4).
E6: Generalization to unseen tour-group patterns and unseen visitor-type mixes.

    python scripts/phase2_proposal_experiments.py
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

from gemrl.agents.dqn import DoubleDQNAgent, DQNConfig
from gemrl.baselines import ALL_BASELINES
from gemrl.config import TourRouteConfig, VisitorTypeConfig, load_env_config
from gemrl.phase2.agents import SharedDQNPolicy, train_shared_dqn
from gemrl.phase2.evaluation import DAY_METRICS, aggregate_per_seed, evaluate_days, holm, paired_tests
from gemrl.phase2.forecast_baseline import ForecastOrienteeringPolicy
from gemrl.phase2.multi_env import MultiVisitorMuseumEnv

E3_VARIANTS = {
    "balanced": (1.0, 0.5),
    "interest_heavy": (1.5, 0.35),
    "wait_averse": (0.8, 0.8),
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run Proposal experiments E3, E4, and E6.")
    p.add_argument("--only", choices=["e3", "e4", "e6"], default=None)
    p.add_argument("--e3-seeds", type=int, nargs="+", default=list(range(5)))
    p.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    p.add_argument("--days", type=int, default=150, help="Training days for E3 variants")
    p.add_argument("--eval-days", type=int, default=2)
    p.add_argument("--load", type=int, default=19000)
    p.add_argument("--workers", type=int, default=max(1, os.cpu_count() or 2))
    p.add_argument("--out-dir", type=Path, default=Path("results_phase2"))
    return p.parse_args()


def _make_reward_env(w_enjoy: float, w_wait: float) -> MultiVisitorMuseumEnv:
    cfg = load_env_config()
    cfg.w_enjoyment = w_enjoy
    cfg.w_wait = w_wait
    return MultiVisitorMuseumEnv(config=cfg)


def _train_e3_job(job: tuple) -> str:
    name, w_enjoy, w_wait, seed, days, ckpt_path = job
    agent, _ = train_shared_dqn(
        lambda: _make_reward_env(w_enjoy, w_wait),
        n_days=days,
        config=DQNConfig(),
        seed=seed,
        eval_every_days=days,
        policy_name=f"shared_dqn_{name}",
    )
    agent.save(ckpt_path)
    return f"{name} seed {seed}"


def _eval_e3_job(job: tuple) -> tuple[tuple[str, float, int], dict]:
    name, seed, eval_days, load, comp, ckpt_dir = job
    ckpt = ckpt_dir / ("shared_dqn_seed" if name == "balanced" else f"shared_dqn_e3_{name}_seed")
    ckpt = Path(f"{ckpt}{seed}.pt")
    pol = SharedDQNPolicy(DoubleDQNAgent.load(ckpt), name=name)
    # Evaluate on the standard default reward config so returns are comparable on one scale
    res = evaluate_days(
        pol,
        MultiVisitorMuseumEnv,
        seeds=[seed + 500],
        days_per_seed=eval_days,
        options={"daily_visitors": load, "compliance": comp, "adoption": 0.30},
    )
    return (name, comp, seed), {**res["per_seed"][0], "seed": seed}


def run_e3(a, pool) -> tuple[list[str], dict]:
    ckpt_dir = a.out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    jobs = [
        (name, w_e, w_w, s, a.days, ckpt_dir / f"shared_dqn_e3_{name}_seed{s}.pt")
        for name, (w_e, w_w) in E3_VARIANTS.items()
        if name != "balanced"
        for s in a.e3_seeds
    ]
    for msg in pool.imap_unordered(_train_e3_job, jobs):
        print(f"[E3] trained {msg}", flush=True)

    eval_jobs = [
        (name, s, a.eval_days, a.load, comp, ckpt_dir)
        for comp in (1.0, 0.3)
        for name in E3_VARIANTS
        for s in a.e3_seeds
    ]
    raw = dict(pool.map(_eval_e3_job, eval_jobs))

    md = [
        "## E3: reward-weight sensitivity",
        "",
        f"{len(a.e3_seeds)} seeds x {a.eval_days} days at {a.load:,}/day (evaluated under default balanced reward scale for return comparability).",
        "",
        "| Variant (w_enjoy, w_wait) | Compliance | Default-scale return | Top-3 interest (%) | Halls seen | Total wait (min) | On time (%) | Overcrowded (%) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    out_data: dict = {}
    for comp in (1.0, 0.3):
        for name, (w_e, w_w) in E3_VARIANTS.items():
            agg = aggregate_per_seed(name, [raw[(name, comp, s)] for s in a.e3_seeds])["aggregate"]
            out_data[f"{name}|{comp:.1f}"] = agg
            md.append(
                f"| `{name}` ({w_e:.2f}, {w_w:.2f}) | {comp:.1f} | "
                f"{agg['return']['mean']:.3f} ± {agg['return']['std']:.3f} | "
                f"{100*agg['top3_interest_visited']['mean']:.1f} ± {100*agg['top3_interest_visited']['std']:.1f} | "
                f"{agg['halls_seen']['mean']:.2f} | {agg['total_wait']['mean']:.1f} | "
                f"{100*agg['on_time_frac']['mean']:.1f} | {100*agg['overcrowded_frac']['mean']:.1f} |"
            )
    md.append("")
    return md, out_data


def _eval_e4_job(job: tuple) -> tuple[tuple[str, float, float, float, int], dict]:
    kind, val, noise_sd, delay_min, comp, seed, eval_days, load, ckpt_dir = job
    pol = SharedDQNPolicy(DoubleDQNAgent.load(ckpt_dir / f"shared_dqn_seed{seed}.pt"))
    res = evaluate_days(
        pol,
        MultiVisitorMuseumEnv,
        seeds=[seed + 600],
        days_per_seed=eval_days,
        options={
            "daily_visitors": load,
            "compliance": comp,
            "adoption": 0.30,
            "obs_noise_sd": noise_sd,
            "delay_min": delay_min,
        },
    )
    return (kind, val, comp, seed), {**res["per_seed"][0], "seed": seed}


def run_e4(a, pool) -> tuple[list[str], dict]:
    ckpt_dir = a.out_dir / "checkpoints"
    noise_levels = (0.0, 0.05, 0.10, 0.20)
    delay_levels = (0.0, 5.0, 15.0, 30.0)
    jobs = []
    for comp in (1.0, 0.3):
        for ns in noise_levels:
            for s in a.seeds:
                jobs.append(("noise", ns, ns, 0.0, comp, s, a.eval_days, a.load, ckpt_dir))
        for dl in delay_levels:
            for s in a.seeds:
                jobs.append(("delay", dl, 0.04, dl, comp, s, a.eval_days, a.load, ckpt_dir))
    raw = dict(pool.map(_eval_e4_job, jobs))

    md = [
        "## E4: observation noise and sensor delay (H4)",
        "",
        f"{len(a.seeds)} seeds x {a.eval_days} days at {a.load:,}/day. Noise/delay affect the crowd observations only; physical queue waits reflect the true crowd.",
        "",
        "### Observation noise sweep (delay = 0 min)",
        "",
        "| Noise SD | Return (c=1.0) | Wait min (c=1.0) | Return (c=0.3) | paired t p vs 0.0 (c=1.0) |",
        "|---:|---:|---:|---:|---:|",
    ]
    out_data: dict = {"noise": {}, "delay": {}}
    base_noise_vals = {c: [raw[("noise", 0.0, c, s)]["return"] for s in a.seeds] for c in (1.0, 0.3)}
    for ns in noise_levels:
        r1 = aggregate_per_seed(f"noise_{ns}", [raw[("noise", ns, 1.0, s)] for s in a.seeds])["aggregate"]
        r03 = aggregate_per_seed(f"noise_{ns}", [raw[("noise", ns, 0.3, s)] for s in a.seeds])["aggregate"]
        out_data["noise"][f"{ns:.2f}"] = {"1.0": r1, "0.3": r03}
        p = "—" if ns == 0.0 else f"{paired_tests(base_noise_vals[1.0], r1['return']['values'])['paired_t_p']:.2e}"
        md.append(
            f"| {ns:.2f} | {r1['return']['mean']:.3f} ± {r1['return']['std']:.3f} | "
            f"{r1['total_wait']['mean']:.1f} | {r03['return']['mean']:.3f} ± {r03['return']['std']:.3f} | {p} |"
        )

    md += [
        "",
        "### Sensor delay sweep (noise SD = 0.04)",
        "",
        "| Delay (min) | Return (c=1.0) | Wait min (c=1.0) | Return (c=0.3) | paired t p vs 0 (c=1.0) |",
        "|---:|---:|---:|---:|---:|",
    ]
    base_delay_vals = {c: [raw[("delay", 0.0, c, s)]["return"] for s in a.seeds] for c in (1.0, 0.3)}
    for dl in delay_levels:
        r1 = aggregate_per_seed(f"delay_{dl}", [raw[("delay", dl, 1.0, s)] for s in a.seeds])["aggregate"]
        r03 = aggregate_per_seed(f"delay_{dl}", [raw[("delay", dl, 0.3, s)] for s in a.seeds])["aggregate"]
        out_data["delay"][f"{dl:.0f}"] = {"1.0": r1, "0.3": r03}
        p = "—" if dl == 0.0 else f"{paired_tests(base_delay_vals[1.0], r1['return']['values'])['paired_t_p']:.2e}"
        md.append(
            f"| {dl:.0f} | {r1['return']['mean']:.3f} ± {r1['return']['std']:.3f} | "
            f"{r1['total_wait']['mean']:.1f} | {r03['return']['mean']:.3f} ± {r03['return']['std']:.3f} | {p} |"
        )
    md.append("")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, kind, levels, xlabel, title in (
        (axes[0], "noise", noise_levels, "Observation noise SD", "E4a: Sensitivity to crowd observation noise"),
        (axes[1], "delay", delay_levels, "Sensor delay (minutes)", "E4b: Sensitivity to crowd sensor delay"),
    ):
        for comp, col, label in ((1.0, "#1f77b4", "compliance = 1.0"), (0.3, "#ff7f0e", "compliance = 0.3")):
            means = [out_data[kind][f"{v:.2f}" if kind == "noise" else f"{v:.0f}"][f"{comp:.1f}"]["return"]["mean"] for v in levels]
            stds = [out_data[kind][f"{v:.2f}" if kind == "noise" else f"{v:.0f}"][f"{comp:.1f}"]["return"]["std"] for v in levels]
            ax.errorbar(levels, means, yerr=stds, marker="o", capsize=3, lw=2, color=col, label=label)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Mean visitor return")
        ax.set_title(title)
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(a.out_dir / "figures" / "phase2_e4_noise_delay.png", dpi=150)
    plt.close(fig)
    return md, out_data


def _make_unseen_env(shift: str) -> MultiVisitorMuseumEnv:
    cfg = load_env_config()
    if shift == "unseen_routes":
        cfg.tour_group_windows = ((60.0, 180.0), (300.0, 390.0))
        cfg.tour_routes = (
            TourRouteConfig(
                weight=0.50,
                nodes=("grand_hall", "khufu_ships", "grand_hall", "grand_staircase", "galleries_10_12", "tutankhamun_b", "grand_staircase", "grand_hall"),
            ),
            TourRouteConfig(
                weight=0.50,
                nodes=("grand_hall", "grand_staircase", "galleries_1_3", "galleries_4_6", "galleries_10_12", "tutankhamun_a", "grand_staircase", "grand_hall"),
            ),
        )
    elif shift == "unseen_personas":
        vt = copy.deepcopy(cfg.visitor_types)
        new_shares = {"solo": 0.10, "couple": 0.15, "family": 0.45, "elderly": 0.30}
        cfg.visitor_types = {
            k: VisitorTypeConfig(
                name=v.name,
                share=new_shares[k],
                walk_multiplier=v.walk_multiplier,
                fatigue_multiplier=v.fatigue_multiplier,
                p_limited_mobility=v.p_limited_mobility,
                interest_boost=v.interest_boost,
            )
            for k, v in vt.items()
        }
    else:
        raise ValueError(shift)
    return MultiVisitorMuseumEnv(config=cfg)


def _eval_e6_job(job: tuple) -> tuple[tuple[str, str, float, int], dict]:
    shift, method, comp, seed, eval_days, load, ckpt_dir = job
    if method == "shared_dqn":
        pol = SharedDQNPolicy(DoubleDQNAgent.load(ckpt_dir / f"shared_dqn_seed{seed}.pt"))
    elif method == "forecast_orienteering":
        pol = ForecastOrienteeringPolicy()
    else:
        pol = ALL_BASELINES[method]
    res = evaluate_days(
        pol,
        lambda: _make_unseen_env(shift),
        seeds=[seed + 700],
        days_per_seed=eval_days,
        options={"daily_visitors": load, "compliance": comp, "adoption": 0.30},
    )
    return (shift, method, comp, seed), {**res["per_seed"][0], "seed": seed}


def run_e6(a, pool) -> tuple[list[str], dict]:
    ckpt_dir = a.out_dir / "checkpoints"
    shifts = ("unseen_routes", "unseen_personas")
    methods = ("shared_dqn", "forecast_orienteering", "orienteering", "interests_only", "random")
    jobs = [
        (sh, m, comp, s, a.eval_days, a.load, ckpt_dir)
        for sh in shifts
        for comp in (1.0, 0.3)
        for m in methods
        for s in a.seeds
    ]
    raw = dict(pool.map(_eval_e6_job, jobs))

    md = [
        "## E6: generalization to unseen tour-group routes and unseen visitor-type mix",
        "",
        f"{len(a.seeds)} seeds x {a.eval_days} days at {a.load:,}/day (policies trained only on default peak routes & visitor mix).",
        "",
    ]
    out_data: dict = {}
    for sh in shifts:
        for comp in (1.0, 0.3):
            md += [
                f"### {sh} (compliance {comp:.1f})",
                "",
                "| Method | Return | Top-3 (%) | Wait (min) | On time (%) | Wilcoxon p (Holm) vs DQN |",
                "|---|---:|---:|---:|---:|---:|",
            ]
            ref_vals = [raw[(sh, "shared_dqn", comp, s)]["return"] for s in a.seeds]
            others = [m for m in methods if m != "shared_dqn"]
            w_adj = dict(zip(others, holm([
                paired_tests(ref_vals, [raw[(sh, m, comp, s)]["return"] for s in a.seeds])["wilcoxon_p"]
                for m in others
            ])))
            for m in methods:
                agg = aggregate_per_seed(m, [raw[(sh, m, comp, s)] for s in a.seeds])["aggregate"]
                out_data[f"{sh}|{m}|{comp:.1f}"] = agg
                wp = "—" if m == "shared_dqn" else f"{w_adj[m]:.1e}"
                md.append(
                    f"| `{m}` | {agg['return']['mean']:.3f} ± {agg['return']['std']:.3f} | "
                    f"{100*agg['top3_interest_visited']['mean']:.1f} | {agg['total_wait']['mean']:.1f} | "
                    f"{100*agg['on_time_frac']['mean']:.1f} | {wp} |"
                )
            md.append("")
    return md, out_data


def main() -> None:
    a = parse_args()
    (a.out_dir / "figures").mkdir(parents=True, exist_ok=True)
    md = ["# Phase 2 Proposal Experiments (E3, E4, E6)", ""]
    data: dict = {}
    with Pool(a.workers) as pool:
        for key, fn in (("e3", run_e3), ("e4", run_e4), ("e6", run_e6)):
            if a.only in (None, key):
                part, d = fn(a, pool)
                md += part
                data[key] = d
    name = f"phase2_proposal_experiments{'_' + a.only if a.only else ''}"
    (a.out_dir / f"{name}.md").write_text("\n".join(md), encoding="utf-8")
    (a.out_dir / f"{name}.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
