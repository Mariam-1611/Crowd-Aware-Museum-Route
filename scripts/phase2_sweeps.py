"""Phase 2 sweeps.

E5b  Adoption x compliance at 19,000/day (mentor sections 6 and 12): how app-user benefit and
     museum-wide crowding change as more visitors use the app and follow it.
E8   Seasonal / schedule scenarios (mentor section 8): peak_season, low_season, ramadan,
     extended_hours, with daily volume scaled to the 19,000/day peak.
E9   Discount-factor sensitivity (mentor section 9.7): gamma 0.95 / 0.96 / 0.97.
E10  Capacity sensitivity: every hall capacity x1.0 / x1.5 / x2.0,
     policies not retrained, 10 seeds, paired Wilcoxon (Holm) vs shared DQN.

    python scripts/phase2_sweeps.py            # all three
    python scripts/phase2_sweeps.py --only e5b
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

from gemrl.config import load_env_config
from gemrl.phase2.evaluation import holm, paired_tests
from gemrl.phase2.evaluation import evaluate_method

ADOPTION = [0.10, 0.30, 0.50, 0.70]
COMPLIANCE = [0.20, 0.30, 0.50, 1.00]
E5B_METHODS = ["shared_dqn", "phase1_dqn", "forecast_orienteering", "orienteering"]
SCEN_METHODS = ["shared_dqn", "shared_ppo", "phase1_dqn", "forecast_orienteering", "orienteering", "most_popular", "random"]
GAMMAS = {"shared_dqn_g095": 0.95, "shared_dqn": 0.96, "shared_dqn_g097": 0.97}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--only", choices=["e5b", "e8", "e9", "e10"], default=None)
    p.add_argument("--seeds", type=int, nargs="+", default=list(range(5)))
    p.add_argument("--gamma-seeds", type=int, nargs="+", default=list(range(4)))
    p.add_argument("--capacity-seeds", type=int, nargs="+", default=list(range(10)))
    p.add_argument("--load", type=int, default=19000)
    p.add_argument("--workers", type=int, default=os.cpu_count() or 2)
    p.add_argument("--out-dir", type=Path, default=Path("results_phase2"))
    return p.parse_args()


def _job(j):
    key, name, seeds, out_dir, opts = j
    return key, evaluate_method(name, seeds, out_dir, 1, opts, eval_seed_offset=300)


def _fmt(r, k="return", s=1.0, d=3):
    a = r["aggregate"][k]
    return f"{s * a['mean']:.{d}f} ± {s * a['std']:.{d}f}"


def e5b(a, pool):
    jobs = [((m, ad, c), m, a.seeds, a.out_dir, {"daily_visitors": a.load, "adoption": ad, "compliance": c})
            for m in E5B_METHODS for ad in ADOPTION for c in COMPLIANCE]
    res = dict(pool.map(_job, jobs))
    md = [f"## E5b: adoption x compliance at {a.load:,} visitors/day", "",
          f"{len(a.seeds)} seeds x 1 day. Cells: mean app-user return (overcrowded hall-time %).", ""]
    for m in E5B_METHODS:
        md += [f"**{m}**", "", "| adoption \\ compliance | " + " | ".join(f"{c:.2f}" for c in COMPLIANCE) + " |",
               "|---|" + "---:|" * len(COMPLIANCE)]
        for ad in ADOPTION:
            md.append(f"| {ad:.0%} | " + " | ".join(
                f"{res[(m, ad, c)]['aggregate']['return']['mean']:.3f} "
                f"({100 * res[(m, ad, c)]['aggregate']['overcrowded_frac']['mean']:.1f}%)" for c in COMPLIANCE) + " |")
        md.append("")
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.3))
    cmap = plt.get_cmap("viridis")
    for i, c in enumerate(COMPLIANCE):
        col = cmap(i / (len(COMPLIANCE) - 1))
        for m, ls in zip(E5B_METHODS, ("-", "--", "-.", ":")):
            y = [res[(m, ad, c)]["aggregate"]["return"]["mean"] for ad in ADOPTION]
            axes[0].plot(ADOPTION, y, ls, marker="o", color=col, label=f"{m}, c={c:.2f}" if m == "shared_dqn" or i == 0 else None)
    axes[0].set_title("App-user return vs adoption\n(solid = shared DQN, dashed = Phase 1 DQN,\ndash-dot = forecast orienteering, dotted = orienteering)")
    axes[0].set_xlabel("Adoption (share of independent visitors using the app)")
    axes[0].legend(fontsize=7)
    for ax, m in zip(axes[1:], ("shared_dqn", "phase1_dqn")):
        grid = np.array([[100 * res[(m, ad, c)]["aggregate"]["overcrowded_frac"]["mean"] for c in COMPLIANCE] for ad in ADOPTION])
        im = ax.imshow(grid, origin="lower", cmap="Reds", aspect="auto")
        ax.set_xticks(range(len(COMPLIANCE)), [f"{c:.2f}" for c in COMPLIANCE])
        ax.set_yticks(range(len(ADOPTION)), [f"{x:.0%}" for x in ADOPTION])
        ax.set_xlabel("Compliance")
        ax.set_ylabel("Adoption")
        ax.set_title(f"Overcrowded hall-time (%) — {m}")
        for yi in range(len(ADOPTION)):
            for xi in range(len(COMPLIANCE)):
                ax.text(xi, yi, f"{grid[yi, xi]:.1f}", ha="center", va="center", fontsize=8)
        fig.colorbar(im, ax=ax)
    for ax in axes:
        ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(a.out_dir / "figures" / "phase2_adoption_compliance.png", dpi=150)
    return md, {f"{m}|{ad}|{c}": r for (m, ad, c), r in res.items()}


def e8(a, pool):
    cfg = load_env_config()
    peak = cfg.scenarios["peak_season"].daily_visitors
    scen = {n: int(round(a.load * s.daily_visitors / peak)) for n, s in cfg.scenarios.items()}
    jobs = [((m, n), m, a.seeds, a.out_dir, {"scenario": n, "daily_visitors": v, "compliance": 1.0})
            for n, v in scen.items() for m in SCEN_METHODS]
    jobs += [((m, n, 0.3), m, a.seeds, a.out_dir, {"scenario": n, "daily_visitors": v, "compliance": 0.3})
             for n, v in scen.items() for m in SCEN_METHODS]
    res = dict(pool.map(_job, jobs))
    md = ["## E8: seasonal / schedule scenarios", "",
          "Policies were trained on peak_season only; other scenarios test generalisation. "
          f"Daily volume scaled from {a.load:,}/day in proportion to configs/crowd.yml. Cells: mean app-user return.", "",
          "| Scenario | visitors/day | " + " | ".join(f"{m} (c=1.0)" for m in SCEN_METHODS) + " | shared_dqn (c=0.3) | orienteering (c=0.3) |",
          "|---|---:|" + "---:|" * (len(SCEN_METHODS) + 2)]
    for n, v in scen.items():
        md.append(f"| {n} | {v:,} | " + " | ".join(_fmt(res[(m, n)]) for m in SCEN_METHODS) +
                  f" | {_fmt(res[('shared_dqn', n, 0.3)])} | {_fmt(res[('orienteering', n, 0.3)])} |")
    md.append("")
    fig, ax = plt.subplots(figsize=(10, 4.2))
    x = np.arange(len(scen))
    w = 0.8 / len(SCEN_METHODS)
    for i, m in enumerate(SCEN_METHODS):
        ax.bar(x + i * w, [res[(m, n)]["aggregate"]["return"]["mean"] for n in scen], w,
               yerr=[res[(m, n)]["aggregate"]["return"]["std"] for n in scen], capsize=2, label=m)
    ax.set_xticks(x + 0.4 - w / 2, list(scen))
    ax.set_ylabel("Mean app-user return (compliance 1.0)")
    ax.set_title("Scenario generalisation (trained on peak_season)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(a.out_dir / "figures" / "phase2_scenarios.png", dpi=150)
    return md, {"|".join(map(str, k)): r for k, r in res.items()}


def e9(a, pool):
    jobs = [((m, c), m, a.gamma_seeds, a.out_dir, {"daily_visitors": a.load, "compliance": c})
            for m in GAMMAS for c in (0.3, 1.0)]
    res = dict(pool.map(_job, jobs))
    md = ["## E9: discount factor sensitivity", "",
          f"{len(a.gamma_seeds)} training seeds per gamma, evaluated at {a.load:,}/day on the same days. p-value: paired t-test vs gamma = 0.96.", "",
          "| gamma | return (c=1.0) | top-3 % (c=1.0) | wait (c=1.0) | return (c=0.3) | paired t p vs 0.96 (c=1.0) |",
          "|---:|---:|---:|---:|---:|---:|"]
    for m, g in GAMMAS.items():
        p = "—" if m == "shared_dqn" else f"{paired_tests(res[('shared_dqn', 1.0)]['aggregate']['return']['values'], res[(m, 1.0)]['aggregate']['return']['values'])['paired_t_p']:.2e}"
        md.append(f"| {g:.2f} | {_fmt(res[(m, 1.0)])} | {_fmt(res[(m, 1.0)], 'top3_interest_visited', 100, 1)} | "
                  f"{_fmt(res[(m, 1.0)], 'total_wait', 1, 1)} | {_fmt(res[(m, 0.3)])} | {p} |")
    md.append("")
    return md, {f"{m}|{c}": r for (m, c), r in res.items()}


CAP_METHODS = ["shared_dqn", "shared_ppo", "phase1_dqn", "forecast_orienteering", "orienteering"]
CAP_MULTIPLIERS = (1.0, 1.5, 2.0)


def e10(a, pool):
    jobs = [((m, x, c), m, a.capacity_seeds, a.out_dir,
             {"daily_visitors": a.load, "compliance": c, "capacity_multiplier": x})
            for c in (1.0, 0.3) for x in CAP_MULTIPLIERS for m in CAP_METHODS]
    res = dict(pool.map(_job, jobs))
    md = ["## E10: hall-capacity sensitivity", "",
          f"{len(a.capacity_seeds)} seeds x 1 day at {a.load:,} visitors/day. Every Phase 1 hall capacity is multiplied "
          "by the factor; policies are **not retrained**. Cells: mean app-user return; overcrowded hall-time for shared DQN. "
          "Wilcoxon p: paired vs shared DQN, Holm-corrected within each row.", "",
          "| Compliance | Capacity | Overcrowded (%) | " + " | ".join(CAP_METHODS) + " | Wilcoxon p (Holm), worst of the 4 |",
          "|---:|---:|---:|" + "---:|" * len(CAP_METHODS) + "---:|"]
    for c in (1.0, 0.3):
        for x in CAP_MULTIPLIERS:
            ref = res[("shared_dqn", x, c)]["aggregate"]["return"]["values"]
            others = [m for m in CAP_METHODS if m != "shared_dqn"]
            adj = holm([paired_tests(ref, res[(m, x, c)]["aggregate"]["return"]["values"])["wilcoxon_p"] for m in others])
            md.append(f"| {c:.2f} | {x:.1f}x | {100 * res[('shared_dqn', x, c)]['aggregate']['overcrowded_frac']['mean']:.1f} | "
                      + " | ".join(_fmt(res[(m, x, c)]) for m in CAP_METHODS) + f" | {max(adj):.1e} |")
    md.append("")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
    for ax, c in zip(axes, (1.0, 0.3)):
        for m in CAP_METHODS:
            ax.errorbar(CAP_MULTIPLIERS, [res[(m, x, c)]["aggregate"]["return"]["mean"] for x in CAP_MULTIPLIERS],
                        yerr=[res[(m, x, c)]["aggregate"]["return"]["std"] for x in CAP_MULTIPLIERS],
                        marker="o", capsize=3, label=m, lw=2.2 if m == "shared_dqn" else 1.3)
        ax.set_xticks(CAP_MULTIPLIERS)
        ax.set_xlabel("Hall capacity multiplier")
        ax.set_ylabel("Mean app-user return")
        ax.set_title(f"Capacity sensitivity, {a.load:,}/day, compliance {c:.2f}")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(a.out_dir / "figures" / "phase2_capacity_sensitivity.png", dpi=150)
    return md, {f"{m}|{x}|{c}": r for (m, x, c), r in res.items()}


def main():
    a = parse_args()
    (a.out_dir / "figures").mkdir(parents=True, exist_ok=True)
    md, data = ["# Phase 2 Sweeps", ""], {}
    with Pool(a.workers) as pool:
        for key, fn in (("e5b", e5b), ("e8", e8), ("e9", e9), ("e10", e10)):
            if a.only in (None, key):
                part, d = fn(a, pool)
                md += part
                data[key] = d
    name = f"phase2_sweeps{'_' + a.only if a.only else ''}"
    (a.out_dir / f"{name}.md").write_text("\n".join(md), encoding="utf-8")
    (a.out_dir / f"{name}.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
