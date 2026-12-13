"""Phase 2 main evaluation: shared policies vs Phase 1 DQN (transfer) vs baselines,
at every load stage (5,000 -> 19,000/day) and at realistic (0.30) and full (1.00) compliance.
10 seeds x 2 simulated days each, paired t-test and Wilcoxon signed-rank (Holm-corrected) vs shared DQN.

    python scripts/phase2_eval.py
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

from gemrl.phase2.config import load_phase2_config
from gemrl.phase2.evaluation import evaluate_method, markdown_table

METHODS = ["shared_dqn", "shared_ppo", "phase1_dqn", "forecast_orienteering", "orienteering",
           "interests_only", "shortest_path", "most_popular", "shortest_wait", "random"]
COLORS = {"forecast_orienteering": "#e377c2", "shared_dqn": "#1f77b4", "shared_ppo": "#17becf",
          "phase1_dqn": "#9467bd", "orienteering": "#d62728", "interests_only": "#bcbd22",
          "shortest_path": "#2ca02c", "most_popular": "#ff7f0e", "shortest_wait": "#8c564b", "random": "#7f7f7f"}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    p.add_argument("--days", type=int, default=2)
    p.add_argument("--compliance", type=float, nargs="+", default=[0.30, 1.00])
    p.add_argument("--methods", nargs="+", default=METHODS)
    p.add_argument("--workers", type=int, default=os.cpu_count() or 2)
    p.add_argument("--out-dir", type=Path, default=Path("results_phase2"))
    return p.parse_args()


def _job(j):
    name, load, comp, seeds, days, out_dir, adoption = j
    r = evaluate_method(name, seeds, out_dir, days, {"daily_visitors": load, "compliance": comp, "adoption": adoption})
    return (name, load, comp), r


def main():
    a = parse_args()
    p2 = load_phase2_config()
    loads = list(p2.load_stages)
    methods = [m for m in a.methods if m in METHODS]
    jobs = [(m, L, c, a.seeds, a.days, a.out_dir, p2.adoption) for c in a.compliance for L in loads for m in methods]
    with Pool(a.workers) as pool:
        res = dict(pool.map(_job, jobs))

    md = ["# Phase 2 Results: multi-visitor routing", "",
          f"- **Seeds:** {len(a.seeds)} per method (one trained policy per seed) x {a.days} simulated days each",
          f"- **Scenario:** peak_season · **adoption:** {p2.adoption:.0%} of independent visitors use the app · "
          f"1 simulated app agent = {p2.agent_scale} real users",
          "- **Visitor return / top-3 / wait / exit** are averaged over app users; **overcrowded hall-time** is the share of "
          f"(hall, 5-min) samples with occupancy >= {p2.overcrowded_threshold:.2f} over the whole day (all visitors).",
          "- p-values: paired t-test and Wilcoxon signed-rank on per-seed mean visitor return vs "
          "`shared_dqn` (every method runs on the same simulated days), **Holm-corrected** across the rows of each table.",
          "- **On time / early / late or out** show how visits ended (share of visitors / their mean return); see docs/07_robustness_analyses.md.",
          "- `forecast_orienteering` plans with an oracle forecast of the background crowd.", ""]
    for c in a.compliance:
        for L in loads:
            md += [f"## Compliance {c:.2f} · {L:,} visitors/day", "",
                   markdown_table([res[(m, L, c)] for m in methods], reference="shared_dqn"), ""]
    a.out_dir.mkdir(parents=True, exist_ok=True)
    (a.out_dir / "phase2_results.md").write_text("\n".join(md), encoding="utf-8")
    (a.out_dir / "phase2_metrics.json").write_text(json.dumps(
        {f"{m}|{L}|{c}": r for (m, L, c), r in res.items()}, indent=2), encoding="utf-8")

    panels = [("return", 1.0, "Mean visitor return"), ("total_wait", 1.0, "Mean wait per app user (min)"),
              ("top3_interest_visited", 100.0, "Top-3 interest halls visited (%)"),
              ("overcrowded_frac", 100.0, "Overcrowded hall-time (%)")]
    fig, axes = plt.subplots(len(a.compliance), 4, figsize=(18, 4.2 * len(a.compliance)), squeeze=False)
    for ri, c in enumerate(a.compliance):
        for ci, (k, s, title) in enumerate(panels):
            ax = axes[ri, ci]
            for m in methods:
                mean = np.array([s * res[(m, L, c)]["aggregate"][k]["mean"] for L in loads])
                std = np.array([s * res[(m, L, c)]["aggregate"][k]["std"] for L in loads])
                ax.errorbar(loads, mean, yerr=std, marker="o", capsize=3, color=COLORS[m], label=m,
                            lw=2.2 if m == "shared_dqn" else 1.3)
            ax.set_title(f"{title}\ncompliance {c:.2f}")
            ax.set_xlabel("Visitors per day")
            ax.grid(alpha=0.3)
    axes[0, 0].legend(fontsize=8)
    fig.tight_layout()
    (a.out_dir / "figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out_dir / "figures" / "phase2_load_scaling.png", dpi=150)
    print((a.out_dir / "phase2_results.md").read_text())


if __name__ == "__main__":
    main()
