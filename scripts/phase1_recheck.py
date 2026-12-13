"""Re-evaluate the Phase 1 setting (one visitor, MuseumEnv unchanged) with
  * the 6th baseline (forecast-aware orienteering),
  * the 3-way return split (exited on time / exited early / late or ran out of time),
  * paired tests (paired t, Wilcoxon) with Holm correction.

Same protocol as scripts/eval_baselines.py: DQN trained with seed s is evaluated on
episode seeds (s+100)*1000 + i, and every baseline runs on exactly the same episodes.
Uses the Phase 1 DQN checkpoints retrained with the unchanged Phase 1 script into
results_phase2/phase1_reference/checkpoints (Phase 1's own results/ folder is not touched).

    python scripts/phase1_recheck.py
"""
from __future__ import annotations

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import json
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from gemrl.agents.dqn import DoubleDQNAgent
from gemrl.baselines import ALL_BASELINES
from gemrl.envs.museum_env import MuseumEnv
from gemrl.phase2.evaluation import holm, paired_tests
from gemrl.phase2.forecast_baseline import ForecastOrienteeringPolicy

METHODS = ["dqn", "forecast_orienteering", "orienteering", "interests_only", "shortest_path", "most_popular", "shortest_wait", "random"]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    p.add_argument("--episodes", type=int, default=50)
    p.add_argument("--compliance", type=float, nargs="+", default=[1.0, 0.3])
    p.add_argument("--ckpt-dir", type=Path, default=Path("results_phase2/phase1_reference/checkpoints"))
    p.add_argument("--out-dir", type=Path, default=Path("results_phase2/analysis"))
    p.add_argument("--workers", type=int, default=os.cpu_count() or 2)
    return p.parse_args()


def _policy(name, seed, ckpt_dir):
    if name == "dqn":
        return DoubleDQNAgent.load(ckpt_dir / f"dqn_seed{seed}.pt")
    if name == "forecast_orienteering":
        return ForecastOrienteeringPolicy()
    return ALL_BASELINES[name]


def _job(j):
    name, seed, episodes, comp, ckpt_dir = j
    pol = _policy(name, seed, ckpt_dir)
    env = MuseumEnv()
    rng = np.random.default_rng(seed + 100)
    rets, exited, top3, wait, ms, cats = [], [], [], [], [], []
    mv = env.cfg.min_viable_visit
    for i in range(episodes):
        obs, info = env.reset(seed=(seed + 100) * 1000 + i, options={"compliance": comp})
        done = False
        while not done:
            t0 = time.perf_counter()
            a = pol.select_action(obs, info, env, rng)
            ms.append((time.perf_counter() - t0) * 1000)
            obs, _, te, tr, info = env.step(a)
            done = te or tr
        ep = info["episode"]
        rets.append(ep["return"]); exited.append(ep["exited"])
        left = ep["budget"] - ep["visit_minutes"]
        cats.append("late_or_out" if (not ep["exited"] or left < 0) else ("on_time" if left < mv else "early"))
        top3.append(ep["top3_interest_visited"]); wait.append(ep["total_wait"])
    rets, exited, cats = np.array(rets), np.array(exited, dtype=bool), np.array(cats)
    split = {}
    for k in ("on_time", "early", "late_or_out"):
        m = cats == k
        split[f"{k}_frac"] = float(m.mean())
        split[f"return_{k}"] = float(rets[m].mean()) if m.any() else float("nan")
    return (name, comp, seed), {
        **split,
        "return": float(rets.mean()),
        "return_if_exited": float(rets[exited].mean()) if exited.any() else float("nan"),
        "stranded_frac": float((~exited).mean()),
        "top3": float(np.mean(top3)), "wait": float(np.mean(wait)), "ms": float(np.mean(ms)),
    }


def main():
    a = parse_args()
    jobs = [(m, s, a.episodes, c, a.ckpt_dir) for c in a.compliance for m in METHODS for s in a.seeds]
    with Pool(a.workers) as pool:
        res = dict(pool.map(_job, jobs))
    md = ["# Phase 1 setting with a forecast-aware baseline and paired tests", "",
          f"One visitor per episode (unchanged Phase 1 `MuseumEnv`), peak season, {len(a.seeds)} seeds x {a.episodes} episodes. "
          "Every method runs on exactly the same episodes, so the tests are **paired** "
          "(paired t-test and Wilcoxon signed-rank on per-seed means vs DQN), **Holm-corrected** across each table.", ""]
    data = {}
    for c in a.compliance:
        md += [f"## Compliance {c:.2f}", "",
               "| Method | Return | On time: % / return | Early: % / return | Late or out: % / return | Top-3 (%) | Wait (min) | ms/rec | paired t p (Holm) | Wilcoxon p (Holm) |",
               "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        per = {m: [res[(m, c, s)] for s in a.seeds] for m in METHODS}
        ref = [x["return"] for x in per["dqn"]]
        others = [m for m in METHODS if m != "dqn"]
        tests = {m: paired_tests(ref, [x["return"] for x in per[m]]) for m in others}
        t_adj = dict(zip(others, holm([tests[m]["paired_t_p"] for m in others])))
        w_adj = dict(zip(others, holm([tests[m]["wilcoxon_p"] for m in others])))
        for m in METHODS:
            def ms(k, s=1.0, d=3):
                v = np.array([x[k] for x in per[m]], dtype=float); v = v[np.isfinite(v)]
                return f"{s * v.mean():.{d}f} ± {s * v.std(ddof=1):.{d}f}"
            def cat(k):
                r = np.array([x[f"return_{k}"] for x in per[m]], dtype=float)
                return f"{100 * np.mean([x[f'{k}_frac'] for x in per[m]]):.1f} / {np.nanmean(r) if np.isfinite(r).any() else float('nan'):.3f}"
            tp = "—" if m == "dqn" else f"{t_adj[m]:.1e}"
            wp = "—" if m == "dqn" else f"{w_adj[m]:.1e}"
            md.append(f"| {m} | {ms('return')} | {cat('on_time')} | {cat('early')} | {cat('late_or_out')} | {ms('top3', 100, 1)} | "
                      f"{ms('wait', 1, 1)} | {np.mean([x['ms'] for x in per[m]]):.2f} | {tp} | {wp} |")
        md.append("")
        data[str(c)] = {"per_seed": per, "tests_vs_dqn": tests, "holm_t": t_adj, "holm_w": w_adj}
    a.out_dir.mkdir(parents=True, exist_ok=True)
    (a.out_dir / "phase1_revisited.md").write_text("\n".join(md), encoding="utf-8")
    (a.out_dir / "phase1_revisited.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
