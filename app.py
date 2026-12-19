"""Interactive Streamlit Web App for GEM-RL: Crowd-Aware Museum Route Planning.

Run locally:
    streamlit run app.py

Run in Docker (read-only rootfs, non-root user, writes to /out):
    streamlit run /app/app.py --server.address=0.0.0.0 --server.port=8501 --server.headless=true --browser.gatherUsageStats=false
"""
from __future__ import annotations

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import json
import time
from pathlib import Path

import pandas as pd
import streamlit as st
import torch
import yaml

from gemrl.phase2.evaluation import evaluate_method

torch.set_num_threads(1)

ROOT_DIR = Path(__file__).resolve().parent
P2_DIR = ROOT_DIR / "results_phase2"
FIG_DIR = P2_DIR / "figures"
ANALYSIS_DIR = P2_DIR / "analysis"
GRAPH_PATH = ROOT_DIR / "configs" / "graph.yml"

st.set_page_config(
    page_title="GEM-RL | Crowd-Aware Museum Route",
    page_icon="🏛️",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _get_output_dir() -> Path:
    """Return /out if writable (Docker grading), otherwise a local fallback."""
    docker_out = Path("/out")
    if docker_out.exists() and os.access(docker_out, os.W_OK):
        return docker_out
    local_out = P2_DIR / "web_out"
    local_out.mkdir(parents=True, exist_ok=True)
    return local_out


@st.cache_data
def load_text(path: Path) -> str:
    if path.exists():
        return path.read_text(encoding="utf-8", errors="replace")
    return ""


@st.cache_data
def load_graph_yaml() -> dict:
    if GRAPH_PATH.exists():
        return yaml.safe_load(GRAPH_PATH.read_text(encoding="utf-8"))
    return {}


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.title("🏛️ GEM-RL: Personalized Crowd-Aware Museum Route Planner")
st.caption(
    "Group 13 (g13) · Grand Egyptian Museum (GEM) Multi-Visitor Reinforcement Learning Simulator "
    "· Offline CPU-only inference using pre-trained `shared_dqn` and `shared_ppo` policies."
)

# ---------------------------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------------------------
st.sidebar.header("🎛️ Simulation Controls")
policy = st.sidebar.selectbox(
    "Routing Policy",
    options=[
        "shared_dqn",
        "shared_ppo",
        "phase1_dqn",
        "forecast_orienteering",
        "orienteering",
        "interests_only",
        "shortest_path",
        "most_popular",
        "shortest_wait",
        "random",
    ],
    index=0,
    help="Select the RL agent or baseline heuristic to evaluate.",
)
daily_visitors = st.sidebar.select_slider(
    "Daily Visitors",
    options=[5000, 9500, 14000, 19000],
    value=19000,
    help="Total daily museum attendance (peak capacity = 19,000).",
)
compliance = st.sidebar.slider(
    "Visitor Compliance",
    min_value=0.30,
    max_value=1.00,
    value=1.00,
    step=0.10,
    help="Probability that an app user follows the recommended next hall.",
)
adoption = st.sidebar.slider(
    "App Adoption Rate",
    min_value=0.10,
    max_value=0.50,
    value=0.30,
    step=0.05,
    help="Share of independent visitors using the routing app.",
)
seed = st.sidebar.number_input(
    "Model & Day Seed",
    min_value=0,
    max_value=9,
    value=0,
    step=1,
    help="Selects the trained checkpoint seed (0-9) and day seed.",
)
run_clicked = st.sidebar.button("🚀 Run Simulation", type="primary", use_container_width=True)

st.sidebar.divider()
st.sidebar.markdown(
    "**Output Directory:** `" + str(_get_output_dir()) + "`\n\n"
    "Every simulation run automatically saves a JSON summary to the output directory."
)

# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------
tab_sim, tab_bench, tab_ablation, tab_graph = st.tabs(
    [
        "🚀 Live Simulator",
        "📊 Benchmark Results & Figures",
        "🔬 Ablations & Robustness (E2 / E4)",
        "🗺️ Museum Graph & MDP",
    ]
)

with tab_sim:
    st.subheader("Interactive Multi-Visitor Day Simulation")
    st.markdown(
        "Configure the museum load, visitor compliance, and routing policy in the left sidebar, "
        "then click **Run Simulation** to execute a full-day multi-visitor simulation on CPU."
    )

    if run_clicked:
        with st.spinner(f"Running {policy} for {daily_visitors:,} visitors/day (seed {seed})..."):
            t0 = time.perf_counter()
            opts = {
                "daily_visitors": int(daily_visitors),
                "compliance": float(compliance),
                "adoption": float(adoption),
            }
            res = evaluate_method(policy, [int(seed)], P2_DIR, days_per_seed=1, options=opts)
            elapsed = time.perf_counter() - t0
            st.session_state["last_sim"] = {
                "policy": policy,
                "options": opts,
                "seed": int(seed),
                "elapsed_s": round(elapsed, 2),
                "result": res,
            }

            out_dir = _get_output_dir()
            out_file = out_dir / f"sim_{policy}_{daily_visitors}_c{int(compliance*100)}_s{seed}.json"
            try:
                out_file.write_text(json.dumps(st.session_state["last_sim"], indent=2), encoding="utf-8")
                st.session_state["last_out_file"] = str(out_file)
            except OSError as exc:
                st.warning(f"Could not write output file to {out_file}: {exc}")

    if "last_sim" in st.session_state:
        sim = st.session_state["last_sim"]
        agg = sim["result"]["aggregate"]
        st.success(
            f"Completed **{sim['policy']}** simulation ({sim['options']['daily_visitors']:,} visitors/day, "
            f"compliance={sim['options']['compliance']:.2f}) in **{sim['elapsed_s']}s**."
        )
        if "last_out_file" in st.session_state:
            st.caption(f"Saved summary to `{st.session_state['last_out_file']}`")

        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Mean Visitor Return", f"{agg['return']['mean']:.3f}")
        c2.metric("On-Time Exit (%)", f"{100 * agg['on_time_frac']['mean']:.1f}%")
        c3.metric("Mean Wait (min)", f"{agg['total_wait']['mean']:.1f}")
        c4.metric("Overcrowded Hall-Time", f"{100 * agg['overcrowded_frac']['mean']:.1f}%")
        c5.metric("Top-3 Interest Match", f"{100 * agg['top3_interest_visited']['mean']:.1f}%")

        st.markdown("#### Exit Breakdown")
        exit_df = pd.DataFrame(
            [
                {
                    "Exit Category": "On Time",
                    "Share (%)": round(100 * agg["on_time_frac"]["mean"], 1),
                    "Mean Return": round(agg["return_on_time"]["mean"], 3),
                },
                {
                    "Exit Category": "Early",
                    "Share (%)": round(100 * agg["early_frac"]["mean"], 1),
                    "Mean Return": round(agg["return_early"]["mean"], 3),
                },
                {
                    "Exit Category": "Late or Timed Out",
                    "Share (%)": round(100 * agg["late_or_out_frac"]["mean"], 1),
                    "Mean Return": round(agg["return_late_or_out"]["mean"], 3),
                },
            ]
        )
        col_tbl, col_chart = st.columns([1, 1])
        with col_tbl:
            st.dataframe(exit_df, use_container_width=True, hide_index=True)
        with col_chart:
            st.bar_chart(exit_df.set_index("Exit Category")["Share (%)"])
    else:
        st.info("Click **🚀 Run Simulation** in the sidebar to run a live episode and see metrics.")

with tab_bench:
    st.subheader("Phase 2 Multi-Visitor Benchmark Results (10 Seeds)")
    fig_col1, fig_col2 = st.columns(2)
    with fig_col1:
        p1_fig = FIG_DIR / "phase2_load_scaling.png"
        if p1_fig.exists():
            st.image(str(p1_fig), caption="Load Scaling: 5,000 to 19,000 visitors/day", use_container_width=True)
        p3_fig = FIG_DIR / "shared_dqn_learning_curve.png"
        if p3_fig.exists():
            st.image(str(p3_fig), caption="Shared DQN Learning Curve", use_container_width=True)
    with fig_col2:
        p2_fig = FIG_DIR / "phase2_adoption_compliance.png"
        if p2_fig.exists():
            st.image(str(p2_fig), caption="Adoption & Compliance Sensitivity", use_container_width=True)
        p4_fig = FIG_DIR / "shared_ppo_learning_curve.png"
        if p4_fig.exists():
            st.image(str(p4_fig), caption="Shared PPO Learning Curve", use_container_width=True)

    with st.expander("📄 Full Phase 2 Results Table (phase2_results.md)", expanded=False):
        st.markdown(load_text(P2_DIR / "phase2_results.md"))

with tab_ablation:
    st.subheader("Proposal E2 Ablations & E4 Sensor Robustness")
    prop_md = load_text(P2_DIR / "phase2_proposal_experiments.md")
    if prop_md:
        st.markdown(prop_md)
    else:
        st.info("Proposal experiments summary not found in results_phase2/phase2_proposal_experiments.md.")

with tab_graph:
    st.subheader("Grand Egyptian Museum (GEM) 10-Node Graph")
    g_data = load_graph_yaml()
    if g_data and "nodes" in g_data:
        nodes_rows = []
        for n in g_data["nodes"]:
            dwell = n.get("dwell", {})
            nodes_rows.append(
                {
                    "ID": n["id"],
                    "Name": n["name"],
                    "Kind": n["kind"],
                    "Area (sqm)": n.get("area_sqm") or "—",
                    "Dwell Family": dwell.get("family", "—"),
                    "Mean Dwell (min)": dwell.get("mean", "—"),
                }
            )
        st.dataframe(pd.DataFrame(nodes_rows), use_container_width=True, hide_index=True)

        if "edges" in g_data:
            st.markdown("#### Corridor Walking Times (minutes)")
            edges_df = pd.DataFrame(g_data["edges"], columns=["From", "To", "Walk Time (min)"])
            st.dataframe(edges_df, use_container_width=True, hide_index=True)
