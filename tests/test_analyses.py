"""Tests for the forecast baseline, exit categories, capacity scaling and the extra analyses."""
import math

import numpy as np
import pytest

from gemrl.envs.museum_env import MuseumEnv
from gemrl.phase2 import MultiVisitorMuseumEnv
from gemrl.phase2.evaluation import holm, paired_tests, run_day
from gemrl.phase2.forecast_baseline import ForecastOrienteeringPolicy


def test_forecast_orienteering_runs_valid_episodes_in_phase1_env():
    env, pol, rng = MuseumEnv(), ForecastOrienteeringPolicy(), np.random.default_rng(0)
    for seed in range(5):
        obs, info = env.reset(seed=seed)
        done = False
        while not done:
            a = pol.select_action(obs, info, env, rng)
            assert info["action_mask"][a]
            obs, r, te, tr, info = env.step(a)
            done = te or tr
        assert math.isfinite(info["episode"]["return"])


def test_forecast_orienteering_runs_in_phase2():
    day = run_day(ForecastOrienteeringPolicy(), MultiVisitorMuseumEnv(), seed=0,
                  options={"daily_visitors": 5000, "compliance": 1.0})
    assert math.isfinite(day["return"])


def test_forecast_uses_future_crowd_not_snapshot():
    """The forecast policy must query occupancy at future times, not only at env.t."""
    env = MuseumEnv()
    obs, info = env.reset(seed=3)
    seen = []
    orig = env._occupancy
    env._occupancy = lambda t: (seen.append(t), orig(t))[1]
    ForecastOrienteeringPolicy().select_action(obs, info, env, np.random.default_rng(0))
    assert any(t > env.t + 1e-9 for t in seen)


def test_return_split_is_consistent():
    env = MultiVisitorMuseumEnv()
    day = run_day(ForecastOrienteeringPolicy(), env, seed=1, options={"daily_visitors": 9500, "compliance": 0.3})
    assert day["stranded_frac"] == pytest.approx(1.0 - day["exit_rate"])
    rets = np.array([a.ret for a in env.agents])
    ex = np.array([a.exited for a in env.agents])
    recon = ex.mean() * rets[ex].mean() + (~ex).mean() * (rets[~ex].mean() if (~ex).any() else 0.0)
    assert recon == pytest.approx(day["return"])


def test_capacity_scale_lowers_occupancy():
    env = MultiVisitorMuseumEnv()
    env.reset(seed=2, options={"daily_visitors": 19000, "capacity_scale": 1.0})
    occ1 = np.mean([env.occupancy_at(t, include_app=False) for t in range(0, 540, 30)])
    env.reset(seed=2, options={"daily_visitors": 19000, "capacity_scale": 2.0})
    occ2 = np.mean([env.occupancy_at(t, include_app=False) for t in range(0, 540, 30)])
    assert occ2 < occ1


def test_holm_and_paired_tests():
    assert holm([0.01, 0.04, 0.03, 0.2]) == pytest.approx([0.04, 0.09, 0.09, 0.2])
    t = paired_tests([1, 2, 3, 4, 5], [1, 2, 3, 4, 5])
    assert t["paired_t_p"] == 1.0 and t["wilcoxon_p"] == 1.0


# ---------------------------------------------------------------- exit categories and capacity option
def test_three_way_exit_split_partitions_visitors_and_return():
    env = MultiVisitorMuseumEnv()
    day = run_day(ForecastOrienteeringPolicy(), env, seed=4, options={"daily_visitors": 19000, "compliance": 0.3})
    fr = [day[f"{k}_frac"] for k in ("on_time", "early", "late_or_out")]
    assert sum(fr) == pytest.approx(1.0)
    recon = sum(day[f"{k}_frac"] * (day[f"return_{k}"] if day[f"{k}_frac"] > 0 else 0.0)
                for k in ("on_time", "early", "late_or_out"))
    assert recon == pytest.approx(day["return"])
    for a in env.agents:                                  # categories follow the definition
        cat = a.exit_category()
        if cat == "on_time":
            assert a.exited and 0 <= a.minutes_left_at_end < env._ep_cfg.min_viable_visit
        elif cat == "early":
            assert a.exited and a.minutes_left_at_end >= env._ep_cfg.min_viable_visit


def test_empty_category_is_nan_not_zero():
    env = MultiVisitorMuseumEnv()
    env.reset(seed=0, options={"daily_visitors": 5000, "compliance": 1.0})
    while True:                                           # everybody exits immediately -> all "early"
        out = env.step(env.n + 1)
        if out["day_done"]:
            break
    day = out["day"]
    assert day["early_frac"] == pytest.approx(1.0)
    assert math.isnan(day["return_on_time"]) and math.isnan(day["return_late_or_out"])


def test_capacity_multiplier_alias_matches_capacity_scale():
    env = MultiVisitorMuseumEnv()
    env.reset(seed=5, options={"daily_visitors": 9500, "capacity_scale": 2.0})
    a = env.crowd.capacities.copy()
    env.reset(seed=5, options={"daily_visitors": 9500, "capacity_multiplier": 2.0})
    assert np.allclose(a, env.crowd.capacities)
    with pytest.raises(ValueError):
        env.reset(seed=5, options={"capacity_multiplier": 0.0})


# ---------------------------------------------------------------- visit length and tour-surge analysis
def _load_script(name):
    import importlib.util
    from pathlib import Path
    path = Path(__file__).resolve().parents[1] / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_tour_group_replay_matches_simulator():
    """The surge metric replays tour groups from the captured RNG; it must reproduce the simulator exactly."""
    mod = _load_script("budget_and_surge_analysis")
    mod._install_hook()
    try:
        for seed in (0, 1):
            env = MultiVisitorMuseumEnv()
            env.reset(seed=seed, options={"daily_visitors": 19000})       # replay raises on any mismatch
            tour = mod._CAPTURE["tour"]
            assert sum(len(iv) for iv in tour) > 0
            # tour headcount can never exceed total background headcount at any node and time
            for t in range(0, 540, 45):
                for j in range(env.n):
                    if mod._tour_inside(j, float(t)):
                        assert env.crowd.headcounts(float(t))[j] > 0
    finally:
        import gemrl.envs.museum_env as m1
        import gemrl.phase2.multi_env as m2
        m1.generate_crowd_timeline = mod._ORIG_GEN
        m2.generate_crowd_timeline = mod._ORIG_GEN


def test_budget_buckets_cover_the_budget_range():
    mod = _load_script("budget_and_surge_analysis")
    assert mod._bucket(60.0).startswith("short") and mod._bucket(89.9).startswith("short")
    assert mod._bucket(90.0).startswith("medium") and mod._bucket(120.0).startswith("long")
    assert mod._bucket(180.0).startswith("long")
