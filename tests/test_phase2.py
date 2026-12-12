"""Tests for Phase 2 (multi-visitor environment, mean-field state, shared learners)."""
import math

import numpy as np
import pytest

from gemrl.agents.dqn import DoubleDQNAgent, DQNConfig
from gemrl.baselines import ALL_BASELINES, RandomPolicy
from gemrl.phase2 import MultiVisitorMuseumEnv
from gemrl.phase2.agents import (
    Phase1Transfer,
    PPOConfig,
    SharedDQNPolicy,
    sample_day_options,
    train_shared_dqn,
    train_shared_ppo,
)
from gemrl.phase2.evaluation import run_day

SMALL = {"daily_visitors": 5000, "adoption": 0.3, "compliance": 1.0}


@pytest.fixture(scope="module")
def env():
    return MultiVisitorMuseumEnv()


def test_reset_shapes_and_mask(env):
    aid, obs, info = env.reset(seed=0, options=SMALL)
    assert obs.shape == (env.obs_dim,) == (5 * env.n + 11,)
    assert obs.dtype == np.float32 and obs.min() >= 0.0 and obs.max() <= 1.0
    assert info["action_mask"].shape == (env.n + 2,)
    assert info["action_mask"][env.n + 1]                     # exit always allowed
    assert env.phase1_obs(obs).shape == (4 * env.n + 8,)
    assert len(env.agents) == round(5000 * (1 - env._ep_cfg.tour_group_share) * 0.3 / env.p2.agent_scale)


def test_full_day_terminates_and_every_agent_finishes(env):
    day = run_day(RandomPolicy(), env, seed=1, options=SMALL)
    assert all(a.done for a in env.agents)
    assert day["n_app_agents"] == len(env.agents)
    assert 0.0 <= day["overcrowded_frac"] <= 1.0
    assert 0.0 <= day["exit_rate"] <= 1.0


def test_decisions_are_chronological(env):
    aid, obs, info = env.reset(seed=2, options=SMALL)
    last = -1.0
    while True:
        a = env.current
        now = a.arrival + a.t
        assert now >= last - 1e-9
        last = now
        out = env.step(int(np.flatnonzero(info["action_mask"])[-1]))   # exit
        if out["day_done"]:
            break
        aid, obs, info = out["next"]


def test_same_seed_same_day(env):
    d1 = run_day(ALL_BASELINES["orienteering"], env, seed=5, options=SMALL)
    d2 = run_day(ALL_BASELINES["orienteering"], env, seed=5, options=SMALL)
    for k in ("return", "total_wait", "overcrowded_frac"):
        assert d1[k] == pytest.approx(d2[k])


def test_app_users_add_to_crowd(env):
    """Sending every app user to Tutankhamun raises its occupancy above the background."""
    env.reset(seed=3, options={"daily_visitors": 9500, "adoption": 0.7, "compliance": 1.0})
    tut = env.g.index_of("tutankhamun_a")
    for t in np.arange(0, 540, 20):
        env._add_interval(tut, t, t + 30)
    with_app = env.occupancy_at(200.0)[tut]
    bg_only = env.occupancy_at(200.0, include_app=False)[tut]
    assert with_app >= bg_only
    assert env._app_headcounts(200.0)[tut] > 0


def test_routed_counts_decay_with_half_life(env):
    env.reset(seed=4, options=SMALL)
    env._routed[:] = 0.0
    env._routed_t = 100.0
    env._routed[3] = 8.0
    r = env._routed_at(100.0 + env.p2.routed_half_life_min)
    assert r[3] == pytest.approx(4.0, rel=1e-6)


def test_background_split_keeps_total_volume(env):
    env.reset(seed=6, options={"daily_visitors": 19000, "adoption": 0.3, "compliance": 1.0})
    tour_expected = 19000 * env._ep_cfg.tour_group_share
    assert env.crowd.total_tour_visitors >= tour_expected            # generator overshoots by < 1 group
    assert env.crowd.total_tour_visitors < tour_expected + 41


def test_full_compliance_follows_every_move(env):
    run_day(ALL_BASELINES["shortest_path"], env, seed=7, options=SMALL)
    assert all(a.n_complied == a.n_hall_moves for a in env.agents)


def test_low_compliance_deviates(env):
    run_day(ALL_BASELINES["shortest_path"], env, seed=8, options={**SMALL, "compliance": 0.2})
    moves = sum(a.n_hall_moves for a in env.agents)
    followed = sum(a.n_complied for a in env.agents)
    assert moves > 0 and followed / moves < 0.6


def test_all_phase1_baselines_run_on_phase2_view(env):
    for name, pol in ALL_BASELINES.items():
        day = run_day(pol, env, seed=9, options=SMALL)
        assert math.isfinite(day["return"]), name


def test_curriculum_unlocks_stages(env):
    rng = np.random.default_rng(0)
    early = {sample_day_options(env, rng, 0.0)["daily_visitors"] for _ in range(50)}
    late = {sample_day_options(env, rng, 0.99)["daily_visitors"] for _ in range(200)}
    assert early == {env.p2.load_stages[0]}
    assert late == set(env.p2.load_stages)


def test_shared_dqn_and_ppo_smoke():
    agent, _ = train_shared_dqn(MultiVisitorMuseumEnv, n_days=2,
                                config=DQNConfig(learning_starts=50, batch_size=16), seed=0)
    assert agent.buffer.size > 50
    ppo, _ = train_shared_ppo(MultiVisitorMuseumEnv, n_days=1, config=PPOConfig(epochs=1), seed=0)
    env = MultiVisitorMuseumEnv()
    for pol in (SharedDQNPolicy(agent), ppo):
        assert math.isfinite(run_day(pol, env, seed=0, options=SMALL)["return"])


def test_phase1_transfer_uses_phase1_slice():
    env = MultiVisitorMuseumEnv()
    p1 = DoubleDQNAgent(env.phase1_obs_dim, env.n_actions, DQNConfig())
    day = run_day(Phase1Transfer(p1, env.phase1_obs_dim), env, seed=0, options=SMALL)
    assert math.isfinite(day["return"])
