import numpy as np

from gemrl.config import VISITOR_TYPES, load_env_config
from gemrl.envs.museum_env import MuseumEnv


def test_reset_returns_valid_observation():
    env = MuseumEnv()
    obs, info = env.reset(seed=0)
    assert obs.shape == (4 * env.n + 8,)
    assert obs.shape == env.observation_space.shape
    assert np.isfinite(obs).all()
    assert env.observation_space.contains(obs)
    assert info["action_mask"].shape == (env.action_space.n,)
    assert info["visitor_type"] in VISITOR_TYPES
    assert np.isclose(obs[-len(VISITOR_TYPES):].sum(), 1.0)


def test_episode_always_ends():
    env = MuseumEnv()
    for seed in range(20):
        env.reset(seed=seed)
        env.action_space.seed(seed)
        for _ in range(1000):
            _, _, terminated, truncated, _ = env.step(env.action_space.sample())
            if terminated or truncated:
                break
        else:
            raise AssertionError(f"episode with seed {seed} did not end in 1000 steps")


def test_same_seed_gives_same_rewards():
    actions = [1, 2, 3, 4, 0, 5, 1, 2]
    results = []
    for _ in range(2):
        env = MuseumEnv()
        env.reset(seed=42)
        rewards = []
        for a in actions:
            _, r, terminated, truncated, _ = env.step(a)
            rewards.append(r)
            if terminated or truncated:
                break
        results.append(rewards)
    assert results[0] == results[1]


def test_from_the_grand_hall_only_the_staircase_khufu_and_childrens_museum_are_reachable():
    env = MuseumEnv()
    _, info = env.reset(seed=1)
    mask = info["action_mask"]
    allowed = {env.g.ids[j] for j in range(env.n) if mask[j]}
    assert allowed == {"grand_staircase", "khufu_ships", "childrens_museum"}
    assert mask[env.rest_action] and mask[env.exit_action]


def test_tutankhamun_cannot_be_reached_without_the_staircase():
    env = MuseumEnv()
    _, info = env.reset(seed=2)
    assert not info["action_mask"][env.g.index_of("tutankhamun_a")]


def test_a_full_tour_and_graceful_exit():
    env = MuseumEnv()
    env.reset(seed=3)
    env.budget = 400.0                         # plenty of time for this check
    path = ["grand_staircase", "galleries_7_9", "tutankhamun_a"]
    for node in path:
        _, r, terminated, truncated, _ = env.step(env.g.index_of(node))
        assert np.isfinite(r) and not terminated
    _, r, terminated, truncated, info = env.step(env.exit_action)
    assert terminated
    summary = info["episode"]
    assert summary["exited"] and summary["halls_seen"] == 2
    assert 0.0 <= summary["top3_interest_visited"] <= 1.0


def test_rest_reduces_fatigue():
    env = MuseumEnv()
    env.reset(seed=4)
    env.budget = 400.0
    env.step(env.g.index_of("khufu_ships"))    # long outdoor walk makes the visitor tired
    tired = env.fatigue
    assert tired > 0
    env.step(env.rest_action)
    assert env.fatigue < tired


def test_illegal_action_is_penalised_and_costs_time():
    env = MuseumEnv()
    env.reset(seed=5)
    t_before = env.t
    _, r, _, _, _ = env.step(env.g.index_of("tutankhamun_b"))   # not reachable from the hall
    assert r < 0 and env.t > t_before


def test_observations_stay_inside_the_space_and_rewards_are_finite():
    env = MuseumEnv()
    for seed in range(30):
        obs, info = env.reset(seed=seed)
        done = False
        while not done:
            valid = np.flatnonzero(info["action_mask"])
            obs, r, terminated, truncated, info = env.step(int(np.random.default_rng(seed).choice(valid)))
            assert env.observation_space.contains(obs) and np.isfinite(r)
            done = terminated or truncated


def test_tour_groups_create_morning_surge_and_midday_lull():
    env = MuseumEnv()
    env.reset(seed=6)
    env._node_noise[:] = 0.0
    assert env.crowd.n_tour_groups > 0
    assert env.crowd.total_tour_visitors > 0

    tut = env.g.index_of("tutankhamun_a")
    env.arrival = 0.0
    early = env._wait_minutes(tut, env._occupancy(15.0)[tut])
    morning_wave = env._wait_minutes(tut, env._occupancy(115.0)[tut])
    lull = env._wait_minutes(tut, env._occupancy(225.0)[tut])
    assert morning_wave > early
    assert morning_wave > lull


def test_low_compliance_causes_deviations_while_staying_valid():
    env = MuseumEnv()
    deviations = 0
    for seed in range(25):
        _, info = env.reset(seed=seed, options={"compliance": 0.0})
        valid_halls = [j for j in range(env.n) if info["action_mask"][j]]
        chosen = valid_halls[0]
        _, _, _, _, step_info = env.step(chosen)
        if not step_info["complied"]:
            deviations += 1
            assert step_info["executed_action"] in valid_halls
            assert step_info["executed_action"] != chosen
    assert deviations == 25


def test_scenario_override_switches_opening_window_and_heat():
    cfg = load_env_config(scenario="ramadan")
    assert cfg.opening_window == 420.0
    env = MuseumEnv()
    _, info = env.reset(seed=7, options={"scenario": "low_season"})
    assert info["scenario"] == "low_season"
    assert env._ep_cfg.outdoor_fatigue_factor > 2.0
