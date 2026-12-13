import numpy as np

from gemrl.agents.dqn import DoubleDQNAgent, DQNConfig, train_dqn
from gemrl.baselines import ALL_BASELINES
from gemrl.envs.museum_env import MuseumEnv
from gemrl.evaluation import compare_methods, evaluate_policy, format_markdown_table


def test_all_five_baselines_pick_valid_actions_and_finish_episodes():
    env = MuseumEnv()
    rng = np.random.default_rng(0)
    assert set(ALL_BASELINES.keys()) == {
        "random",
        "most_popular",
        "interests_only",
        "shortest_wait",
        "shortest_path",
        "orienteering",
    }
    for name, policy in ALL_BASELINES.items():
        obs, info = env.reset(seed=10)
        done = False
        steps = 0
        while not done:
            act = policy.select_action(obs, info, env, rng)
            assert info["action_mask"][act], f"{name} chose illegal action {act}"
            obs, reward, terminated, truncated, info = env.step(act)
            assert np.isfinite(reward)
            done = terminated or truncated
            steps += 1
            assert steps < 200
        assert "episode" in info


def test_dqn_respects_mask_and_saves_loads(tmp_path):
    env = MuseumEnv()
    obs_dim = int(env.observation_space.shape[0])
    act_dim = int(env.action_space.n)
    agent = DoubleDQNAgent(obs_dim, act_dim, DQNConfig(learning_starts=10, batch_size=8), seed=1)

    obs, info = env.reset(seed=2)
    for _ in range(20):
        act = agent.select_action(obs, info, env, epsilon=0.5)
        assert info["action_mask"][act]
        next_obs, rew, terminated, truncated, next_info = env.step(act)
        agent.buffer.add(obs, act, rew, next_obs, terminated, next_info["action_mask"])
        agent.update()
        if terminated or truncated:
            obs, info = env.reset()
        else:
            obs, info = next_obs, next_info

    ckpt = tmp_path / "dqn_test.pt"
    agent.save(ckpt)
    loaded = DoubleDQNAgent.load(ckpt)
    obs, info = env.reset(seed=3)
    assert agent.select_action(obs, info, env, epsilon=0.0) == loaded.select_action(obs, info, env, epsilon=0.0)


def test_short_train_and_evaluation_pipeline():
    cfg = DQNConfig(learning_starts=64, batch_size=32, buffer_size=500, target_update_freq=50)
    agent, history = train_dqn(MuseumEnv, total_steps=200, config=cfg, seed=0, eval_interval=100, eval_episodes=3)
    assert len(history) == 2

    res_dqn = evaluate_policy(agent, MuseumEnv, seeds=[0, 1], episodes_per_seed=3)
    res_rand = evaluate_policy(ALL_BASELINES["random"], MuseumEnv, seeds=[0, 1], episodes_per_seed=3)
    cmp = compare_methods(
        res_dqn["aggregate"]["return"]["values"],
        res_rand["aggregate"]["return"]["values"],
    )
    assert "welch_p" in cmp and "mannwhitney_p" in cmp
    md = format_markdown_table([res_dqn, res_rand], reference_name="dqn")
    assert "dqn" in md and "random" in md
