import numpy as np
from gemrl.envs.museum_env import MuseumEnv


def test_reset_returns_valid_observation():
    env = MuseumEnv()
    obs, info = env.reset(seed=0)
    assert obs.shape == env.observation_space.shape
    assert np.isfinite(obs).all()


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