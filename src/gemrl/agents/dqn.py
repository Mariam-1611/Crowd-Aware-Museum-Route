"""Masked Double-DQN agent for the Phase 1 GEM routing MDP."""
from __future__ import annotations

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from gemrl.envs.museum_env import MuseumEnv


@dataclass
class DQNConfig:
    gamma: float = 0.96                      # mentor section 9.7: 0.95 - 0.97
    lr: float = 5e-4
    batch_size: int = 64
    buffer_size: int = 50_000
    learning_starts: int = 1_000
    target_update_freq: int = 250
    train_freq: int = 2
    hidden_dims: tuple[int, ...] = (128, 128)
    eps_start: float = 1.0
    eps_end: float = 0.05
    eps_decay_fraction: float = 0.60
    grad_clip: float = 10.0


class QNetwork(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden_dims: tuple[int, ...] = (256, 256)):
        super().__init__()
        layers: list[nn.Module] = []
        in_dim = obs_dim
        for h in hidden_dims:
            layers.append(nn.Linear(in_dim, h))
            layers.append(nn.ReLU())
            in_dim = h
        layers.append(nn.Linear(in_dim, act_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class MaskedReplayBuffer:
    def __init__(self, capacity: int, obs_dim: int, act_dim: int):
        self.capacity = capacity
        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.act = np.zeros(capacity, dtype=np.int64)
        self.rew = np.zeros(capacity, dtype=np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.done = np.zeros(capacity, dtype=np.float32)
        self.next_mask = np.zeros((capacity, act_dim), dtype=bool)
        self.pos = 0
        self.size = 0

    def add(
        self,
        obs: np.ndarray,
        act: int,
        rew: float,
        next_obs: np.ndarray,
        done: bool,
        next_mask: np.ndarray,
    ) -> None:
        idx = self.pos
        self.obs[idx] = obs
        self.act[idx] = act
        self.rew[idx] = rew
        self.next_obs[idx] = next_obs
        self.done[idx] = float(done)
        self.next_mask[idx] = next_mask
        self.pos = (self.pos + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int, rng: np.random.Generator, device: torch.device) -> tuple[torch.Tensor, ...]:
        idxs = rng.integers(0, self.size, size=batch_size)
        return (
            torch.as_tensor(self.obs[idxs], device=device),
            torch.as_tensor(self.act[idxs], device=device),
            torch.as_tensor(self.rew[idxs], device=device),
            torch.as_tensor(self.next_obs[idxs], device=device),
            torch.as_tensor(self.done[idxs], device=device),
            torch.as_tensor(self.next_mask[idxs], device=device),
        )


class DoubleDQNAgent:
    """Action-masked Double-DQN policy."""

    name: str = "dqn"

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        config: DQNConfig | None = None,
        seed: int = 0,
        device: str = "cpu",
    ):
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.cfg = config or DQNConfig()
        self.device = torch.device(device)
        if self.device.type == "cpu":
            torch.set_num_threads(1)
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)

        self.q_net = QNetwork(obs_dim, act_dim, self.cfg.hidden_dims).to(self.device)
        self.target_net = QNetwork(obs_dim, act_dim, self.cfg.hidden_dims).to(self.device)
        self.target_net.load_state_dict(self.q_net.state_dict())
        self.target_net.eval()

        self.optimizer = torch.optim.Adam(self.q_net.parameters(), lr=self.cfg.lr)
        self.buffer = MaskedReplayBuffer(self.cfg.buffer_size, obs_dim, act_dim)
        self.grad_steps = 0

    def select_action(
        self,
        obs: np.ndarray,
        info: dict,
        env: MuseumEnv | None = None,
        rng: np.random.Generator | None = None,
        epsilon: float = 0.0,
    ) -> int:
        mask = info["action_mask"]
        gen = rng if rng is not None else self.rng
        if epsilon > 0.0 and gen.random() < epsilon:
            valid = np.flatnonzero(mask)
            return int(gen.choice(valid))
        with torch.no_grad():
            obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
            q = self.q_net(obs_t).squeeze(0)
            mask_t = torch.as_tensor(mask, dtype=torch.bool, device=self.device)
            q = q.masked_fill(~mask_t, -1e9)
            return int(torch.argmax(q).item())

    def update(self) -> float | None:
        if self.buffer.size < max(self.cfg.learning_starts, self.cfg.batch_size):
            return None
        obs, act, rew, next_obs, done, next_mask = self.buffer.sample(self.cfg.batch_size, self.rng, self.device)
        q_vals = self.q_net(obs).gather(1, act.unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            next_q_online = self.q_net(next_obs).masked_fill(~next_mask, -1e9)
            next_actions = next_q_online.argmax(dim=1, keepdim=True)
            next_q_target = self.target_net(next_obs).gather(1, next_actions).squeeze(1)
            target = rew + self.cfg.gamma * (1.0 - done) * next_q_target

        loss = F.smooth_l1_loss(q_vals, target)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q_net.parameters(), self.cfg.grad_clip)
        self.optimizer.step()

        self.grad_steps += 1
        if self.grad_steps % self.cfg.target_update_freq == 0:
            self.target_net.load_state_dict(self.q_net.state_dict())
        return float(loss.item())

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "obs_dim": self.obs_dim,
                "act_dim": self.act_dim,
                "config": asdict(self.cfg),
                "state_dict": self.q_net.state_dict(),
            },
            path,
        )

    @classmethod
    def load(cls, path: str | Path, device: str = "cpu") -> DoubleDQNAgent:
        ckpt = torch.load(Path(path), map_location=device, weights_only=False)
        cfg_dict = ckpt["config"]
        cfg_dict["hidden_dims"] = tuple(cfg_dict["hidden_dims"])
        agent = cls(ckpt["obs_dim"], ckpt["act_dim"], DQNConfig(**cfg_dict), device=device)
        agent.q_net.load_state_dict(ckpt["state_dict"])
        agent.target_net.load_state_dict(ckpt["state_dict"])
        return agent


def train_dqn(
    env_fn: Callable[[], MuseumEnv],
    total_steps: int = 40_000,
    config: DQNConfig | None = None,
    seed: int = 0,
    eval_interval: int = 2_000,
    eval_episodes: int = 40,
    reset_options: dict | None = None,
) -> tuple[DoubleDQNAgent, list[dict]]:
    """Train a DoubleDQNAgent and record periodic greedy evaluation curves."""
    cfg = config or DQNConfig()
    env = env_fn()
    eval_env = env_fn()
    obs_dim = int(env.observation_space.shape[0])
    act_dim = int(env.action_space.n)
    agent = DoubleDQNAgent(obs_dim, act_dim, cfg, seed=seed)

    decay_steps = max(int(total_steps * cfg.eps_decay_fraction), 1)
    obs, info = env.reset(seed=seed, options=reset_options)
    history: list[dict] = []

    for step in range(1, total_steps + 1):
        frac = min(step / decay_steps, 1.0)
        eps = cfg.eps_start + frac * (cfg.eps_end - cfg.eps_start)
        action = agent.select_action(obs, info, env, epsilon=eps)
        next_obs, reward, terminated, truncated, next_info = env.step(action)
        done = terminated or truncated

        # Bootstrap only when episode didn't naturally terminate
        agent.buffer.add(obs, action, reward, next_obs, terminated, next_info["action_mask"])
        if step % cfg.train_freq == 0:
            agent.update()

        if done:
            obs, info = env.reset(options=reset_options)
        else:
            obs, info = next_obs, next_info

        if step % eval_interval == 0 or step == total_steps:
            metrics = _quick_eval(agent, eval_env, eval_episodes, seed=10_000 + seed * 100, options=reset_options)
            metrics["step"] = step
            metrics["epsilon"] = eps
            history.append(metrics)

    return agent, history


def _quick_eval(
    agent: DoubleDQNAgent,
    env: MuseumEnv,
    n_episodes: int,
    seed: int,
    options: dict | None = None,
) -> dict:
    rets, top3s, halls, waits, exits = [], [], [], [], []
    for i in range(n_episodes):
        obs, info = env.reset(seed=seed + i, options=options)
        done = False
        while not done:
            act = agent.select_action(obs, info, env, epsilon=0.0)
            obs, _, terminated, truncated, info = env.step(act)
            done = terminated or truncated
        ep = info["episode"]
        rets.append(ep["return"])
        top3s.append(ep["top3_interest_visited"])
        halls.append(ep["halls_seen"])
        waits.append(ep["total_wait"])
        exits.append(float(ep["exited"]))
    return {
        "mean_return": float(np.mean(rets)),
        "mean_top3": float(np.mean(top3s)),
        "mean_halls": float(np.mean(halls)),
        "mean_wait": float(np.mean(waits)),
        "exit_rate": float(np.mean(exits)),
    }
