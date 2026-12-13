"""Phase 2 learners: one policy shared by every app user (parameter sharing).

* Shared Double-DQN: reuses the Phase 1 `DoubleDQNAgent` class unchanged, only the
  data collection is new (transitions are stitched per visitor across a busy day).
* Shared masked PPO: actor-critic comparison / fallback (mentor section 9).
* Phase1Transfer: the Phase 1 single-visitor DQN applied to everybody, using only the
  Phase 1 part of the observation. This is the "naive" Phase 2 baseline that ignores
  the mean-field signal and shows the herding problem.
"""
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

from gemrl.agents.dqn import DoubleDQNAgent, DQNConfig
from gemrl.phase2.multi_env import MultiVisitorMuseumEnv


# ---------------------------------------------------------------- curriculum
def sample_day_options(
    env: MultiVisitorMuseumEnv,
    rng: np.random.Generator,
    progress: float,
    scenario: str | None = None,
) -> dict:
    """Load curriculum 5,000 -> 19,000/day (mentor section 10): the highest unlocked stage
    grows with training progress; already-unlocked stages keep being sampled so the
    policy does not forget low-load behaviour. Adoption and compliance are randomised."""
    stages = env.p2.load_stages
    unlocked = min(len(stages) - 1, int(progress * len(stages) * 1.25))
    opts = {
        "daily_visitors": int(stages[int(rng.integers(0, unlocked + 1))]),
        "adoption": float(rng.uniform(*env.p2.adoption_train_range)),
        "compliance": float(rng.uniform(*env.p2.compliance_train_range)),
    }
    if scenario:
        opts["scenario"] = scenario
    return opts


# ---------------------------------------------------------------- policies
class Phase1Transfer:
    """Phase 1 DQN checkpoint used as-is in the multi-visitor museum."""

    name = "phase1_dqn"

    def __init__(self, agent: DoubleDQNAgent, phase1_obs_dim: int):
        self.agent = agent
        self.d = phase1_obs_dim

    def select_action(self, obs, info, env=None, rng=None, epsilon: float = 0.0) -> int:
        return self.agent.select_action(obs[: self.d], info, env, epsilon=epsilon)


ABLATION_MODES = ("full", "no_routed", "no_crowd", "no_personalization")


def make_obs_mask(n_nodes: int, mode: str) -> np.ndarray:
    """Binary mask over the 5n + 11 Phase 2 observation vector for E2 ablations."""
    mask = np.ones(5 * n_nodes + 11, dtype=np.float32)
    if mode == "full":
        return mask
    if mode == "no_routed":
        mask[4 * n_nodes + 8: 5 * n_nodes + 8] = 0.0
        return mask
    if mode == "no_crowd":
        mask[3 * n_nodes: 4 * n_nodes] = 0.0
        mask[4 * n_nodes + 8: 5 * n_nodes + 8] = 0.0
        return mask
    if mode == "no_personalization":
        mask[2 * n_nodes: 3 * n_nodes] = 0.0
        return mask
    raise ValueError(f"Unknown ablation mode {mode!r}; expected one of {ABLATION_MODES}")


class SharedDQNPolicy:
    name = "shared_dqn"

    def __init__(self, agent: DoubleDQNAgent, obs_mask: np.ndarray | None = None, name: str = "shared_dqn"):
        self.agent = agent
        self.obs_mask = obs_mask
        self.name = name

    def select_action(self, obs, info, env=None, rng=None, epsilon: float = 0.0) -> int:
        x = obs * self.obs_mask if self.obs_mask is not None else obs
        return self.agent.select_action(x, info, env, epsilon=epsilon)


# ---------------------------------------------------------------- shared DQN
def train_shared_dqn(
    env_fn: Callable[[], MultiVisitorMuseumEnv],
    n_days: int = 60,
    config: DQNConfig | None = None,
    seed: int = 0,
    eval_every_days: int = 5,
    eval_fn: Callable | None = None,
    scenario: str | None = None,
    log: Callable[[str], None] | None = None,
    obs_mask: np.ndarray | None = None,
    policy_name: str = "shared_dqn",
) -> tuple[DoubleDQNAgent, list[dict]]:
    cfg = config or DQNConfig()
    env = env_fn()
    agent = DoubleDQNAgent(env.obs_dim, env.n_actions, cfg, seed=seed)
    rng = np.random.default_rng(seed)
    decay_days = max(int(n_days * cfg.eps_decay_fraction), 1)
    history: list[dict] = []
    decisions = 0

    for day in range(n_days):
        progress = day / max(n_days, 1)
        eps = cfg.eps_start + min(day / decay_days, 1.0) * (cfg.eps_end - cfg.eps_start)
        opts = sample_day_options(env, rng, progress, scenario)
        aid, raw_obs, info = env.reset(seed=seed * 100_000 + day, options=opts)
        obs = raw_obs * obs_mask if obs_mask is not None else raw_obs
        pending: dict[int, tuple[np.ndarray, int, float]] = {}
        day_ret = []
        while True:
            if aid in pending:                                    # close this visitor's previous transition
                p_obs, p_act, p_rew = pending.pop(aid)
                agent.buffer.add(p_obs, p_act, p_rew, obs, False, info["action_mask"])
            action = agent.select_action(obs, info, epsilon=eps)
            out = env.step(action)
            decisions += 1
            if out["agent_done"]:
                f_obs = out["final_obs"] * obs_mask if obs_mask is not None else out["final_obs"]
                agent.buffer.add(obs, action, out["reward"], f_obs, True, out["final_mask"])
                day_ret.append(out["episode"]["return"])
            else:
                pending[aid] = (obs, action, out["reward"])
            if decisions % cfg.train_freq == 0:
                agent.update()
            if out["day_done"]:
                break
            aid, raw_next, info = out["next"]
            obs = raw_next * obs_mask if obs_mask is not None else raw_next

        if eval_fn is not None and ((day + 1) % eval_every_days == 0 or day == n_days - 1):
            m = eval_fn(SharedDQNPolicy(agent, obs_mask=obs_mask, name=policy_name))
            m.update({"day": day + 1, "decisions": decisions, "epsilon": eps,
                      "train_load": opts["daily_visitors"], "train_return": float(np.mean(day_ret))})
            history.append(m)
            if log:
                log(f"  day {day + 1:3d} | dec {decisions:6d} | eps {eps:.2f} | " +
                    " | ".join(f"{k} {v:.3f}" for k, v in m.items() if k.startswith("ret@")))
    return agent, history


# ---------------------------------------------------------------- shared PPO
@dataclass
class PPOConfig:
    gamma: float = 0.96
    gae_lambda: float = 0.95
    lr: float = 1e-3
    clip: float = 0.2
    epochs: int = 8
    minibatch: int = 64
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    hidden_dims: tuple[int, ...] = (128, 128)
    days_per_update: int = 1


class ActorCritic(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden: tuple[int, ...]):
        super().__init__()
        layers: list[nn.Module] = []
        d = obs_dim
        for h in hidden:
            layers += [nn.Linear(d, h), nn.Tanh()]
            d = h
        self.body = nn.Sequential(*layers)
        self.pi = nn.Linear(d, act_dim)
        self.v = nn.Linear(d, 1)

    def forward(self, x, mask):
        z = self.body(x)
        logits = self.pi(z).masked_fill(~mask, -1e9)
        return logits, self.v(z).squeeze(-1)


class SharedPPOAgent:
    name = "shared_ppo"

    def __init__(self, obs_dim: int, act_dim: int, config: PPOConfig | None = None, seed: int = 0):
        self.cfg = config or PPOConfig()
        self.obs_dim, self.act_dim = obs_dim, act_dim
        torch.manual_seed(seed)
        torch.set_num_threads(1)
        self.rng = np.random.default_rng(seed)
        self.net = ActorCritic(obs_dim, act_dim, self.cfg.hidden_dims)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=self.cfg.lr)

    @torch.no_grad()
    def act(self, obs, mask, greedy: bool = False):
        o = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
        m = torch.as_tensor(mask, dtype=torch.bool).unsqueeze(0)
        logits, v = self.net(o, m)
        dist = torch.distributions.Categorical(logits=logits)
        a = torch.argmax(logits, dim=-1) if greedy else dist.sample()
        return int(a.item()), float(dist.log_prob(a).item()), float(v.item())

    @torch.no_grad()
    def value(self, obs, mask) -> float:
        o = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
        m = torch.as_tensor(mask, dtype=torch.bool).unsqueeze(0)
        return float(self.net(o, m)[1].item())

    def select_action(self, obs, info, env=None, rng=None, epsilon: float = 0.0) -> int:
        return self.act(obs, info["action_mask"], greedy=True)[0]

    def update(self, batch: dict) -> None:
        c = self.cfg
        obs = torch.as_tensor(batch["obs"], dtype=torch.float32)
        mask = torch.as_tensor(batch["mask"], dtype=torch.bool)
        act = torch.as_tensor(batch["act"], dtype=torch.int64)
        old_lp = torch.as_tensor(batch["logp"], dtype=torch.float32)
        adv = torch.as_tensor(batch["adv"], dtype=torch.float32)
        ret = torch.as_tensor(batch["ret"], dtype=torch.float32)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        n = obs.shape[0]
        for _ in range(c.epochs):
            perm = self.rng.permutation(n)
            for s in range(0, n, c.minibatch):
                idx = torch.as_tensor(perm[s: s + c.minibatch])
                logits, v = self.net(obs[idx], mask[idx])
                dist = torch.distributions.Categorical(logits=logits)
                lp = dist.log_prob(act[idx])
                ratio = torch.exp(lp - old_lp[idx])
                pg = -torch.min(ratio * adv[idx], torch.clamp(ratio, 1 - c.clip, 1 + c.clip) * adv[idx]).mean()
                vf = F.mse_loss(v, ret[idx])
                ent = dist.entropy().mean()
                loss = pg + c.vf_coef * vf - c.ent_coef * ent
                self.opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), c.max_grad_norm)
                self.opt.step()

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"obs_dim": self.obs_dim, "act_dim": self.act_dim, "config": asdict(self.cfg),
                    "state_dict": self.net.state_dict()}, path)

    @classmethod
    def load(cls, path: str | Path) -> "SharedPPOAgent":
        ck = torch.load(Path(path), map_location="cpu", weights_only=False)
        cfg = ck["config"]
        cfg["hidden_dims"] = tuple(cfg["hidden_dims"])
        ag = cls(ck["obs_dim"], ck["act_dim"], PPOConfig(**cfg))
        ag.net.load_state_dict(ck["state_dict"])
        return ag


def _gae(traj: list[dict], last_value: float, gamma: float, lam: float) -> tuple[list[float], list[float]]:
    adv, gae = [0.0] * len(traj), 0.0
    for i in reversed(range(len(traj))):
        next_v = last_value if i == len(traj) - 1 else traj[i + 1]["v"]
        delta = traj[i]["r"] + gamma * next_v - traj[i]["v"]
        gae = delta + gamma * lam * gae
        adv[i] = gae
    return adv, [a + t["v"] for a, t in zip(adv, traj)]


def train_shared_ppo(
    env_fn: Callable[[], MultiVisitorMuseumEnv],
    n_days: int = 60,
    config: PPOConfig | None = None,
    seed: int = 0,
    eval_every_days: int = 5,
    eval_fn: Callable | None = None,
    scenario: str | None = None,
    log: Callable[[str], None] | None = None,
) -> tuple[SharedPPOAgent, list[dict]]:
    env = env_fn()
    agent = SharedPPOAgent(env.obs_dim, env.n_actions, config, seed)
    c = agent.cfg
    rng = np.random.default_rng(seed)
    history: list[dict] = []
    buf = {k: [] for k in ("obs", "mask", "act", "logp", "adv", "ret")}
    decisions = 0

    for day in range(n_days):
        opts = sample_day_options(env, rng, day / max(n_days, 1), scenario)
        aid, obs, info = env.reset(seed=seed * 100_000 + day, options=opts)
        trajs: dict[int, list[dict]] = {}
        day_ret = []
        while True:
            a, lp, v = agent.act(obs, info["action_mask"])
            out = env.step(a)
            decisions += 1
            trajs.setdefault(aid, []).append({"obs": obs, "mask": info["action_mask"], "a": a, "lp": lp, "v": v, "r": out["reward"]})
            if out["agent_done"]:
                last_v = 0.0
                tr = trajs.pop(aid)
                adv, ret = _gae(tr, last_v, c.gamma, c.gae_lambda)
                for t, ad, rt in zip(tr, adv, ret):
                    buf["obs"].append(t["obs"]); buf["mask"].append(t["mask"]); buf["act"].append(t["a"])
                    buf["logp"].append(t["lp"]); buf["adv"].append(ad); buf["ret"].append(rt)
                day_ret.append(out["episode"]["return"])
            if out["day_done"]:
                break
            aid, obs, info = out["next"]

        if (day + 1) % c.days_per_update == 0 and buf["obs"]:
            agent.update({k: np.asarray(v) for k, v in buf.items()})
            buf = {k: [] for k in buf}

        if eval_fn is not None and ((day + 1) % eval_every_days == 0 or day == n_days - 1):
            m = eval_fn(agent)
            m.update({"day": day + 1, "decisions": decisions, "train_load": opts["daily_visitors"],
                      "train_return": float(np.mean(day_ret))})
            history.append(m)
            if log:
                log(f"  day {day + 1:3d} | dec {decisions:6d} | " +
                    " | ".join(f"{k} {v:.3f}" for k, v in m.items() if k.startswith("ret@")))
    return agent, history
