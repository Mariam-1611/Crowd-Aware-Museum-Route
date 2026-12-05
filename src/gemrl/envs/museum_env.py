import numpy as np
import gymnasium as gym
from gymnasium import spaces

# PLACEHOLDER graph - replace with the mentor's GEM graph (Grand Hall entry/exit,
# Grand Staircase as mandatory transition, gallery groups, Tutankhamun halls, ...)
HALLS = ["Grand Hall", "Grand Staircase", "Gallery A", "Gallery B", "Tutankhamun", "Khufu Ships"]
WALK = np.array([  # walking minutes between halls (np.inf = no direct corridor)
    [0, 4, np.inf, np.inf, np.inf, 10],
    [4, 0, 3, 3, 6, np.inf],
    [np.inf, 3, 0, 2, np.inf, np.inf],
    [np.inf, 3, 2, 0, 5, np.inf],
    [np.inf, 6, np.inf, 5, 0, np.inf],
    [10, np.inf, np.inf, np.inf, np.inf, 0]])
N = len(HALLS)

class MuseumEnv(gym.Env):
    # one visitor, one visit. Action = next hall to go to. All numbers are ASSUMPTIONS (synthetic).
    def __init__(self, budget=180, seed=0):
        self.budget = budget
        self.rng = np.random.default_rng(seed)
        self.action_space = spaces.Discrete(N)
        self.observation_space = spaces.Box(0, 1, shape=(N + N + N + 1,), dtype=np.float32)

    def _crowd(self):                       # background crowd per hall, peaks around midday
        peak = np.exp(-((self.t0 + self.t - 180) / 120) ** 2)
        return np.clip(self.base * (0.4 + peak) + self.rng.normal(0, 0.05, N), 0, 1)

    def _obs(self):
        pos = np.eye(N)[self.pos]
        return np.concatenate([pos, self.interest, self.visited, [self.t / self.budget]]).astype(np.float32)

    def reset(self, seed=None, options=None):
        if seed is not None: self.rng = np.random.default_rng(seed)
        self.interest = self.rng.dirichlet(np.ones(N)) * 2          # visitor profile (synthetic)
        self.base = self.rng.uniform(0.2, 0.8, N)                   # how busy each hall usually is
        self.t0 = self.rng.integers(0, 180)                         # arrival minute after opening
        self.t, self.pos, self.visited = 0.0, 0, np.zeros(N)
        return self._obs(), {}

    def step(self, a):
        if not np.isfinite(WALK[self.pos, a]) or a == self.pos:     # illegal move: lose a little time
            self.t += 1; return self._obs(), -0.05, self.t >= self.budget, False, {}
        self.t += WALK[self.pos, a]
        crowd = self._crowd()[a]
        dwell = self.rng.lognormal(np.log(10), 0.4) * (1 - 0.5 * crowd)   # minutes spent in the hall
        self.t += dwell
        r = self.interest[a] * (1 - self.visited[a]) * (1 - crowd) - 0.3 * np.tanh(crowd * 2)   # enjoyment - capped crowd penalty
        self.visited[a], self.pos = 1, a
        done = self.t >= self.budget
        return self._obs(), float(r), done, False, {}

if __name__ == "__main__":
    env = MuseumEnv(); rets = []
    for ep in range(200):
        s, _ = env.reset(seed=ep); done, G = False, 0
        while not done:
            s, r, done, _, _ = env.step(env.action_space.sample()); G += r
        rets.append(G)
    print("random policy: mean return %.3f over 200 visits" % np.mean(rets))