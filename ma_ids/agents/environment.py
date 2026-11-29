"""Detection environment: turns a labelled DatasetBundle split into an RL
problem (thesis Section 3.5.1: the tuple (S, A, P, R, gamma)).

Design notes (honest limits):
* State S  = one preprocessed flow/record (the dataset's feature vector).
* Action A = 0 (ALLOW / IGNORE) or 1 (FLAG).
* Reward R = config-driven (reward.* in default.yaml), by confusion outcome:
  TP / FP / FN / TN. False negatives are penalised more than false
  positives (Section 3.5.3) — enforced by RewardConfig validation.
* Transition P: the next state is the next record drawn from the
  training stream and does NOT depend on the action. The benchmark
  datasets are static, so this is a contextual-bandit-like MDP: gamma is
  carried through for methodological consistency, but there is no
  action-dependent state dynamics to exploit. This is a property of using
  static datasets, and should be stated in the thesis rather than hidden.
* Episodes are fixed-length windows of randomly drawn records (with
  replacement across episodes, seeded), so natural class priors are kept.
"""
from __future__ import annotations

from typing import Any, Optional

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from scipy import sparse

from ma_ids.config.settings import RewardConfig


def maybe_densify(X: Any, max_dense_gb: float) -> Any:
    """Return a dense float32 array if it fits in the memory budget,
    otherwise keep the sparse matrix (rows are densified one at a time)."""
    if not sparse.issparse(X):
        return np.asarray(X, dtype=np.float32)
    size_gb = X.shape[0] * X.shape[1] * 4 / 1e9
    if size_gb <= max_dense_gb:
        return np.asarray(X.toarray(), dtype=np.float32)
    return X.tocsr()


class DetectionEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, X: Any, y: np.ndarray, reward: RewardConfig,
                 episode_length: int, seed: Optional[int] = None):
        super().__init__()
        if X.shape[0] != len(y):
            raise ValueError(f"X rows ({X.shape[0]}) != labels ({len(y)})")
        self.X = X
        self.y = np.asarray(y).astype(int)
        self.reward_cfg = reward
        self.episode_length = int(episode_length)
        self._rng = np.random.default_rng(seed)
        self.observation_space = spaces.Box(-np.inf, np.inf, (X.shape[1],), np.float32)
        self.action_space = spaces.Discrete(2)
        self._idx = np.zeros(0, dtype=int)
        self._t = 0

    def _row(self, i: int) -> np.ndarray:
        row = self.X[i]
        if sparse.issparse(row):
            row = row.toarray().ravel()
        return np.asarray(row, dtype=np.float32)

    def reward_for(self, action: int, label: int) -> float:
        r = self.reward_cfg
        if action == 1:
            return r.true_positive if label == 1 else r.false_positive
        return r.false_negative if label == 1 else r.true_negative

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self._idx = self._rng.integers(0, self.X.shape[0], size=self.episode_length)
        self._t = 0
        return self._row(self._idx[0]), {}

    def step(self, action: int):
        label = int(self.y[self._idx[self._t]])
        reward = self.reward_for(int(action), label)
        self._t += 1
        terminated = self._t >= self.episode_length
        obs = (np.zeros(self.observation_space.shape, np.float32) if terminated
               else self._row(self._idx[self._t]))
        return obs, float(reward), terminated, False, {"label": label}
