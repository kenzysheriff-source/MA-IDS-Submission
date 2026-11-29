"""Privilege Escalation agent - SAC (thesis Table 3.1).

SAC needs a continuous action space, so the agent acts with a in [-1, 1] and
the environment flags when a > 0; the reward table is the same as for every
other agent (TP +1, FP -0.5, FN -2, TN +0.1). The attack score is the actor's
pre-squash mean action, which keeps separating rows where tanh(a) would
saturate at +-1. SAC's entropy bonus is why the thesis chose it: it keeps the
policy from collapsing to "always observe" when escalations are rare.
"""
from __future__ import annotations

from typing import Any, Optional

import gymnasium as gym
import numpy as np
import torch
from gymnasium import spaces
from scipy import sparse
from stable_baselines3 import SAC
from stable_baselines3.common.monitor import Monitor

from ma_ids.agents.base import DetectionAgent
from ma_ids.agents.callbacks import CurveCallback, finish_training
from ma_ids.agents.environment import DetectionEnv, maybe_densify
from ma_ids.core.enums import AgentName


class ContinuousDetectionEnv(DetectionEnv):
    """DetectionEnv with a 1-d continuous action; a > 0 means FLAG."""

    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        self.action_space = spaces.Box(-1.0, 1.0, (1,), np.float32)

    def step(self, action):
        a = float(np.asarray(action).reshape(-1)[0])
        return super().step(1 if a > 0 else 0)


class PrivilegeEscalationAgent(DetectionAgent):
    name = AgentName.PRIVILEGE_ESCALATION
    algorithm = "SAC"
    default_threshold = 0.0

    def __init__(self, settings):
        super().__init__(settings)
        self.model: Optional[SAC] = None

    def make_env(self, X, y, seed):
        tr = self.settings.training
        return Monitor(ContinuousDetectionEnv(maybe_densify(X, tr.max_dense_gb), y,
                                              self.settings.reward,
                                              min(tr.episode_length, max(10, len(y))), seed=seed))

    def _new_model(self, env, seed: int) -> SAC:
        hp = self.hyperparams
        return SAC("MlpPolicy", env, learning_rate=float(hp.learning_rate),
                   buffer_size=int(getattr(hp, "replay_buffer_size", 50000)),
                   batch_size=int(getattr(hp, "batch_size", 64)),
                   tau=float(getattr(hp, "tau", 0.005)), gamma=float(hp.gamma),
                   learning_starts=int(getattr(hp, "learning_starts", 500)),
                   train_freq=int(getattr(hp, "train_freq", 1)),
                   ent_coef="auto",
                   policy_kwargs={"net_arch": list(hp.hidden_layers)},
                   seed=seed, device="cpu", verbose=0)

    def train(self, X_train: Any, y_train: np.ndarray, X_val: Any, y_val: np.ndarray, seed: int,
              best_checkpoint_path: Optional[str] = None) -> dict:
        tr = self.settings.training
        total = int(getattr(self.hyperparams, "total_timesteps", 50000))
        self.model = self._new_model(self.make_env(X_train, y_train, seed), seed)
        keep = bool(tr.keep_best_checkpoint) and best_checkpoint_path is not None
        cb = CurveCallback(self, "privilege_escalation", X_val, y_val, tr.eval_interval,
                           best_path=best_checkpoint_path if keep else None,
                           best_metric=tr.best_checkpoint_metric)
        self.model.learn(total_timesteps=total, callback=cb)
        return finish_training(self, cb, total, keep, best_checkpoint_path,
                               tr.best_checkpoint_metric)

    def begin_local_training(self, X: Any, y: np.ndarray, seed: int,
                             planned_local_steps: int) -> None:
        self.model = self._new_model(self.make_env(X, y, seed), seed)

    def effective_local_steps(self, requested: int) -> int:
        return int(requested)

    def train_local(self, steps: int) -> int:
        start = int(self.model.num_timesteps)
        self.model.learn(total_timesteps=int(steps), reset_num_timesteps=False)
        return int(self.model.num_timesteps) - start

    def _mean_action(self, X: Any) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("SAC model is not loaded")
        out = []
        for start in range(0, X.shape[0], 4096):
            b = X[start:start + 4096]
            if sparse.issparse(b):
                b = b.toarray()
            t = torch.as_tensor(np.asarray(b, np.float32), device=self.model.device)
            with torch.no_grad():
                mean, _log_std, _ = self.model.policy.actor.get_action_dist_params(t)
            out.append(mean[:, 0].double().cpu().numpy())
        return np.concatenate(out) if out else np.empty(0)

    def predict(self, X: Any) -> np.ndarray:
        return (self._mean_action(X) > self.default_threshold).astype(int)

    def scores(self, X: Any) -> np.ndarray:
        return self._mean_action(X)

    def get_parameters(self) -> list[np.ndarray]:
        return [p.detach().cpu().numpy().copy() for p in self.model.policy.parameters()]

    def set_parameters(self, params: list[np.ndarray]) -> None:
        with torch.no_grad():
            for p, new in zip(self.model.policy.parameters(), params):
                p.copy_(torch.as_tensor(new, device=p.device, dtype=p.dtype))

    def save_checkpoint(self, path: str) -> None:
        self.model.save(path)

    def load_checkpoint(self, path: str) -> None:
        self.model = SAC.load(path, device="cpu")
