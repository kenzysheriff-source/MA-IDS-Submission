"""Lateral Movement — A2C, the synchronous form of A3C (thesis Table 3.1).

Used for the LANL shared-scenario experiment, where the agent sees per-window
authentication-graph features of each source host (out-degree, first-seen
edges, NTLM/network logons, in-degree ...). The GAT embedding of the thesis
design is NOT part of this agent: the separate frozen GAT model was trained
on a different LANL day range and its embeddings are not recomputed here.
Report it as "A2C on auth-graph window features", not as GAT+A3C.

Stable-Baselines3 implements A2C; with one environment it is the synchronous
single-worker case of A3C (same advantage actor-critic update, no async
workers).
"""
from __future__ import annotations

from typing import Any, Optional

import numpy as np
import torch
from scipy import sparse
from stable_baselines3 import A2C
from stable_baselines3.common.monitor import Monitor

from ma_ids.agents.base import DetectionAgent
from ma_ids.agents.callbacks import CurveCallback, finish_training
from ma_ids.agents.environment import DetectionEnv, maybe_densify
from ma_ids.core.enums import AgentName


class LateralMovementAgent(DetectionAgent):
    name = AgentName.LATERAL_MOVEMENT
    algorithm = "A2C"
    default_threshold = 0.5

    def __init__(self, settings):
        super().__init__(settings)
        self.model: Optional[A2C] = None
        self.default_threshold = 0.5

    def _new_model(self, env, seed: int) -> A2C:
        hp = self.hyperparams
        net = list(hp.hidden_layers)
        return A2C(
            "MlpPolicy", env,
            learning_rate=float(hp.a3c_learning_rate),
            n_steps=int(getattr(hp, "a3c_n_steps", 5)),
            gamma=float(hp.a3c_gamma),
            ent_coef=float(getattr(hp, "a3c_ent_coef", 0.0)),
            policy_kwargs={"net_arch": {"pi": net, "vf": net}},
            seed=seed, device="cpu", verbose=0,
        )

    def train(self, X_train: Any, y_train: np.ndarray, X_val: Any,
              y_val: np.ndarray, seed: int,
              best_checkpoint_path: Optional[str] = None) -> dict:
        hp, tr = self.hyperparams, self.settings.training
        total = int(hp.total_timesteps)
        env = Monitor(DetectionEnv(maybe_densify(X_train, tr.max_dense_gb), y_train,
                                   self.settings.reward, tr.episode_length, seed=seed))
        self.model = self._new_model(env, seed)
        self.default_threshold = 0.5
        keep = bool(tr.keep_best_checkpoint) and best_checkpoint_path is not None
        cb = CurveCallback(self, "lateral_movement", X_val, y_val, tr.eval_interval,
                           best_path=best_checkpoint_path if keep else None,
                           best_metric=tr.best_checkpoint_metric)
        self.model.learn(total_timesteps=total, callback=cb)
        return finish_training(self, cb, total, keep, best_checkpoint_path,
                               tr.best_checkpoint_metric)

    # Federated local training (same pattern as the PPO agent)
    def begin_local_training(self, X: Any, y: np.ndarray, seed: int,
                             planned_local_steps: int) -> None:
        tr = self.settings.training
        env = Monitor(DetectionEnv(maybe_densify(X, tr.max_dense_gb), y,
                                   self.settings.reward, tr.episode_length, seed=seed))
        self.model = self._new_model(env, seed)
        self.default_threshold = 0.5

    def effective_local_steps(self, requested: int) -> int:
        """A2C learns from whole n_steps rollouts."""
        n = int(getattr(self.hyperparams, "a3c_n_steps", 5))
        return max(1, -(-int(requested) // n)) * n

    def train_local(self, steps: int) -> int:
        start = int(self.model.num_timesteps)
        self.model.learn(total_timesteps=self.effective_local_steps(steps),
                         reset_num_timesteps=False)
        return int(self.model.num_timesteps) - start

    def _p_flag(self, X: Any) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("A2C model is not loaded")
        out = []
        for start in range(0, X.shape[0], 4096):
            batch = X[start:start + 4096]
            if sparse.issparse(batch):
                batch = batch.toarray()
            t = torch.as_tensor(np.asarray(batch, dtype=np.float32), device=self.model.device)
            with torch.no_grad():
                out.append(self.model.policy.get_distribution(t).distribution.probs[:, 1]
                           .cpu().numpy())
        return np.concatenate(out) if out else np.empty(0, dtype=np.float32)

    def predict(self, X: Any) -> np.ndarray:
        return (self._p_flag(X) >= self.default_threshold).astype(int)

    def scores(self, X: Any) -> np.ndarray:
        return self._p_flag(X)

    def get_parameters(self) -> list[np.ndarray]:
        return [p.detach().cpu().numpy().copy() for p in self.model.policy.parameters()]

    def set_parameters(self, params: list[np.ndarray]) -> None:
        with torch.no_grad():
            for p, new in zip(self.model.policy.parameters(), params):
                p.copy_(torch.as_tensor(new, device=p.device, dtype=p.dtype))

    def save_checkpoint(self, path: str) -> None:
        self.model.save(path)

    def load_checkpoint(self, path: str) -> None:
        self.model = A2C.load(path, device="cpu")
