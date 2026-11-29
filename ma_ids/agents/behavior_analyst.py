"""Behaviour Analyst — PPO (thesis Table 3.1, Eq. 3.6–3.7).

Same binary flow decision as Traffic Monitor, learned through a PPO policy.
PPO action probabilities are policy scores, not calibrated attack probabilities.
"""
from __future__ import annotations

from typing import Any, Optional

import numpy as np
import torch
from scipy import sparse
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor

from ma_ids.agents.base import DetectionAgent
from ma_ids.agents.callbacks import CurveCallback, finish_training
from ma_ids.agents.environment import DetectionEnv, maybe_densify
from ma_ids.core.enums import AgentName


class BehaviorAnalystAgent(DetectionAgent):
    name = AgentName.BEHAVIOR_ANALYST
    algorithm = "PPO"
    default_threshold = 0.5

    def __init__(self, settings):
        super().__init__(settings)
        self.model: Optional[PPO] = None
        self.default_threshold = 0.5

    def _new_model(self, env, seed: int) -> PPO:
        hp = self.hyperparams
        net = list(hp.hidden_layers)
        return PPO(
            "MlpPolicy", env,
            learning_rate=hp.learning_rate,
            n_steps=int(hp.n_steps),
            batch_size=hp.batch_size,
            n_epochs=int(hp.epochs_per_update),
            gamma=hp.gamma,
            gae_lambda=hp.gae_lambda,
            clip_range=hp.clip_epsilon,
            ent_coef=hp.ent_coef,
            policy_kwargs={"net_arch": {"pi": net, "vf": net}},
            seed=seed, device="cpu", verbose=0,
        )

    def train(self, X_train: Any, y_train: np.ndarray, X_val: Any,
              y_val: np.ndarray, seed: int,
              best_checkpoint_path: Optional[str] = None) -> dict:
        hp, tr = self.hyperparams, self.settings.training
        total = int(hp.total_timesteps)
        X_env = maybe_densify(X_train, tr.max_dense_gb)
        env = Monitor(DetectionEnv(X_env, y_train, self.settings.reward,
                                   tr.episode_length, seed=seed))
        self.model = self._new_model(env, seed)
        self.default_threshold = 0.5
        keep = bool(tr.keep_best_checkpoint) and best_checkpoint_path is not None
        cb = CurveCallback(self, "behavior_analyst", X_val, y_val, tr.eval_interval,
                           best_path=best_checkpoint_path if keep else None,
                           best_metric=tr.best_checkpoint_metric)
        self.model.learn(total_timesteps=total, callback=cb)
        return finish_training(self, cb, total, keep, best_checkpoint_path,
                               tr.best_checkpoint_metric)

    # Federated local training
    def begin_local_training(self, X: Any, y: np.ndarray, seed: int,
                             planned_local_steps: int) -> None:
        tr = self.settings.training
        X_env = maybe_densify(X, tr.max_dense_gb)
        env = Monitor(DetectionEnv(X_env, y, self.settings.reward,
                                   tr.episode_length, seed=seed))
        self.model = self._new_model(env, seed)
        self.default_threshold = 0.5

    def effective_local_steps(self, requested: int) -> int:
        """PPO only learns from whole rollout batches."""
        n = int(self.hyperparams.n_steps)
        return max(1, -(-int(requested) // n)) * n

    def train_local(self, steps: int) -> int:
        start = int(self.model.num_timesteps)
        self.model.learn(total_timesteps=self.effective_local_steps(steps),
                         reset_num_timesteps=False)
        return int(self.model.num_timesteps) - start

    def _p_flag(self, X: Any) -> np.ndarray:
        """Return FLAG action scores, handling sparse data in bounded batches."""
        if self.model is None:
            raise RuntimeError("PPO model is not loaded")

        batch_size = 4096
        all_scores = []
        for start in range(0, X.shape[0], batch_size):
            batch = X[start:start + batch_size]
            if sparse.issparse(batch):
                batch = batch.toarray()
            batch = np.asarray(batch, dtype=np.float32)
            t = torch.as_tensor(batch, dtype=torch.float32, device=self.model.device)
            with torch.no_grad():
                dist = self.model.policy.get_distribution(t).distribution
                all_scores.append(dist.probs[:, 1].cpu().numpy())
        return np.concatenate(all_scores) if all_scores else np.empty(0, dtype=np.float32)

    def predict(self, X: Any) -> np.ndarray:
        return (self._p_flag(X) >= self.default_threshold).astype(int)

    def scores(self, X: Any) -> np.ndarray:
        return self._p_flag(X)

    def inspect_scores(self, X: Any, y: np.ndarray) -> dict:
        """Report score saturation/separation without changing the model."""
        scores = self.scores(X)
        labels = np.asarray(y).ravel()
        if len(scores) != len(labels):
            raise ValueError("Score and label lengths differ")
        summary = {}
        for label, name in [(0, "benign"), (1, "attack")]:
            values = scores[labels == label]
            if not len(values):
                raise ValueError(f"No {name} records in evaluation split")
            summary[name] = {
                "count": int(len(values)),
                "min": float(np.min(values)),
                "median": float(np.median(values)),
                "max": float(np.max(values)),
                "p75": float(np.percentile(values, 75)),
                "p90": float(np.percentile(values, 90)),
                "p95": float(np.percentile(values, 95)),
                "p99": float(np.percentile(values, 99)),
                "fraction_exactly_one": float(np.mean(values == 1.0)),
                "fraction_exactly_zero": float(np.mean(values == 0.0)),
            }
            print(f"{name.upper()} PPO scores: {summary[name]}", flush=True)
        return summary

    def calibrate_threshold(self, X_val: Any, y_val: np.ndarray,
                            target_fpr: float = 0.05,
                            min_recall: float = 0.95) -> dict:
        """Choose threshold on validation only, requiring minimum recall.

        If the FPR target is unattainable with the required recall, return
        the lowest-FPR threshold preserving min_recall, explicitly marked
        as a target miss. A zero-recall model is never called successful.
        """
        from sklearn.metrics import roc_curve

        if not 0 <= target_fpr <= 1 or not 0 < min_recall <= 1:
            raise ValueError("Require 0<=target_fpr<=1 and 0<min_recall<=1")
        y = np.asarray(y_val).ravel()
        scores = self.scores(X_val)
        if len(y) != len(scores) or set(np.unique(y)) != {0, 1}:
            raise ValueError("Validation must have matching binary labels")
        if not np.all(np.isfinite(scores)):
            raise ValueError("PPO generated nonfinite scores")

        fprs, recalls, thresholds = roc_curve(y, scores, drop_intermediate=False)
        feasible = np.flatnonzero(recalls >= min_recall - 1e-12)
        if len(feasible) == 0:
            raise RuntimeError("No decision threshold meets minimum recall")
        meets = feasible[fprs[feasible] <= target_fpr + 1e-12]
        if len(meets):
            # Greatest recall subject to target FPR, then lower FPR.
            chosen = min(meets, key=lambda i: (-recalls[i], fprs[i], -thresholds[i]))
            constraint_met = True
        else:
            # When infeasible, find minimum FPR among useful-recall policies.
            chosen = min(feasible, key=lambda i: (fprs[i], -recalls[i], -thresholds[i]))
            constraint_met = False

        threshold = float(thresholds[chosen])
        self.default_threshold = threshold
        return {
            "threshold": threshold,
            "fpr": float(fprs[chosen]),
            "recall": float(recalls[chosen]),
            "target_fpr": float(target_fpr),
            "min_recall": float(min_recall),
            "target_met": bool(constraint_met),
            "selection_source": "validation_only",
        }

    # Federated hooks — actor and critic weights
    def get_parameters(self) -> list[np.ndarray]:
        return [p.detach().cpu().numpy().copy() for p in self.model.policy.parameters()]

    def set_parameters(self, params: list[np.ndarray]) -> None:
        with torch.no_grad():
            for p, new in zip(self.model.policy.parameters(), params):
                p.copy_(torch.as_tensor(new, device=p.device, dtype=p.dtype))

    def save_checkpoint(self, path: str) -> None:
        self.model.save(path)

    def load_checkpoint(self, path: str) -> None:
        self.model = PPO.load(path, device="cpu")
        self.default_threshold = 0.5
