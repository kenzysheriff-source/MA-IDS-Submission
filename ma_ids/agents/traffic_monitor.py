"""Traffic Monitor — DQN (thesis Table 3.1, Eq. 3.3-3.5).

Discrete ALLOW / FLAG decisions over network-flow feature vectors. Uses
Stable-Baselines3's DQN (the thesis toolchain, Table 3.4) with experience
replay and a periodically-updated target network (theta-minus, Eq. 3.5).
All hyperparameters come from `agents.traffic_monitor` in config.
"""
from __future__ import annotations

from typing import Any, Optional

import numpy as np
from scipy import sparse
import torch
from stable_baselines3 import DQN
from stable_baselines3.common.monitor import Monitor

from ma_ids.agents.base import DetectionAgent
from ma_ids.agents.callbacks import CurveCallback, StopAfter, finish_training
from ma_ids.agents.environment import DetectionEnv, maybe_densify
from ma_ids.core.enums import AgentName
from ma_ids.core.logging_setup import get_logger

log = get_logger("agents.traffic_monitor")


class TrafficMonitorAgent(DetectionAgent):
    name = AgentName.TRAFFIC_MONITOR
    algorithm = "DQN"
    default_threshold = 0.0        # Q(FLAG) - Q(ALLOW) > 0  <=>  argmax is FLAG

    def __init__(self, settings):
        super().__init__(settings)
        self.model: Optional[DQN] = None
        self._local_budget: int = 0

    def _new_model(self, env, seed: int, exploration_fraction: float) -> DQN:
        hp = self.hyperparams
        return DQN(
            "MlpPolicy", env,
            learning_rate=hp.learning_rate,
            buffer_size=hp.replay_buffer_size,
            learning_starts=hp.learning_starts,
            batch_size=hp.batch_size,
            gamma=hp.gamma,
            train_freq=hp.train_freq,
            target_update_interval=hp.target_update_interval,
            exploration_fraction=exploration_fraction,
            exploration_initial_eps=hp.epsilon_start,
            exploration_final_eps=hp.epsilon_end,
            policy_kwargs={"net_arch": list(hp.hidden_layers)},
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
        self.model = self._new_model(env, seed, min(1.0, hp.epsilon_decay_steps / total))
        keep = bool(tr.keep_best_checkpoint) and best_checkpoint_path is not None
        cb = CurveCallback(self, "traffic_monitor", X_val, y_val, tr.eval_interval,
                           best_path=best_checkpoint_path if keep else None,
                           best_metric=tr.best_checkpoint_metric)
        self.model.learn(total_timesteps=total, callback=cb)
        return finish_training(self, cb, total, keep, best_checkpoint_path, tr.best_checkpoint_metric)

    # ---- federated local training ----------------------------------------
    def begin_local_training(self, X: Any, y: np.ndarray, seed: int,
                             planned_local_steps: int) -> None:
        hp, tr = self.hyperparams, self.settings.training
        X_env = maybe_densify(X, tr.max_dense_gb)
        env = Monitor(DetectionEnv(X_env, y, self.settings.reward, tr.episode_length, seed=seed))
        # exploration decays over the same SHARE of the budget as in central training
        fraction = min(1.0, hp.epsilon_decay_steps / hp.total_timesteps)
        self.model = self._new_model(env, seed, fraction)
        self._local_budget = int(planned_local_steps)

    def train_local(self, steps: int) -> int:
        start = int(self.model.num_timesteps)
        if start + int(steps) > self._local_budget:
            raise ValueError(
                f"local training budget exhausted: {start} done, {steps} requested, "
                f"{self._local_budget} planned")
        # total_timesteps is the REMAINING budget, so SB3's exploration schedule
        # keeps following the client's whole planned budget across rounds.
        self.model.learn(total_timesteps=self._local_budget - start, callback=StopAfter(steps),
                         reset_num_timesteps=False)
        return int(self.model.num_timesteps) - start

    def _q(self, X: Any) -> np.ndarray:
        """Compute DQN Q-values safely for dense or SciPy sparse inputs."""
        if self.model is None:
            raise RuntimeError("DQN model is not loaded")
        batch_size = 4096
        outputs = []
        for start in range(0, X.shape[0], batch_size):
            batch = X[start:start + batch_size]
            if sparse.issparse(batch):
                batch = batch.toarray()
            tensor = torch.as_tensor(
                np.asarray(batch), dtype=torch.float32, device=self.model.device
            )
            with torch.no_grad():
                outputs.append(self.model.q_net(tensor).cpu().numpy())
        return np.concatenate(outputs, axis=0) if outputs else np.empty((0, 2), dtype=np.float32)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self._q(X).argmax(axis=1)

    def scores(self, X: np.ndarray) -> np.ndarray:
        q = self._q(X)
        return q[:, 1] - q[:, 0]      # Q(FLAG) - Q(ALLOW): attack-ness margin

    # Federated hooks: the online Q-network. Copies, so later training never
    # changes arrays that were already handed out.
    def get_parameters(self) -> list[np.ndarray]:
        return [p.detach().cpu().numpy().copy() for p in self.model.q_net.parameters()]

    def set_parameters(self, params: list[np.ndarray]) -> None:
        with torch.no_grad():
            for p, new in zip(self.model.q_net.parameters(), params):
                p.copy_(torch.as_tensor(new))
        # the target network starts the round from the same weights
        self.model.q_net_target.load_state_dict(self.model.q_net.state_dict())

    def save_checkpoint(self, path: str) -> None:
        self.model.save(path)

    def load_checkpoint(self, path: str) -> None:
        self.model = DQN.load(path, device="cpu")