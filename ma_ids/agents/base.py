"""Common contract for every detection agent (thesis Section 3.5.1).

Each agent keeps its own algorithm (DQN / PPO / SAC / GAT+A3C) behind the
same small interface, so training scripts, evaluation, the federated
coordinator and the API can treat them uniformly while the learning
internals stay different. The federated layer will rely on
`get_parameters()` / `set_parameters()` (same-agent-type aggregation only —
see supervisor question C1).
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Optional

import numpy as np
from scipy import sparse

from ma_ids.config.settings import Settings
from ma_ids.core.enums import AgentName
from ma_ids.core.interfaces import Checkpointable
from ma_ids.evaluation.metrics import detection_metrics


class DetectionAgent(Checkpointable, ABC):
    name: AgentName
    algorithm: str
    # Score at/above which the agent's own policy would FLAG (see scores()).
    default_threshold: float = 0.5

    def __init__(self, settings: Settings):
        self.settings = settings

    @property
    def hyperparams(self):
        return getattr(self.settings.agents, self.name.value)

    # ---- learning ------------------------------------------------------
    @abstractmethod
    def train(self, X_train: Any, y_train: np.ndarray, X_val: Any,
              y_val: np.ndarray, seed: int,
              best_checkpoint_path: Optional[str] = None) -> dict:
        """Train; return a dict with at least a 'learning_curve' list.

        If best_checkpoint_path is given and training.keep_best_checkpoint is
        on, the validation-best model is saved there and reloaded before
        returning."""

    # ---- inference -----------------------------------------------------
    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Dense float32 batch -> action indices (0 allow/ignore, 1 flag)."""

    def scores(self, X: np.ndarray) -> Optional[np.ndarray]:
        """Optional continuous attack score (for PR-AUC)."""
        return None

    def score_all(self, X: Any, max_rows: Optional[int] = None) -> np.ndarray:
        """Chunked attack-ness scores for a whole split."""
        chunk = self.settings.training.eval_chunk_size
        n = X.shape[0] if max_rows is None else min(max_rows, X.shape[0])
        out = []
        for start in range(0, n, chunk):
            block = X[start:min(start + chunk, n)]
            if sparse.issparse(block):
                block = block.toarray()
            s = self.scores(np.asarray(block, dtype=np.float32))
            if s is None:
                raise NotImplementedError(f"{self.algorithm} agent has no continuous score")
            out.append(s)
        return np.concatenate(out)

    # ---- federated hooks (implemented per algorithm) --------------------
    def get_parameters(self) -> list[np.ndarray]:
        raise NotImplementedError(f"{self.algorithm} agent has no federated parameters yet")

    def set_parameters(self, params: list[np.ndarray]) -> None:
        raise NotImplementedError(f"{self.algorithm} agent has no federated parameters yet")

    # ---- federated local training (implemented per algorithm) -----------
    def begin_local_training(self, X: Any, y: np.ndarray, seed: int,
                             planned_local_steps: int) -> None:
        """Build the model on this client's own data WITHOUT training it.

        planned_local_steps = total environment steps this client will take over
        all federated rounds (value-based agents need it for their exploration
        schedule)."""
        raise NotImplementedError(f"{self.algorithm} agent has no local training yet")

    def effective_local_steps(self, requested: int) -> int:
        """Steps one round really takes (an algorithm may round the request up)."""
        return int(requested)

    def train_local(self, steps: int) -> int:
        """Continue training on the client's own data; return env steps taken."""
        raise NotImplementedError(f"{self.algorithm} agent has no local training yet")

    # ---- shared evaluation ----------------------------------------------
    def evaluate(self, X: Any, y: np.ndarray, max_rows: Optional[int] = None) -> dict:
        chunk = self.settings.training.eval_chunk_size
        n = X.shape[0] if max_rows is None else min(max_rows, X.shape[0])
        preds, scs = [], []
        for start in range(0, n, chunk):
            block = X[start:min(start + chunk, n)]
            if sparse.issparse(block):
                block = block.toarray()
            block = np.asarray(block, dtype=np.float32)
            preds.append(self.predict(block))
            s = self.scores(block)
            if s is not None:
                scs.append(s)
        scores = np.concatenate(scs) if scs else None
        return detection_metrics(np.asarray(y)[:n], np.concatenate(preds), scores)