"""Shared training callback: learning curve for RQ4 / EXP-1, plus optional
validation-based best-checkpoint selection.

Records the mean training-episode reward and a validation snapshot every
`interval` environment steps. Works for any Stable-Baselines3 agent that is
wrapped in `Monitor` (DQN, PPO, SAC), so every agent produces a learning
curve in the same format.

If `best_path` is given, the agent is saved whenever the validation metric
`best_metric` improves (strictly, so the earliest of equal checkpoints wins).
Selection uses validation data only; the test set is never touched here.
The final model also competes (evaluated once more at the end of training if
the last step was not already a checkpoint).
"""
from __future__ import annotations

from typing import Optional

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback

from ma_ids.core.logging_setup import get_logger

log = get_logger("agents.curve")


class CurveCallback(BaseCallback):
    def __init__(self, agent, agent_name: str, X_val, y_val, interval: int,
                 best_path: Optional[str] = None, best_metric: str = "f1"):
        super().__init__()
        self.agent, self.agent_name = agent, agent_name
        self.X_val, self.y_val, self.interval = X_val, y_val, interval
        self.curve: list[dict] = []
        self.best_path, self.best_metric = best_path, best_metric
        self.best_value: float = float("-inf")
        self.best_step: Optional[int] = None
        self._last_eval_step: Optional[int] = None

    def _checkpoint(self) -> None:
        eps = [e["r"] for e in self.model.ep_info_buffer]
        m = self.agent.evaluate(self.X_val, self.y_val,
                                max_rows=self.agent.settings.training.eval_chunk_size)
        self._last_eval_step = int(self.num_timesteps)
        self.curve.append({
            "timesteps": int(self.num_timesteps),
            "train_episode_reward": float(np.mean(eps)) if eps else None,
            "val_f1": m["f1"], "val_recall": m["recall"],
            "val_fpr": m["false_positive_rate"],
        })
        log.info("training_checkpoint", event="training_checkpoint",
                 data={"agent": self.agent_name, **self.curve[-1]})
        if self.best_path is not None:
            value = float(m[self.best_metric])
            if value > self.best_value:
                self.best_value, self.best_step = value, int(self.num_timesteps)
                self.agent.save_checkpoint(self.best_path)

    def _on_step(self) -> bool:
        if self.num_timesteps % self.interval == 0:
            self._checkpoint()
        return True

    def _on_training_end(self) -> None:
        if self.best_path is not None and self._last_eval_step != int(self.num_timesteps):
            self._checkpoint()


def finish_training(agent, cb: CurveCallback, total: int, keep: bool,
                    best_path: Optional[str], metric: str) -> dict:
    """Build the train() return value; reload the best checkpoint if selected."""
    info = {"learning_curve": cb.curve, "total_timesteps": total}
    if keep and cb.best_step is not None:
        agent.load_checkpoint(best_path)
        info["model_selection"] = {
            "rule": "best_validation_checkpoint", "metric": f"val_{metric}",
            "selected_step": cb.best_step, "selected_value": cb.best_value,
            "validation_rows_used": min(agent.settings.training.eval_chunk_size,
                                        int(cb.y_val.shape[0])),
            "checkpoint_file": str(best_path) + ".zip",
        }
    else:
        info["model_selection"] = {"rule": "last_step_model"}
    return info


class StopAfter(BaseCallback):
    """Stop `learn()` after `steps` environment steps (used for federated rounds).

    Training can then be resumed with `learn(..., reset_num_timesteps=False)`.
    """
    def __init__(self, steps: int):
        super().__init__()
        self.steps = int(steps)
        self._start = 0

    def _on_training_start(self) -> None:
        self._start = int(self.model.num_timesteps)

    def _on_step(self) -> bool:
        return int(self.model.num_timesteps) - self._start < self.steps