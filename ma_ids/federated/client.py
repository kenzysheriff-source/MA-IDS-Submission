"""Federated clients: simulated sites that each hold only their own data slice.

A client never shares its records, its replay buffer or its optimiser state.
Each round it receives the global model weights, trains locally for a fixed
number of environment steps, and returns only its updated weights and how many
training records it holds (used as its averaging weight).

The client works with any agent that implements the three local-training hooks
(`begin_local_training`, `effective_local_steps`, `train_local`) and the weight
hooks (`get_parameters`, `set_parameters`), so DQN and PPO agents use the same
code and only the agent class decides how local training happens.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from ma_ids.datasets.partitioning import partition_indices


@dataclass
class ClientUpdate:
    client_id: int
    params: list[np.ndarray]
    n_samples: int
    steps: int                     # environment steps actually taken this round


class FederatedClient:
    def __init__(self, client_id: int, agent, n_samples: int):
        self.client_id = int(client_id)
        self.agent = agent
        self.n_samples = int(n_samples)

    def train_round(self, global_params: Optional[list[np.ndarray]], local_steps: int) -> ClientUpdate:
        """global_params=None means "keep your own weights" (local-only baseline)."""
        if global_params is not None:
            self.agent.set_parameters(global_params)
        steps = self.agent.train_local(local_steps)
        return ClientUpdate(self.client_id, self.agent.get_parameters(), self.n_samples, steps)


def build_clients(agent_cls, settings, bundle, seed: int, local_steps: int,
                  num_rounds: int) -> list[FederatedClient]:
    """One client per partition of the TRAINING set (same Dirichlet split as everywhere).

    Validation and test data are never given to clients.
    """
    parts = partition_indices(bundle.y_train, settings)
    clients: list[FederatedClient] = []
    for cid in sorted(parts):
        idx = np.asarray(parts[cid])
        agent = agent_cls(settings)
        per_round = agent.effective_local_steps(local_steps)
        agent.begin_local_training(bundle.X_train[idx], np.asarray(bundle.y_train)[idx],
                                   seed=seed * 1000 + int(cid),
                                   planned_local_steps=per_round * int(num_rounds))
        clients.append(FederatedClient(cid, agent, len(idx)))
    return clients