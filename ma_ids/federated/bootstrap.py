"""Create public DQN bootstrap parameters, no customer data is read."""
from pathlib import Path
import numpy as np
from ma_ids.config.settings import load_settings
from ma_ids.agents.traffic_monitor import TrafficMonitorAgent

def create_public_bootstrap(n_features: int, output: str) -> None:
    if n_features <= 0:
        raise ValueError('n_features must be positive')
    agent = TrafficMonitorAgent(load_settings())
    # Two synthetic rows used for environment shape ONLY; no private records.
    agent.begin_local_training(np.zeros((2, n_features), dtype=np.float32),
                               np.array([0, 1]), seed=42,
                               planned_local_steps=1)
    params = agent.get_parameters()
    p = Path(output)
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez(p, **{f'arr_{i}': array for i, array in enumerate(params)})
    print('PUBLIC_BOOTSTRAP:', p, 'tensors:', len(params))
