"""Flower SecAgg+ client using site-local TrafficMonitorAgent DQN.

Simulation only: site files under a shared WSL filesystem are NOT isolated
security principals. This client never reads the publisher's attack labels.
"""
from __future__ import annotations
import os
from pathlib import Path
import numpy as np
from flwr.client import ClientApp, NumPyClient
from flwr.client.mod import secaggplus_mod
from flwr.common import Context
from ma_ids.config.settings import load_settings
from ma_ids.agents.traffic_monitor import TrafficMonitorAgent
from ma_ids.federated.site_privacy import epsilon_upper_bound, privatize_update


class PrivateDQNClient(NumPyClient):
    def __init__(self, site: int, cfg: dict):
        self.site = int(site)
        if not 0 <= self.site < 5:
            raise PermissionError('UNREGISTERED_SIMULATION_SITE')
        self.cfg = cfg
        folder = Path(os.environ['MA_IDS_SITE_DATA_ROOT']) / f'sim_site_{site}'
        if not folder.is_dir():
            raise FileNotFoundError(f'Local site directory missing: {folder}')
        self.X = np.load(folder / 'X.npy', mmap_mode='r')
        self.y = np.load(folder / 'y.npy', mmap_mode='r')
        if len(self.X) != len(self.y) or not len(self.X):
            raise ValueError('Invalid site-local training data')
        self.settings = load_settings()
        self.agent = TrafficMonitorAgent(self.settings)
        self.local_steps = int(cfg['local-steps'])
        self.rounds = int(cfg['num-server-rounds'])
        if self.local_steps < 1 or self.rounds < 1:
            raise ValueError('Invalid training budget')
        self.agent.begin_local_training(self.X, self.y,
                                        seed=int(cfg.get('seed', 42)) + site,
                                        planned_local_steps=self.local_steps * self.rounds)
        self.state_dir = Path(os.environ['MA_IDS_SITE_STATE_ROOT']) / f'sim_site_{site}'
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.ckpt = self.state_dir / 'dqn_latest.zip'
        if self.ckpt.is_file():
            # Reload policy, optimizer and timestep state for the next round.
            from stable_baselines3 import DQN
            self.agent.model = DQN.load(str(self.ckpt),
                                        env=self.agent.model.get_env(), device='cpu')
            if (self.state_dir / 'replay.pkl').is_file():
                self.agent.model.load_replay_buffer(str(self.state_dir / 'replay.pkl'))

    def get_parameters(self, config):
        raise RuntimeError('INITIAL_PARAMETERS_MUST_ORIGINATE_FROM_PUBLIC_SERVER_BOOTSTRAP')

    def fit(self, parameters, config):
        expected = self.agent.get_parameters()
        if len(parameters) != len(expected):
            raise ValueError('PARAMETER_COUNT_MISMATCH')
        checked = []
        for incoming, reference in zip(parameters, expected):
            a, r = np.asarray(incoming), np.asarray(reference)
            if a.shape != r.shape or a.dtype.kind != 'f' or not np.isfinite(a).all():
                raise ValueError('INVALID_GLOBAL_PARAMETERS')
            checked.append(a.astype(r.dtype, copy=True))
        # Budget is computed before training and checked every round.
        eps = epsilon_upper_bound(self.rounds,
                                  float(self.cfg['dp-noise-multiplier']),
                                  float(self.cfg['dp-delta']))
        if eps > float(self.cfg['dp-epsilon-cap']):
            raise RuntimeError(f'PRIVACY_BUDGET_EXCEEDED: ε={eps:.3f}')
        self.agent.set_parameters(checked)
        completed = self.agent.train_local(self.local_steps)
        if completed <= 0:
            raise RuntimeError('LOCAL_TRAINING_FAILED')
        local = self.agent.get_parameters()
        sanitized = privatize_update(
            local, checked,
            clip_norm=float(self.cfg['dp-clip-norm']),
            sigma=float(self.cfg['dp-noise-multiplier']),
        )
        # Client training state only; this file must not be accessible to the coordinator
        # in an actual multi-host deployment.
        self.agent.model.save(str(self.ckpt))
        self.agent.model.save_replay_buffer(str(self.state_dir / 'replay.pkl'))
        # Uniform site weight of 1; never expose private local record counts.
        return sanitized, 1, {}

    def evaluate(self, parameters, config):
        raise RuntimeError('EVALUATION_DISABLED_IN_PRIVATE_PROTOCOL')


def client_fn(context: Context):
    if os.environ.get('MA_IDS_SIMULATION_ONLY') != '1':
        raise RuntimeError('REAL_SITE_AUTHENTICATION_NOT_CONFIGURED')
    if int(context.node_config['num-partitions']) != 5:
        raise RuntimeError('EXACTLY_FIVE_PARTICIPANTS_REQUIRED')
    site = int(context.node_config['partition-id'])
    return PrivateDQNClient(site, dict(context.run_config)).to_client()


app = ClientApp(client_fn=client_fn, mods=[secaggplus_mod])
