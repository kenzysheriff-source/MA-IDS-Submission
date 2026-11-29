"""Five-site DQN SecAgg+ coordinator with conservative client-level DP policy.

SecAgg+ masks updates; local Gaussian mechanism bounds the contribution of
one entire site under replacement adjacency. Does NOT give record-level DP.
"""
from __future__ import annotations
import os
from pathlib import Path
import numpy as np
from flwr.common import Context, ndarrays_to_parameters
from flwr.server import Grid, LegacyContext, ServerApp, ServerConfig
from flwr.server.strategy import FedAvg
from flwr.server.workflow import DefaultWorkflow, SecAggPlusWorkflow
from ma_ids.federated.site_privacy import epsilon_upper_bound

app = ServerApp()

@app.main()
def main(grid: Grid, context: Context) -> None:
    cfg = dict(context.run_config)
    rounds = int(cfg['num-server-rounds'])
    sigma = float(cfg['dp-noise-multiplier'])
    delta = float(cfg['dp-delta'])
    cap = float(cfg['dp-epsilon-cap'])
    eps = epsilon_upper_bound(rounds, sigma, delta)
    if eps > cap:
        raise RuntimeError(f'PRIVACY_BUDGET_EXCEEDED: ε={eps:.3f} > {cap}')
    if int(cfg['num-shares']) != 5 or int(cfg['reconstruction-threshold']) < 3:
        raise RuntimeError('SECAGG_POLICY_REQUIRES_FIVE_SHARES_AND_THRESHOLD_AT_LEAST_THREE')
    if int(cfg['max-weight']) != 1:
        raise RuntimeError('UNIFORM_SITE_WEIGHT_REQUIRED')
    bootstrap = Path(os.environ['MA_IDS_PUBLIC_BOOTSTRAP'])
    with np.load(bootstrap) as data:
        initial = [data[f'arr_{i}'] for i in range(len(data.files))]
    if not initial or not all(np.isfinite(x).all() for x in initial):
        raise RuntimeError('INVALID_PUBLIC_BOOTSTRAP')
    strategy = FedAvg(
        fraction_fit=1.0, min_fit_clients=5, min_available_clients=5,
        fraction_evaluate=0.0, min_evaluate_clients=0,
        initial_parameters=ndarrays_to_parameters(initial),
    )
    legacy = LegacyContext(
        context=context, config=ServerConfig(num_rounds=rounds),
        strategy=strategy,
    )
    fit = SecAggPlusWorkflow(num_shares=5,
                             reconstruction_threshold=int(cfg['reconstruction-threshold']),
                             max_weight=1)
    workflow = DefaultWorkflow(fit_workflow=fit)
    print(f'MA_IDS_SITE_LEVEL_DP_RDP_BOUND: epsilon<={eps:.4f}, delta={delta}; '
          'NOT record-level DP; NOT physical site isolation')
    workflow(grid, legacy)
