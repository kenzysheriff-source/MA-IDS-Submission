"""Auditable diagnostics for time-causal frozen LANL communication.

Consumes original per-view native predictions. Target labels are used solely
for evaluation, never to choose a message or alter target predictions.
"""
from __future__ import annotations

from pathlib import Path
import json

import numpy as np
import pandas as pd

from ma_ids.integration.lanl_frozen_communication_ablation_v1 import (
    frozen_relay, evaluate_pair, sha256,
)


def diagnose_frame(paired: pd.DataFrame) -> dict:
    if paired.empty or paired[['window','entity']].duplicated().any():
        raise ValueError('Empty or duplicate target cohort')
    labels = paired['label'].to_numpy()
    received = paired['message_received'].to_numpy().astype(bool)
    added = ((paired['on'] == 1) & (paired['off'] == 0)).to_numpy()
    if not np.array_equal(added, received & (paired['off'].to_numpy() == 0)):
        raise ValueError('Message delivery not the sole ON/OFF difference')
    positive = labels == 1
    return {
        'n_target_windows': len(paired),
        'n_target_positives': int(positive.sum()),
        'n_source_available': int(paired['source_available'].sum()),
        'n_delivered_positive_messages': int(received.sum()),
        'n_messages_to_positive_target_windows': int((received & positive).sum()),
        'n_messages_to_benign_target_windows': int((received & ~positive).sum()),
        'n_added_alerts': int(added.sum()),
        'n_true_positives_recovered': int((added & positive).sum()),
        'n_false_positives_added': int((added & ~positive).sum()),
        'positive_target_window_message_coverage': (
            float((received & positive).sum() / positive.sum()) if positive.any() else None
        ),
        'on_off': evaluate_pair(paired),
        'limitations': (
            'Attribution is limited to same-host, previous-hour native LANL A2C alerts. '
            'Benchmark labels may miss true hostile events; this is not cross-segment '
            'or five-original-specialist evidence.'
        ),
    }


def diagnose_run(root: Path, *, seeds=(42, 43, 44), mode='federated', budget=100):
    root = Path(root)
    report_path = root / 'report.json'
    if not report_path.is_file():
        raise FileNotFoundError(report_path)
    meta = json.loads(report_path.read_text())
    proto = meta.get('protocol', {})
    if meta.get('schema') != 'maids_lanl_shared_run_v2' or not proto.get('paired_window_exports') or meta.get('smoke_run'):
        raise ValueError('Full LANL native exported-prediction run is required')
    if mode not in ('federated', 'local_only', 'central_rf'):
        raise ValueError('Unknown native mode')
    if not set(seeds).issubset(set(proto.get('seeds', []))):
        raise ValueError('Unexecuted seed')
    if budget not in proto.get('alert_budgets_per_day', []):
        raise ValueError('Unexecuted budget')
    result = {
        'schema': 'maids_lanl_relay_diagnostics_v1',
        'source_run': str(root), 'source_report_sha256': sha256(report_path),
        'mode': mode, 'seeds': list(seeds), 'budget': budget,
        'analysis': 'unchanged_frozen_predictions_prior_hour_same_host',
        'results': [], 'source_files': [],
    }
    for seed in seeds:
        native = {}
        for view in ('host_flow', 'host_auth'):
            path = root / f'seed{seed}' / mode / f'paired_windows_{view}_b{budget}.parquet'
            if not path.is_file():
                raise FileNotFoundError(path)
            native[view] = pd.read_parquet(path)
            result['source_files'].append({'path': str(path), 'sha256': sha256(path)})
        paired = frozen_relay(native['host_flow'], native['host_auth'])
        detail = diagnose_frame(paired)
        detail['seed'] = seed
        result['results'].append(detail)
    return result
