"""Cohort-matched LANL adaptive FL comparison; never silently inner-join windows.

Reads genuine per-view test parquet from a NEW run with original validation
selected models. Sequentially loads one mode pair to limit memory.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from ma_ids.lanl_shared.paired_window_analysis import score, validate_frame


def _sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def compare_files(on_file: Path, off_file: Path, *, fpr_cap=.01):
    a = validate_frame(pd.read_parquet(on_file), 'adaptive')
    b = validate_frame(pd.read_parquet(off_file), 'comparator')
    if len(a) != len(b):
        raise ValueError('Different test cohort lengths')
    a = a.sort_values(['window','entity'],kind='stable').reset_index(drop=True)
    b = b.sort_values(['window','entity'],kind='stable').reset_index(drop=True)
    if not a[['window','entity']].equals(b[['window','entity']]):
        raise ValueError('Different test window IDs; no partial joins allowed')
    if not a['label'].equals(b['label']):
        raise ValueError('Ground-truth disagreement on matched windows')
    y = a['label'].to_numpy()
    pa = a['prediction'].to_numpy()
    pb = b['prediction'].to_numpy()
    m_a=score(y,pa);m_b=score(y,pb)
    pos=y==1
    dpos_on=int((pos & (pa==1) & (pb==0)).sum())
    dpos_off=int((pos & (pa==0) & (pb==1)).sum())
    correct_a=(pa==y); correct_b=(pb==y)
    correct_on=int((correct_a & ~correct_b).sum())
    correct_off=int((~correct_a & correct_b).sum())
    def delta(k):
        return m_a[k]-m_b[k] if m_a[k] is not None and m_b[k] is not None else None
    return {
      'matched_test_windows':len(y), 'test_positives':int(pos.sum()),
      'adaptive':m_a, 'comparator':m_b,
      'delta_recall':delta('recall'), 'delta_f1':delta('f1'),
      'delta_fpr':delta('fpr'),
      'adaptive_test_fpr_cap_met':m_a['fpr'] is not None and m_a['fpr'] <= fpr_cap,
      'comparator_test_fpr_cap_met':m_b['fpr'] is not None and m_b['fpr'] <= fpr_cap,
      'positive_on_only':dpos_on, 'positive_off_only':dpos_off,
      'positive_exact_mcnemar_p':float(binomtest(dpos_on,dpos_on+dpos_off,.5).pvalue)
         if dpos_on+dpos_off else 1.0,
      'correctness_on_only':correct_on,'correctness_off_only':correct_off,
      'correctness_exact_mcnemar_p':float(binomtest(correct_on,correct_on+correct_off,.5).pvalue)
         if correct_on+correct_off else 1.0,
      'on_sha256':_sha(on_file), 'comparator_sha256':_sha(off_file),
    }


def run(root: Path, *, seeds=(0,1,2,3,4), budget=100,
        views=('host_flow','user_auth','host_auth'),fpr_cap=.01):
    root=Path(root)
    report_path=root/'report.json'
    report=json.loads(report_path.read_text())
    protocol=report.get('protocol',{})
    if report.get('schema')!='maids_lanl_shared_run_v2' or report.get('smoke_run'):
        raise ValueError('Full LANL run required')
    if not protocol.get('paired_window_exports'):
        raise ValueError('Actual per-window inference exports required')
    if not set(seeds).issubset(protocol.get('seeds',[])) or budget not in protocol.get('alert_budgets_per_day',[]):
        raise ValueError('Unexecuted seed or budget')
    result={'schema':'maids_lanl_adaptive_training_paired_v1',
        'source_report_sha256':_sha(report_path),
        'source_run':str(root),'seeds':list(seeds),'budget':budget,
        'views':list(views), 'fpr_cap':fpr_cap,'comparisons':[],
        'limitations':['Training regimes differ; NOT pure message ON/OFF.',
          'LANL Louvain segments are not five original specialist agents.',
          'Seeds share incident populations and are not independent attack datasets.',
          'Existing previously examined LANL test partitions are exploratory.',
          'No DP guarantee for adaptive client validation weights.']}
    for seed in seeds:
        for view in views:
            a=root/f'seed{seed}'/'adaptive_federated'/f'paired_windows_{view}_b{budget}.parquet'
            if not a.is_file():raise FileNotFoundError(a)
            for mode in ('federated','local_only','central_rf'):
                b=root/f'seed{seed}'/mode/f'paired_windows_{view}_b{budget}.parquet'
                if not b.is_file():raise FileNotFoundError(b)
                comparison=compare_files(a,b,fpr_cap=fpr_cap)
                comparison.update({'seed':seed,'view':view,'against':mode})
                result['comparisons'].append(comparison)
    return result
