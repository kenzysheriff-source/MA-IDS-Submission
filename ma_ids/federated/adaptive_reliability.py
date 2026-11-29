"""Validation-only adaptive weighting for compatible federated specialist models.

Weights apply ONLY among replicas of the SAME architecture/feature view.
No test labels, DP guarantee or cross-architecture model averaging.
"""
from __future__ import annotations

import numpy as np


def reliability_weights(base_sizes, validation_metrics, *, min_benign=20,
                        temperature=0.25, floor=0.05, prior=0.5):
    """Compute adaptive client weights using prior + validation reliability.

    Inputs: validation entries {'tp','fp','fn','tn'} for each client, all
    computed on preselected validation split. Size priors are sqrt(n) to
    avoid overwhelming minority-client validation evidence.
    Returns (normalized_weights, audit). Empty/unreliable validation
    falls back to uniform/sample-size weights and is disclosed.
    """
    sizes = np.asarray(base_sizes, dtype=float)
    if len(sizes) < 2 or not np.isfinite(sizes).all() or (sizes <= 0).any():
        raise ValueError("Need at least two positive, finite client sizes")
    if len(validation_metrics) != len(sizes):
        raise ValueError("One validation report per client required")
    if not (0 < temperature <= 10) or not (0 <= floor < 1 / len(sizes)):
        raise ValueError("Invalid temperature / minimum weight")
    if not 0 < prior <= 1:
        raise ValueError("Invalid smoothing prior")
    reliability, eligible, details = [], [], []
    for m in validation_metrics:
        if m is None:
            m = {}
        if any((k not in m or not isinstance(m[k], (int, float, np.number))
                or not np.isfinite(m[k]) or m[k] < 0)
               for k in ("tp", "fp", "fn", "tn")):
            eligible.append(False)
            reliability.append(prior)
            details.append({"eligible": False, "reason": "missing_confusion_counts"})
            continue
        tp, fp, fn, tn = (float(m[k]) for k in ("tp", "fp", "fn", "tn"))
        eligible_now = (fp + tn >= min_benign and tp + fn > 0)
        # Smoothed balanced accuracy; insensitive to severe class prevalence.
        tpr = (tp + prior) / (tp + fn + 2 * prior)
        tnr = (tn + prior) / (tn + fp + 2 * prior)
        val = 0.5 * (tpr + tnr)
        eligible.append(eligible_now)
        reliability.append(val if eligible_now else prior)
        details.append({"eligible": eligible_now, "tpr_smoothed": tpr,
                        "tnr_smoothed": tnr, "reliability": val})
    sizes_prior = np.sqrt(sizes)
    sizes_prior /= sizes_prior.sum()
    if not any(eligible):
        w = sizes_prior
        status = "no_eligible_validation_fallback_sqrt_size"
    else:
        rel = np.asarray(reliability)
        z = (rel - np.max(rel)) / temperature
        factors = np.exp(z)
        w = sizes_prior * factors
        w /= w.sum()
        w = floor + (1 - floor * len(w)) * w
        w /= w.sum()
        status = "adaptive_validation_balanced_accuracy"
    return w.tolist(), {
        "status": status, "reliability": reliability, "eligible": eligible,
        "validation_detail": details, "weights": w.tolist(),
        "uses_test_labels": False, "compatible_models_only": True,
        "privacy_accounting": "NONE",
    }
