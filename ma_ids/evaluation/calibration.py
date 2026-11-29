"""Decision-threshold calibration on VALIDATION scores only.

An RL agent's own policy flags when its score crosses a fixed point (DQN:
Q(FLAG)-Q(ALLOW) > 0, PPO: P(FLAG) >= 0.5). With asymmetric rewards that
point can sit far from where a reader would want the false-alarm rate. This
module picks a different cut-off from validation scores according to a
config rule, so it can then be applied ONCE to the test set. It never sees
test data. Results must be reported as post-hoc calibration, separate from
the agent's default-threshold result.
"""
from __future__ import annotations

import numpy as np


def sweep(y: np.ndarray, scores: np.ndarray, thresholds: np.ndarray) -> dict:
    """Confusion counts for `pred = score >= t`, for every t (vectorised)."""
    y = np.asarray(y).astype(int)
    order = np.argsort(scores, kind="stable")
    s_sorted, y_sorted = np.asarray(scores)[order], y[order]
    cum_pos = np.concatenate([[0], np.cumsum(y_sorted)])
    below = np.searchsorted(s_sorted, thresholds, side="left")   # count with score < t
    pos, neg = int(y.sum()), int(len(y) - y.sum())
    fn = cum_pos[below]
    tn = below - fn
    tp, fp = pos - fn, neg - tn
    with np.errstate(divide="ignore", invalid="ignore"):
        recall = np.where(pos > 0, tp / max(pos, 1), 0.0)
        fpr = np.where(neg > 0, fp / max(neg, 1), 0.0)
        precision = np.where(tp + fp > 0, tp / np.maximum(tp + fp, 1), 0.0)
        f1 = np.where(2 * tp + fp + fn > 0, 2 * tp / np.maximum(2 * tp + fp + fn, 1), 0.0)
    return {"threshold": thresholds, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "recall": recall, "fpr": fpr, "precision": precision, "f1": f1}


def candidate_thresholds(scores: np.ndarray, n: int, include: float) -> np.ndarray:
    qs = np.quantile(np.asarray(scores, dtype=float), np.linspace(0.0, 1.0, int(n)))
    return np.unique(np.concatenate([qs, [float(include)]]))


def choose_threshold(y_val: np.ndarray, s_val: np.ndarray, rule: str,
                     target_fpr: float, n_candidates: int, default_threshold: float):
    """Return (threshold, sweep_dict). Uses validation data only."""
    cands = candidate_thresholds(s_val, n_candidates, default_threshold)
    sw = sweep(y_val, s_val, cands)
    if rule == "max_f1":
        best = int(np.argmax(sw["f1"]))          # first maximum = lowest threshold
    elif rule == "max_recall_at_fpr":
        ok = np.where(sw["fpr"] <= target_fpr)[0]
        if len(ok) == 0:
            raise ValueError(f"no candidate threshold reaches validation FPR <= {target_fpr}")
        top = sw["recall"][ok].max()
        if top <= 0:
            raise ValueError(f"no threshold with validation FPR <= {target_fpr} detects any attack")
        best = int(ok[sw["recall"][ok] == top][-1])   # highest threshold among ties
    else:
        raise ValueError(f"unknown calibration rule: {rule}")
    return float(cands[best]), sw
