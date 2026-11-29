"""Detection metrics from the confusion matrix (thesis Section 3.9, Table 3.7).

Precision, recall, FPR and F1 follow the formulas in Section 3.9 exactly.
Accuracy, balanced accuracy, MCC and PR-AUC are extra context: on heavily
imbalanced data (UNSW-NB15 raw is ~95% normal) plain accuracy hides
rare-attack failure, which the methodology says must not be masked
(Section 3.6, class-weighted evaluation).
"""
from __future__ import annotations

from typing import Optional

import numpy as np
from sklearn.metrics import average_precision_score


def _div(a: float, b: float) -> float:
    return float(a) / float(b) if b else 0.0


def detection_metrics(y_true: np.ndarray, y_pred: np.ndarray,
                      scores: Optional[np.ndarray] = None) -> dict:
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    tn = int(((y_pred == 0) & (y_true == 0)).sum())

    precision = _div(tp, tp + fp)
    recall = _div(tp, tp + fn)
    fpr = _div(fp, fp + tn)
    f1 = _div(2 * precision * recall, precision + recall)
    accuracy = _div(tp + tn, tp + fp + fn + tn)
    balanced = 0.5 * (recall + (1.0 - fpr))
    mcc_den = np.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = _div(tp * tn - fp * fn, mcc_den)

    out = {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn, "n": int(len(y_true)),
        "precision": precision, "recall": recall,
        "false_positive_rate": fpr, "f1": f1, "accuracy": accuracy,
        "balanced_accuracy": balanced, "mcc": mcc, "pr_auc": None,
    }
    if scores is not None and 0 < y_true.sum() < len(y_true):
        out["pr_auc"] = float(average_precision_score(y_true, scores))
    return out
