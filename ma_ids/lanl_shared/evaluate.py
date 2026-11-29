"""Training-set construction, validation-only thresholds, and incident-level scoring.

Protocol (fixed before looking at test data):
* Features: log1p of non-negative counts, then a StandardScaler fitted on the
  TRAIN split only. Hour-of-day sin/cos are passed through unscaled.
* RL training set: every train positive plus a seeded benign sample
  (`benign_per_positive` x positives). Validation and test are NEVER
  subsampled: metrics use every window in those splits.
* Checkpoint selection: a shuffled validation subset (all validation
  positives + benign) of at most `eval_chunk_size` rows.
* Alert threshold: chosen on the FULL validation split so validation FPR is
  at most `target_fpr` (alert when score > threshold). Test is untouched
  until every threshold is frozen.
* Incident detection: an incident counts as detected by an agent when that
  agent alerts on one of the incident's own entities (hosts/users from
  redteam.txt) between the incident's first window and its last window plus
  `grace_windows`. Time-to-detect = end of the first alerting window minus
  the time of the first red-team event (the alert is only available once
  its window closes).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

from ma_ids.evaluation.metrics import detection_metrics

UNSCALED = ("hour_sin", "hour_cos")
VIEW_INCIDENT_ENTITIES = {
    "host_flow": "hosts",
    "user_auth": "users",
    "host_auth": "source_hosts",
    # Combined rule: the same (window, host) flagged by BOTH host-keyed agents.
    "corroborated_hosts": "hosts",
    # Centralised baseline that joins flow + auth features per host-hour.
    "host_joined": "hosts",
}
AGENT_VIEWS = ("host_flow", "user_auth", "host_auth")


def corroborated_host_alerts(alert_frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    a = alert_frames["host_flow"][["window", "entity", "label"]]
    b = alert_frames["host_auth"][["window", "entity"]]
    return a.merge(b, on=["window", "entity"])


@dataclass
class Scaler:
    columns: list
    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, df: pd.DataFrame, columns: list) -> "Scaler":
        X = _log_counts(df, columns)
        std = X.std(axis=0)
        std[std == 0] = 1.0
        return cls(columns, X.mean(axis=0), std)

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        X = _log_counts(df, self.columns)
        keep = np.array([c in UNSCALED for c in self.columns])
        Z = (X - self.mean) / self.std
        Z[:, keep] = X[:, keep]
        return Z.astype(np.float32)


def _log_counts(df: pd.DataFrame, columns: list) -> np.ndarray:
    X = df[columns].to_numpy(dtype=np.float64, copy=True)
    for j, c in enumerate(columns):
        if c not in UNSCALED:
            X[:, j] = np.log1p(np.clip(X[:, j], 0, None))
    return X


def training_indices(labels: np.ndarray, benign_per_positive: int,
                     rng: np.random.Generator) -> np.ndarray:
    pos = np.flatnonzero(labels == 1)
    neg = np.flatnonzero(labels == 0)
    if not len(pos):
        raise ValueError("training split has no red-team positives")
    n_neg = min(len(neg), benign_per_positive * len(pos))
    idx = np.concatenate([pos, rng.choice(neg, size=n_neg, replace=False)])
    rng.shuffle(idx)
    return idx


def selection_indices(labels: np.ndarray, max_rows: int,
                      rng: np.random.Generator) -> np.ndarray:
    pos = np.flatnonzero(labels == 1)
    neg = np.flatnonzero(labels == 0)
    if not len(pos):
        raise ValueError("validation split has no red-team positives")
    pos = pos[:max_rows // 2] if len(pos) > max_rows // 2 else pos
    n_neg = min(len(neg), max_rows - len(pos))
    idx = np.concatenate([pos, rng.choice(neg, size=n_neg, replace=False)])
    rng.shuffle(idx)
    return idx


def calibrate_threshold(scores: np.ndarray, labels: np.ndarray, target_fpr: float) -> dict:
    if not 0 < target_fpr < 1:
        raise ValueError("target_fpr must be in (0, 1)")
    benign = np.sort(scores[labels == 0])
    if not len(benign):
        raise ValueError("validation split has no benign windows")
    k = int(np.floor(target_fpr * len(benign)))       # benign windows allowed above
    thr = float(benign[len(benign) - k - 1])
    alerts = scores > thr
    return {"threshold": thr, "target_fpr": target_fpr,
            "validation": detection_metrics(labels, alerts.astype(int), scores),
            "selection_source": "full_validation_split"}


def window_metrics(scores: np.ndarray, labels: np.ndarray, threshold: float) -> dict:
    return detection_metrics(labels, (scores > threshold).astype(int), scores)


# --------------------------------------------------------------------------
# Incident level
# --------------------------------------------------------------------------
def first_alerts(alerts: pd.DataFrame, incidents: list[dict], view: str,
                 window_seconds: int, grace_windows: int) -> dict[int, Optional[int]]:
    """incident_id -> first alerting window of `view` on the incident's entities."""
    by_entity = {e: g["window"].to_numpy() for e, g in alerts.groupby("entity")}
    out = {}
    for inc in incidents:
        lo = inc["start_time"] // window_seconds
        hi = inc["end_time"] // window_seconds + grace_windows
        best = None
        for e in inc[VIEW_INCIDENT_ENTITIES[view]]:
            w = by_entity.get(e)
            if w is None:
                continue
            w = w[(w >= lo) & (w <= hi)]
            if len(w):
                best = int(w.min()) if best is None else min(best, int(w.min()))
        out[inc["incident_id"]] = best
    return out


def incident_report(incidents: list[dict], firsts: dict[str, dict],
                    window_seconds: int) -> dict:
    """Per-agent rules, `any_agent` (OR of the agents) and any combined views."""
    def ttd(inc, w):
        return None if w is None else (w + 1) * window_seconds - inc["start_time"]

    agents = [v for v in firsts if v in AGENT_VIEWS]
    rows = []
    for inc in incidents:
        per = {v: firsts[v][inc["incident_id"]] for v in firsts}
        hits = [per[v] for v in agents if per[v] is not None]
        rows.append({
            "incident_id": inc["incident_id"], "multi_stage": inc["multi_stage"],
            "n_events": inc["n_events"],
            "cross_segment": inc.get("segments_spanned", 1) >= 2,
            **{f"{v}_ttd_s": ttd(inc, w) for v, w in per.items()},
            "any_agent_ttd_s": ttd(inc, min(hits) if hits else None),
            "agents_alerting": len(hits),
        })
    detail = pd.DataFrame(rows)

    def summarise(col: str) -> dict:
        got = detail[col].dropna()
        ms = detail[detail["multi_stage"]][col]
        cs = detail[detail["cross_segment"]][col]
        return {"incident_recall": round(len(got) / len(detail), 4) if len(detail) else None,
                "multi_stage_recall": round(float(ms.notna().mean()), 4) if len(ms) else None,
                "cross_segment_recall": round(float(cs.notna().mean()), 4) if len(cs) else None,
                "detected": int(len(got)), "incidents": int(len(detail)),
                "median_ttd_s": float(got.median()) if len(got) else None,
                "mean_ttd_s": float(got.mean()) if len(got) else None}

    rules = {v: summarise(f"{v}_ttd_s") for v in firsts}
    if agents:
        rules["any_agent"] = summarise("any_agent_ttd_s")
    return {"rules": rules, "detail": detail.to_dict(orient="records")}


def false_alert_volume(alert_frames: dict[str, pd.DataFrame], test_days: float) -> dict:
    """Benign-window alerts per test day, per agent and per combined view.

    Pass `corroborated_hosts` (from corroborated_host_alerts) to count
    (window, host) pairs flagged by BOTH host-keyed agents. User-keyed
    Behaviour Analyst alerts cannot be joined to hosts without extra linkage
    data, so they join only the `any_agent` (OR) rule.
    """
    out = {}
    benign = {v: f[f["label"] == 0] for v, f in alert_frames.items()}
    for v, f in benign.items():
        out[v] = round(len(f) / test_days, 2)
    if any(v in AGENT_VIEWS for v in benign):
        out["any_agent"] = round(sum(len(benign[v]) for v in benign if v in AGENT_VIEWS)
                                 / test_days, 2)
    return out


# --------------------------------------------------------------------------
# Uncertainty over test incidents
# --------------------------------------------------------------------------
def bootstrap_recall(detected: np.ndarray, n_boot: int = 5000, seed: int = 0) -> dict:
    """detected: per-incident detection rate (0..1, e.g. fraction of seeds).

    Seeds only capture training randomness; resampling incidents captures
    which attacks happened to be in the test period. Percentile 95% CI.
    """
    d = np.asarray(detected, dtype=float)
    if not len(d):
        return {"recall": None, "ci95": [None, None], "incidents": 0}
    rng = np.random.default_rng(seed)
    boots = d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(axis=1)
    return {"recall": float(d.mean()),
            "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
            "incidents": int(len(d))}


def paired_bootstrap_difference(a: np.ndarray, b: np.ndarray, n_boot: int = 5000,
                                seed: int = 0) -> dict:
    """Recall(a) - Recall(b) on the SAME incidents, resampled together."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if len(a) != len(b) or not len(a):
        raise ValueError("paired comparison needs the same non-empty incident list")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n_boot, len(a)))
    diffs = a[idx].mean(axis=1) - b[idx].mean(axis=1)
    p = 2 * min((diffs <= 0).mean(), (diffs >= 0).mean())
    return {"difference": float(a.mean() - b.mean()),
            "ci95": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))],
            "bootstrap_p_two_sided": float(min(1.0, p))}
