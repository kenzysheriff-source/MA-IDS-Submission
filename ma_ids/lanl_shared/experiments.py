"""Building blocks for the Chapter 3 experiments on the LANL shared scenario.

    EXP-A  RQ1 + RQ5   MA-IDS vs centralised baselines (Table 3.5); collaboration
                        ablation (isolated agents / coordinator / two-way sharing)
    EXP-B  RQ2         early detection: detection latency vs a conventional
                        threshold IDS, pre-alert detection rate, threat hunting
    EXP-C  RQ3         federated vs pooled training of the same agents, epsilon
                        frontier, equivalence test, communication, Byzantine agent
    EXP-D  RQ4         learning curves, online adaptation vs static under drift

This module holds the parts that do not depend on the runner: statistics,
row-level metrics, the threshold baseline, the threat-hunting agent, two-way
context sharing, drift injection and the validation pseudo-split used to tune
online learning without touching test data.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd
from scipy import stats as sps
from sklearn.metrics import average_precision_score

from ma_ids.lanl_shared.evaluate import VIEW_INCIDENT_ENTITIES
from ma_ids.lanl_shared.modes import sample_training

W = 3600


# --------------------------------------------------------------------------
# Statistics (Section 3.10, Table 3.8)
# --------------------------------------------------------------------------
def paired_tests(a, b) -> dict:
    """a, b: paired measurements (e.g. one per seed). Tests mean(b - a) != 0.

    Paired t-test and Wilcoxon signed-rank (alpha 0.05), Cohen's d_z for the
    paired difference. With few pairs the Wilcoxon test cannot reach p < 0.05
    (n = 5 gives a minimum two-sided p of 0.0625); that is reported, not hidden.
    """
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = ~(np.isnan(a) | np.isnan(b))
    a, b = a[ok], b[ok]
    d = b - a
    out = {"n": int(len(d)), "mean_a": _f(a.mean()) if len(a) else None,
           "mean_b": _f(b.mean()) if len(b) else None,
           "mean_diff": _f(d.mean()) if len(d) else None,
           "t_p": None, "wilcoxon_p": None, "cohens_dz": None}
    if len(d) < 2:
        return out
    sd = d.std(ddof=1)
    if sd > 0:
        out["t_p"] = _f(sps.ttest_rel(b, a).pvalue)
        out["cohens_dz"] = _f(d.mean() / sd)
    elif d.mean() != 0:
        out["t_p"] = 0.0
    if np.any(d != 0):
        try:
            out["wilcoxon_p"] = _f(sps.wilcoxon(b, a, zero_method="zsplit").pvalue)
        except ValueError:
            pass
    else:
        out["t_p"] = out["wilcoxon_p"] = 1.0
    return out


def tost_paired(reference, candidate, margin: float) -> dict:
    """Two one-sided paired t-tests: is |mean(candidate - reference)| < margin?

    H2 is supported (equivalence shown) when p_tost < 0.05.
    """
    r, c = np.asarray(reference, float), np.asarray(candidate, float)
    d = c - r
    n = len(d)
    out = {"n": n, "margin": margin, "mean_diff": _f(d.mean()) if n else None,
           "p_lower": None, "p_upper": None, "p_tost": None, "equivalent": None}
    if n < 2:
        return out
    se = d.std(ddof=1) / np.sqrt(n)
    if se == 0:
        inside = abs(d.mean()) < margin
        out.update(p_lower=0.0 if inside else 1.0, p_upper=0.0 if inside else 1.0,
                   p_tost=0.0 if inside else 1.0, equivalent=bool(inside))
        return out
    t_lo = (d.mean() + margin) / se          # H0: diff <= -margin
    t_hi = (d.mean() - margin) / se          # H0: diff >= +margin
    p_lo = float(sps.t.sf(t_lo, n - 1))
    p_hi = float(sps.t.cdf(t_hi, n - 1))
    p = max(p_lo, p_hi)
    out.update(p_lower=_f(p_lo), p_upper=_f(p_hi), p_tost=_f(p), equivalent=bool(p < 0.05))
    return out


def _f(x) -> Optional[float]:
    return None if x is None or not np.isfinite(x) else round(float(x), 6)


# --------------------------------------------------------------------------
# Row-level confusion-matrix metrics (Section 3.9)
# --------------------------------------------------------------------------
def row_metrics(labels: np.ndarray, alerts: np.ndarray, scores: Optional[np.ndarray]) -> dict:
    y = np.asarray(labels).astype(bool)
    a = np.asarray(alerts).astype(bool)
    tp = int((y & a).sum()); fp = int((~y & a).sum())
    fn = int((y & ~a).sum()); tn = int((~y & ~a).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else None
    f1 = (2 * prec * rec / (prec + rec)) if rec and prec + rec else 0.0
    ap = None
    if scores is not None and y.any() and (~y).any():
        ap = float(average_precision_score(y, np.nan_to_num(np.asarray(scores, float), neginf=-1e30, posinf=1e30)))
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": round(prec, 6),
            "recall": None if rec is None else round(rec, 6), "f1": round(f1, 6),
            "fpr": round(fp / (fp + tn), 8) if fp + tn else None,
            "accuracy": round((tp + tn) / max(1, tp + fp + fn + tn), 8),
            "pr_auc": None if ap is None else round(ap, 6)}


def daily_series(windows: np.ndarray, labels: np.ndarray, alerts: np.ndarray) -> list[dict]:
    df = pd.DataFrame({"day": np.asarray(windows) // 24, "y": np.asarray(labels).astype(int),
                       "a": np.asarray(alerts).astype(int)})
    df["tp"] = df["y"] & df["a"]
    g = df.groupby("day").agg(rows=("y", "size"), positives=("y", "sum"), alerts=("a", "sum"),
                              tp=("tp", "sum"))
    out = []
    for day, r in g.iterrows():
        fp = int(r["alerts"] - r["tp"])
        neg = int(r["rows"] - r["positives"])
        out.append({"day": int(day), "rows": int(r["rows"]), "positives": int(r["positives"]),
                    "alerts": int(r["alerts"]), "tp": int(r["tp"]), "fp": fp,
                    "precision": round(r["tp"] / r["alerts"], 6) if r["alerts"] else None,
                    "recall": round(r["tp"] / r["positives"], 6) if r["positives"] else None,
                    "fpr": round(fp / neg, 8) if neg else None})
    return out


# --------------------------------------------------------------------------
# Incident-level detection over any mix of alert frames
# --------------------------------------------------------------------------
def earliest_detection(frames: dict, incidents: list[dict], grace_windows: int = 2,
                       window_seconds: int = W) -> list:
    """frames: key -> (view, DataFrame(window, entity)). Earliest alert window per
    incident over all frames (entities matched as in evaluate.first_alerts)."""
    by = []
    for view, f in frames.values():
        if f is None or not len(f):
            continue
        by.append((view, {e: g["window"].to_numpy() for e, g in f.groupby("entity")}))
    out = []
    for inc in incidents:
        lo = inc["start_time"] // window_seconds
        hi = inc["end_time"] // window_seconds + grace_windows
        best = None
        for view, ent in by:
            for e in inc[VIEW_INCIDENT_ENTITIES[view]]:
                w = ent.get(e)
                if w is None:
                    continue
                w = w[(w >= lo) & (w <= hi)]
                if len(w):
                    best = int(w.min()) if best is None else min(best, int(w.min()))
        out.append(None if best is None else (best + 1) * window_seconds - inc["start_time"])
    return out


def incident_summary(ttd: list, incidents: list[dict]) -> dict:
    got = [t for t in ttd if t is not None]
    ms = [t for t, i in zip(ttd, incidents) if i.get("multi_stage")]
    cs = [t for t, i in zip(ttd, incidents) if i.get("segments_spanned", 1) >= 2]
    rate = lambda xs: round(sum(t is not None for t in xs) / len(xs), 4) if xs else None
    return {"incident_recall": rate(ttd), "detected": len(got), "incidents": len(ttd),
            "multi_stage_recall": rate(ms), "cross_segment_recall": rate(cs),
            "median_ttd_s": float(np.median(got)) if got else None,
            "ttd_s": ttd}


def latency_vs_reference(ttd_sys: list, ttd_ref: list) -> dict:
    """RQ2: detection latency delta t = T_alert(MA-IDS) - T_alert(conventional).

    Negative = MA-IDS earlier. Pre-alert detection: MA-IDS detects and the
    conventional IDS either has not alerted yet or never alerts.
    """
    pairs = [(s, r) for s, r in zip(ttd_sys, ttd_ref)]
    both = [(s - r) for s, r in pairs if s is not None and r is not None]
    pre = [s is not None and (r is None or s < r) for s, r in pairs]
    det = [s is not None for s, _ in pairs]
    return {"incidents": len(pairs),
            "pre_alert_detections": int(sum(pre)),
            "pre_alert_rate": round(sum(pre) / len(pairs), 4) if pairs else None,
            "pre_alert_rate_of_detected": round(sum(pre) / sum(det), 4) if sum(det) else None,
            "both_detected": len(both),
            "median_delta_t_s": float(np.median(both)) if both else None,
            "delta_t_s": [None if s is None or r is None else s - r for s, r in pairs],
            "only_system": int(sum(s is not None and r is None for s, r in pairs)),
            "only_reference": int(sum(s is None and r is not None for s, r in pairs))}


# --------------------------------------------------------------------------
# Conventional threshold IDS (stand-in for Snort: LANL has no packets)
# --------------------------------------------------------------------------
def threshold_scores(X: np.ndarray) -> np.ndarray:
    """Static per-feature thresholds: a row alerts when any count feature leaves
    its normal range. Features are log1p-standardised on train benign-dominated
    data, so max_j z_j is the classic 'k-sigma on any counter' rule; the alert
    budget sets k."""
    return np.max(X, axis=1).astype(np.float64)


# --------------------------------------------------------------------------
# RQ2: autonomous threat hunting (hypothesis-driven, MITRE ATT&CK playbooks)
# --------------------------------------------------------------------------
PLAYBOOKS = {
    "T1021 Remote Services": ("host_auth", {"new_edges": 1.0, "distinct_dst": 1.0,
                                            "network_out": 0.5}),
    "T1021.001 Remote Desktop Protocol": ("host_auth", {"remote_interactive_out": 1.0,
                                                        "distinct_dst": 0.5}),
    "T1550.002 Pass the Hash": ("host_auth", {"ntlm_out": 1.0, "network_out": 0.5,
                                              "new_edges": 0.5}),
    "T1078 Valid Accounts": ("user_auth", {"new_dst_computers": 1.0,
                                           "distinct_dst_computers": 1.0,
                                           "distinct_src_computers": 0.5}),
    "T1110 Brute Force": ("user_auth", {"fail_count": 1.0, "auth_count": 0.25}),
    "T1046 Network Service Discovery": ("host_flow", {"out_distinct_dport": 1.0,
                                                      "out_distinct_dst": 1.0}),
}


def playbook_scores(view_X: np.ndarray, columns: list, weights: dict) -> Optional[np.ndarray]:
    idx = {c: i for i, c in enumerate(columns)}
    use = [(idx[c], w) for c, w in weights.items() if c in idx]
    if not use:
        return None
    s = np.zeros(len(view_X))
    for i, w in use:
        s += w * view_X[:, i]
    return s


@dataclass
class ThreatHunter:
    """Thompson-sampling bandit over ATT&CK hunting playbooks.

    Each hour the hunter picks one hypothesis (arm), investigates the top
    `per_hour` entities that hypothesis ranks highest (skipping entities it
    investigated in the last `cooldown` hours), and the analyst's verdict on
    each investigated entity is the reward. It is proactive: it does not wait
    for any detector to alert. Priors are learned on the validation period.
    """
    arms: list
    per_hour: int = 2
    cooldown: int = 6
    seed: int = 0
    alpha: dict = field(default_factory=dict)
    beta: dict = field(default_factory=dict)
    usage: dict = field(default_factory=dict)

    def __post_init__(self):
        self.rng = np.random.default_rng(self.seed)
        for a in self.arms:
            self.alpha.setdefault(a, 1.0)
            self.beta.setdefault(a, 1.0)
            self.usage.setdefault(a, 0)

    def choose(self) -> str:
        draws = {a: self.rng.beta(self.alpha[a], self.beta[a]) for a in self.arms}
        return max(draws, key=draws.get)

    def update(self, arm: str, hits: int, misses: int) -> None:
        self.alpha[arm] += hits
        self.beta[arm] += misses
        self.usage[arm] += hits + misses

    def run(self, hour_data: dict, windows: range, learn: bool = True) -> pd.DataFrame:
        """hour_data: arm -> (view, window array, entity-name array, label array, score array).
        Returns the investigations: window, view, entity, label, arm."""
        idx = {}
        for arm, (view, w, ent, y, s) in hour_data.items():
            order = np.argsort(w, kind="stable")
            ws = w[order]
            starts = np.searchsorted(ws, np.arange(windows.start, windows.stop + 1))
            idx[arm] = (view, order, starts, ent, y, s)
        recent: dict = {}
        rows = []
        for h in windows:
            arm = self.choose()
            view, order, starts, ent, y, s = idx[arm]
            lo, hi = starts[h - windows.start], starts[h - windows.start + 1]
            cand = order[lo:hi]
            hits = misses = 0
            if len(cand):
                cand = cand[np.argsort(-s[cand], kind="stable")]
                taken = 0
                for i in cand:
                    key = (view, ent[i])
                    if recent.get(key, -10 ** 9) > h - self.cooldown:
                        continue
                    recent[key] = h
                    rows.append((h, view, ent[i], int(y[i]), arm))
                    hits += int(y[i]); misses += 1 - int(y[i])
                    taken += 1
                    if taken >= self.per_hour:
                        break
            if learn:
                self.update(arm, hits, misses)
        return pd.DataFrame(rows, columns=["window", "view", "entity", "label", "arm"])

    def posterior(self) -> dict:
        return {a: {"alpha": self.alpha[a], "beta": self.beta[a],
                    "mean_hit_rate": round(self.alpha[a] / (self.alpha[a] + self.beta[a]), 6),
                    "investigations": self.usage[a]} for a in self.arms}


# --------------------------------------------------------------------------
# RQ5: two-way sharing - every agent receives the other agents' broadcasts
# --------------------------------------------------------------------------
CONTEXT_FEATURES = ["own", "peer_a", "peer_b", "has_a", "has_b"]


def context_frames(ranks: dict, pairs: pd.DataFrame) -> dict:
    """ranks: view -> DataFrame(window, entity, rank) (row order = view rows).

    host_flow (TM):  own TM rank, LM rank of the same host-hour, highest BA rank
                     of accounts that logged in from that host in that hour
    host_auth (LM):  own LM rank, TM rank, highest linked BA rank
    user_auth (BA):  own BA rank, highest TM and LM rank over the hosts the
                     account logged in from in that hour
    Only ranks travel (via the coordinator), never telemetry.
    """
    tm = ranks["host_flow"].rename(columns={"entity": "host", "rank": "tm"})
    lm = ranks["host_auth"].rename(columns={"entity": "host", "rank": "lm"})
    ba = ranks["user_auth"].rename(columns={"entity": "user", "rank": "ba"})
    p = pairs[["window", "user", "host"]].astype(np.int64)
    ba_host = (p.merge(ba, on=["window", "user"], how="inner")
               .groupby(["window", "host"], as_index=False)["ba"].max())
    host_tm = p.merge(tm, on=["window", "host"], how="inner").groupby(
        ["window", "user"], as_index=False)["tm"].max()
    host_lm = p.merge(lm, on=["window", "host"], how="inner").groupby(
        ["window", "user"], as_index=False)["lm"].max()

    def build(own, own_col, a, a_col, b, b_col, key):
        df = own.merge(a, on=["window", key], how="left").merge(b, on=["window", key], how="left")
        return pd.DataFrame({"own": df[own_col].to_numpy(float),
                             "peer_a": df[a_col].fillna(0.0).to_numpy(float),
                             "peer_b": df[b_col].fillna(0.0).to_numpy(float),
                             "has_a": df[a_col].notna().to_numpy(float),
                             "has_b": df[b_col].notna().to_numpy(float)})

    return {"host_flow": build(tm, "tm", lm, "lm", ba_host, "ba", "host"),
            "host_auth": build(lm, "lm", tm, "tm", ba_host, "ba", "host"),
            "user_auth": build(ba, "ba", host_tm, "tm", host_lm, "lm", "user")}


def train_context_agent(agent_cls, settings, X: np.ndarray, y: np.ndarray, seed: int,
                        benign_per_positive: int, timesteps: Optional[int] = None):
    rng = np.random.default_rng(seed)
    idx = sample_training(y, benign_per_positive, 2000, rng)
    if timesteps:
        settings.agents.traffic_monitor.total_timesteps = int(timesteps)
    agent = agent_cls(settings)
    agent.train(X[idx], y[idx], X[idx][:1], y[idx][:1], seed, best_checkpoint_path=None)
    return agent


# --------------------------------------------------------------------------
# RQ4: concept drift and validation-only tuning of online learning
# --------------------------------------------------------------------------
def inject_drift(views: dict, split: str, segment: int, from_window: int, shift: float,
                 view_names=None) -> dict:
    """Copy of `views` where rows of one segment, from `from_window` on, have
    every standardised feature shifted up by `shift` standard deviations
    (e.g. new software / remote-work shift doubling activity in that segment).
    Labels are unchanged; only the eval split is touched."""
    out = dict(views)
    for v in (view_names or list(views)):
        d = dict(views[v][split])
        m = (d["segment"] == segment) & (d["window"] >= from_window)
        X = d["X"].copy()
        X[m] += np.float32(shift)
        d["X"] = X
        out[v] = dict(views[v]) | {split: d}
    return out


def validation_pseudo_split(man: dict, views: dict, incidents: list[dict], frac: float = 0.6):
    """Re-label the validation period as validation (first `frac`) + test (rest),
    so online-learning settings can be chosen without looking at test data."""
    b = man["boundaries"]
    cut = int(b["validation_start"] + frac * (b["test_start"] - b["validation_start"]))
    cut -= cut % W
    man2 = dict(man)
    man2["boundaries"] = dict(b) | {"test_start": cut, "holdout_start": b["test_start"]}
    cw = cut // W
    v2 = {}
    for v, d in views.items():
        va = d["validation"]
        early = va["window"] < cw
        sub = lambda m: {k: arr[m] for k, arr in va.items()}
        v2[v] = dict(d) | {"validation": sub(early), "test": sub(~early)}
    inc2 = []
    for inc in incidents:
        if inc["split"] != "validation":
            continue
        i2 = dict(inc)
        i2["split"] = "validation" if inc["start_time"] < cut else "test"
        inc2.append(i2)
    return man2, v2, inc2
