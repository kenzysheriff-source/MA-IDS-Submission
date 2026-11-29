"""Proposal-methodology components for the LANL shared scenario.

Implements the parts of the MA-IDS methodology that the first comparison
(run v3) left out:

1. Personalised federated learning - FedAvg per specialist across segments,
   then a short fine-tune of the global model on each segment's own data
   (the Federated Coordinator adapting the shared model to each agent).
2. Communicating agents - a coordinator agent (DQN) that decides per
   host-hour from the specialists' broadcast risk: the Traffic Monitor and
   Lateral Movement scores of that host, the highest Behaviour Analyst score
   of any account that logged in FROM that host in the same hour, and the
   same three signals over the previous three hours. Scores are shared as
   ranks (comparable across agents and segments), never raw telemetry.
3. Online adaptation with analyst feedback - prequential, day by day: score
   a day, the analyst labels ONLY the alerts raised, every model continues
   learning from that feedback, and the next day's alert threshold is reset
   from the previous day's scores so the system keeps to its alert budget
   (label-free). Baselines get exactly the same feedback and budget control.
4. epsilon-accuracy frontier - several DP noise levels for the federated runs.

Everything is fitted on train or validation; test and holdout are only scored.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from stable_baselines3.common.monitor import Monitor

from ma_ids.agents.environment import DetectionEnv
from ma_ids.agents.traffic_monitor import TrafficMonitorAgent
from ma_ids.federated.aggregation import fedavg
from ma_ids.federated.site_privacy import epsilon_upper_bound, privatize_update
from ma_ids.lanl_shared.modes import sample_training

HOST_VIEWS = ("host_flow", "host_auth")
LAGS = (1, 2, 3)


# --------------------------------------------------------------------------
# Model wrappers: one interface for RL agents and Random Forests
# --------------------------------------------------------------------------
@dataclass
class Specialist:
    """A model for one view; segment models hold one per segment."""
    kind: str                                  # "rl" or "rf"
    models: dict                               # segment -> model, or {"central": model}
    train_data: dict                           # same keys -> (X, y) used for (re)training
    settings: object = None
    seed: int = 0
    info: dict = field(default_factory=dict)

    @property
    def central(self) -> bool:
        return "central" in self.models

    def scores(self, X: np.ndarray, segment: np.ndarray) -> np.ndarray:
        out = np.zeros(len(X))
        if not len(X):
            return out
        if self.central:
            return _score(self.models["central"], X)
        for k, m in self.models.items():
            mask = segment == k
            if mask.any():
                out[mask] = _score(m, X[mask])
        return out


def _policy_margin(sb3_model, X: np.ndarray, batch: int = 4096) -> np.ndarray:
    """log p(FLAG) - log p(ALLOW) of a PPO/A2C policy.

    The action probability saturates at exactly 0 or 1 in float32 for most
    rows, which ties thousands of rows at the top of the ranking. The
    log-odds is the same ordering where the probability is not saturated and
    keeps separating rows where it is.
    """
    import torch
    out = []
    for i in range(0, len(X), batch):
        t = torch.as_tensor(np.asarray(X[i:i + batch], np.float32), device=sb3_model.device)
        with torch.no_grad():
            lg = sb3_model.policy.get_distribution(t).distribution.logits
        out.append((lg[:, 1] - lg[:, 0]).double().cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0)


def _score(model, X: np.ndarray) -> np.ndarray:
    sb3 = getattr(model, "model", None)
    if sb3 is not None and type(sb3).__name__ in ("PPO", "A2C"):
        return _policy_margin(sb3, X)
    if hasattr(model, "score_all"):
        return model.score_all(X)
    proba = model.predict_proba(X)
    if proba.shape[1] == 1:                    # trained on a single class
        return np.full(len(X), float(model.classes_[0]))
    return proba[:, 1]


def continue_learning(agent, X: np.ndarray, y: np.ndarray, steps: int, seed: int) -> None:
    """Keep training an SB3 agent on new data (online update or fine-tune).

    DQN exploration is held at its final epsilon so that continuing does not
    restart the exploration schedule.
    """
    tr = agent.settings.training
    if hasattr(agent, "make_env"):                      # e.g. SAC: continuous actions
        env = agent.make_env(np.asarray(X, np.float32), y, seed)
    else:
        env = Monitor(DetectionEnv(np.asarray(X, np.float32), y, agent.settings.reward,
                                   min(tr.episode_length, max(10, len(y))), seed=seed))
    agent.model.set_env(env)
    if hasattr(agent.model, "exploration_schedule"):
        final = float(agent.model.exploration_final_eps)
        agent.model.exploration_schedule = lambda _p, f=final: f
    agent.model.learn(total_timesteps=int(steps), reset_num_timesteps=False)


def fit_rf(X: np.ndarray, y: np.ndarray, seed: int) -> RandomForestClassifier:
    rf = RandomForestClassifier(n_estimators=200, min_samples_leaf=2,
                                class_weight="balanced_subsample", n_jobs=-1,
                                random_state=seed)
    return rf.fit(X, y)


# --------------------------------------------------------------------------
# 1. Personalised federated learning (and the DP variant)
# --------------------------------------------------------------------------
def train_personalised_federated(agent_cls, settings, clients: dict, Xsel, ysel, seed: int,
                                 rounds: int, steps_per_client: int, finetune_steps: int,
                                 dp_sigma: Optional[float] = None, clip_norm: float = 1.0,
                                 delta: float = 1e-5, aggregator: str = "fedavg",
                                 byzantine: Optional[dict] = None) -> Specialist:
    """clients: segment -> (X_train, y_train). FedAvg, then per-segment fine-tune.

    aggregator: "fedavg" (McMahan et al., 2017) or "median" (coordinate-wise
                median, a Byzantine-robust rule).
    byzantine:  {segment: scale} - that segment is compromised and sends
                global - scale * (its honest delta) every round (sign-flipped,
                amplified poisoning). It does not follow the DP protocol.
    """
    if aggregator not in ("fedavg", "median"):
        raise ValueError(f"unknown aggregator {aggregator}")
    byzantine = byzantine or {}
    if len(clients) < 2 or rounds < 1:
        raise ValueError("need >= 2 segments and >= 1 round")
    t0 = time.perf_counter()
    keys = sorted(clients)
    steps = max(1, steps_per_client // rounds)
    agents = {}
    for k in keys:
        a = agent_cls(settings)
        a.begin_local_training(*clients[k], seed=seed * 1000 + k,
                               planned_local_steps=a.effective_local_steps(steps) * rounds)
        agents[k] = a
    glob = agents[keys[0]].get_parameters()
    weights = [1.0] * len(keys) if dp_sigma else [float(len(clients[k][1])) for k in keys]
    history, best = [], (-1.0, None, 0)
    for r in range(1, rounds + 1):
        updates = []
        for k in keys:
            agents[k].set_parameters(glob)
            agents[k].train_local(steps)
            local = agents[k].get_parameters()
            if k in byzantine:
                sc = float(byzantine[k])
                local = [g - sc * (l - g) for l, g in zip(local, glob)]
            elif dp_sigma:
                local = privatize_update(local, glob, clip_norm=clip_norm, sigma=dp_sigma,
                                         num_clients=len(keys))
            updates.append(local)
        if aggregator == "median":
            glob = [np.median(np.stack([u[i] for u in updates]), axis=0).astype(updates[0][i].dtype)
                    for i in range(len(updates[0]))]
        else:
            glob = fedavg(updates, weights)
        rewards = [float(np.mean([e["r"] for e in agents[k].model.ep_info_buffer]))
                   for k in keys if getattr(agents[k].model, "ep_info_buffer", None)]
        probe = agents[keys[0]]
        probe.set_parameters(glob)
        from ma_ids.evaluation.metrics import detection_metrics
        m = detection_metrics(ysel, probe.predict(Xsel), probe.scores(Xsel))
        from sklearn.metrics import average_precision_score
        ap = float(average_precision_score(ysel, _score(probe, Xsel))) if ysel.any() else None
        history.append({"round": r, "val_f1": m["f1"], "val_pr_auc": ap,
                        "mean_episode_reward": float(np.mean(rewards)) if rewards else None})
        if m["f1"] > best[0]:
            best = (m["f1"], [p.copy() for p in glob], r)
    for k in keys:                                   # personalise the selected global model
        agents[k].set_parameters(best[1])
        if finetune_steps > 0:
            continue_learning(agents[k], *clients[k], steps=finetune_steps, seed=seed * 1000 + k)
    params = best[1]
    info = {
        "train_seconds": round(time.perf_counter() - t0, 1), "rounds": rounds,
        "selected_round": best[2], "history": history, "finetune_steps": finetune_steps,
        "aggregation": ("coordinate-wise median" if aggregator == "median" else
                        "equal-weight FedAvg" if dp_sigma else "sample-weighted FedAvg"),
        "byzantine_segments": {str(k): v for k, v in byzantine.items()},
        "bytes_per_round": 2 * int(sum(p.nbytes for p in params)) * len(keys),
        "dp": ({"sigma": dp_sigma, "clip_norm": clip_norm, "delta": delta,
                "epsilon_upper_bound": epsilon_upper_bound(rounds, dp_sigma, delta)}
               if dp_sigma else None),
        "communication_bytes": 2 * int(sum(p.nbytes for p in params)) * len(keys) * rounds,
        "note": "DP covers the federated rounds only; fine-tuning and online updates use "
                "each segment's own data and send nothing.",
    }
    return Specialist("rl", agents, dict(clients), settings, seed, info)


# --------------------------------------------------------------------------
# Rank normalisation: makes scores comparable across agents and segments
# --------------------------------------------------------------------------
class RankNormaliser:
    """score -> share of this model's VALIDATION benign scores at or below it."""

    def __init__(self) -> None:
        self.ref: dict = {}

    def fit(self, spec: Specialist, X: np.ndarray, y: np.ndarray, segment: np.ndarray,
            max_rows: int = 200_000, seed: int = 0) -> "RankNormaliser":
        rng = np.random.default_rng(seed)
        benign = np.flatnonzero(y == 0)
        if len(benign) > max_rows:
            benign = np.sort(rng.choice(benign, max_rows, replace=False))
        s = spec.scores(X[benign], segment[benign])
        if spec.central:
            self.ref = {"central": np.sort(s)}
        else:
            self.ref = {k: np.sort(s[segment[benign] == k]) for k in spec.models}
        return self

    def transform(self, s: np.ndarray, segment: np.ndarray) -> np.ndarray:
        """ECDF rank, plus a tie-break smaller than one ECDF step.

        Without the tie-break every score above the highest validation benign
        score gets rank 1.0, so the most suspicious rows - exactly the ones
        alerts are drawn from - become indistinguishable. The extra term is a
        bounded monotone function of the raw score, so the order inside the
        model is kept and the ranks stay comparable across agents.
        """
        out = np.zeros(len(s))
        for k, ref in self.ref.items():
            mask = np.ones(len(s), bool) if k == "central" else segment == k
            if mask.any() and len(ref):
                x = s[mask]
                med = ref[len(ref) // 2]
                scale = max(float(ref[-1] - ref[0]), 1e-12)
                tb = np.arctan((x - med) / scale) / np.pi + 0.5          # in (0, 1)
                out[mask] = (np.searchsorted(ref, x, side="right") + tb) / (len(ref) + 1)
        return out


# --------------------------------------------------------------------------
# 2. Communicating coordinator: features per host-hour
# --------------------------------------------------------------------------
COORD_FEATURES = ["tm", "lm", "ba", "has_tm", "has_lm"] + \
                 [f"{s}_lag{k}" for s in ("tm", "lm", "ba") for k in LAGS]


def coordinator_frame(ranks: dict[str, pd.DataFrame], pairs: pd.DataFrame,
                      labels: dict[str, pd.DataFrame], history: Optional[pd.DataFrame] = None
                      ) -> pd.DataFrame:
    """Build host-hour rows from the agents' broadcast ranks.

    ranks:  view -> DataFrame(window, entity, rank) for this period.
    pairs:  user_host links (window, user, host) for this period.
    labels: host views -> DataFrame(window, entity, label) (ground truth, for
            evaluation and feedback only - never a feature).
    history: earlier host-hour rows (window, host, tm, lm, ba) for lag features
             at the start of a period (online, day by day).
    """
    tm = ranks["host_flow"].rename(columns={"entity": "host", "rank": "tm"})
    lm = ranks["host_auth"].rename(columns={"entity": "host", "rank": "lm"})
    ba = ranks["user_auth"].rename(columns={"entity": "user", "rank": "ba"})
    ba_host = (pairs.merge(ba, on=["window", "user"], how="inner")
               .groupby(["window", "host"], as_index=False)["ba"].max())
    df = tm.merge(lm, on=["window", "host"], how="outer")
    df["has_tm"] = df["tm"].notna().astype(np.float32)
    df["has_lm"] = df["lm"].notna().astype(np.float32)
    df = df.merge(ba_host, on=["window", "host"], how="left")
    df[["tm", "lm", "ba"]] = df[["tm", "lm", "ba"]].fillna(0.0)
    base = df[["window", "host", "tm", "lm", "ba"]]
    if history is not None and len(history):
        base_all = pd.concat([history[["window", "host", "tm", "lm", "ba"]], base],
                             ignore_index=True)
    else:
        base_all = base
    for k in LAGS:
        lag = base_all.assign(window=base_all["window"] + k).rename(
            columns={"tm": f"tm_lag{k}", "lm": f"lm_lag{k}", "ba": f"ba_lag{k}"})
        df = df.merge(lag, on=["window", "host"], how="left")
    df = df.fillna(0.0)
    lab = pd.concat([labels[v].rename(columns={"entity": "host"}) for v in HOST_VIEWS])
    lab = lab.groupby(["window", "host"], as_index=False)["label"].max()
    df = df.merge(lab, on=["window", "host"], how="left")
    df["label"] = df["label"].fillna(0).astype(np.int8)
    return df.sort_values(["window", "host"], kind="stable").reset_index(drop=True)


def coordinator_X(df: pd.DataFrame) -> np.ndarray:
    return df[COORD_FEATURES].to_numpy(np.float32)


def train_coordinator(settings, df: pd.DataFrame, seed: int, benign_per_positive: int,
                      timesteps: Optional[int] = None) -> TrafficMonitorAgent:
    """DQN decision agent over the specialists' ranks (validation rows only)."""
    rng = np.random.default_rng(seed)
    y = df["label"].to_numpy()
    idx = sample_training(y, benign_per_positive, 2000, rng)
    agent = TrafficMonitorAgent(settings)
    if timesteps:
        settings.agents.traffic_monitor.total_timesteps = int(timesteps)
    X = coordinator_X(df)
    agent.train(X[idx], y[idx], X[idx][:1], y[idx][:1], seed, best_checkpoint_path=None)
    agent._coord_train = (X[idx], y[idx])
    return agent


# --------------------------------------------------------------------------
# Thresholds and budget control
# --------------------------------------------------------------------------
def budget_threshold(scores: np.ndarray, alerts: float) -> float:
    """Threshold so that about `alerts` rows exceed it (label-free)."""
    if not len(scores):
        return np.inf
    k = int(np.clip(round(alerts), 0, len(scores)))
    if k == 0:
        return float(np.max(scores)) + 1e-9
    v = float(np.sort(scores)[len(scores) - k])
    # Tied scores at the cut-off: include the whole tie or none of it,
    # whichever lands closer to the budget (never thousands over it).
    n_with = int((scores >= v).sum())
    n_without = int((scores > v).sum())
    if abs(n_with - k) <= abs(k - n_without):
        return float(np.nextafter(v, -np.inf))
    return v


def per_group_thresholds(scores: np.ndarray, groups: np.ndarray, alerts_total: float
                         ) -> dict:
    """Split an alert budget across groups (segments) in proportion to their rows."""
    out = {}
    n = len(scores)
    for g in np.unique(groups):
        m = groups == g
        out[g] = budget_threshold(scores[m], alerts_total * m.sum() / max(1, n))
    return out


def apply_thresholds(scores: np.ndarray, groups: np.ndarray, thr: dict) -> np.ndarray:
    t = np.array([thr.get(g, np.inf) for g in groups]) if len(groups) else np.zeros(0)
    return scores > t
