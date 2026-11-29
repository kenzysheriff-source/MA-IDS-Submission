"""How each specialist is trained: centrally, per segment, or federated across segments.

* centralized_rl  - one RL agent on all segments' data pooled at one server.
* local_only      - every segment trains its own agent on its own data only.
* federated       - every segment trains locally; FedAvg combines the SAME
                    specialist across segments each round. Optional site-level
                    DP: each segment clips its update and adds its share of
                    Gaussian noise (the SecAgg+ distributed-noise setting of the
                    Flower v7 runs), with equal weights and an RDP epsilon bound.
* central_rf      - a supervised Random Forest on pooled data: the
                    "current centralised IDS" baseline.

Model selection never touches test data. Federated round selection uses
federated evaluation: each segment counts TP/FP/FN/TN of the global model on
its own validation subset and the server only sums the counts (identical to
evaluating on the union, which is how it is computed here).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from sklearn.ensemble import RandomForestClassifier

from ma_ids.evaluation.metrics import detection_metrics
from ma_ids.federated.aggregation import fedavg
from ma_ids.federated.adaptive_reliability import reliability_weights
from ma_ids.federated.site_privacy import epsilon_upper_bound, privatize_update


def sample_training(labels: np.ndarray, benign_per_positive: int, n_benign_if_none: int,
                    rng: np.random.Generator) -> np.ndarray:
    """All positives + benign sample. A segment with no positives still trains
    (benign only) -- that weakness of isolated segments is part of the result."""
    pos = np.flatnonzero(labels == 1)
    neg = np.flatnonzero(labels == 0)
    n_neg = benign_per_positive * len(pos) if len(pos) else n_benign_if_none
    n_neg = min(len(neg), n_neg)
    idx = np.concatenate([pos, rng.choice(neg, size=n_neg, replace=False)])
    rng.shuffle(idx)
    return idx


def selection_sample(labels: np.ndarray, max_rows: int, rng: np.random.Generator
                     ) -> Optional[np.ndarray]:
    """Validation subset for model selection; None if it has no positives."""
    pos = np.flatnonzero(labels == 1)
    if not len(pos):
        return None
    neg = np.flatnonzero(labels == 0)
    pos = pos[: max_rows // 2]
    idx = np.concatenate([pos, rng.choice(neg, size=min(len(neg), max_rows - len(pos)),
                                          replace=False)])
    rng.shuffle(idx)
    return idx


@dataclass
class TrainedModel:
    """Something with .scores(X) -> attack-ness, plus bookkeeping."""
    model: object
    info: dict = field(default_factory=dict)

    def scores(self, X: np.ndarray) -> np.ndarray:
        """Attack-ness used for ranking and thresholds.

        PPO/A2C agents are scored by policy log-odds, not by the action
        probability: the probability rounds to exactly 1.0 for many rows, so a
        validation threshold lands on 1.0 and the strict `score > threshold`
        rule then silences the agent completely (the "calibration ceiling"
        seen in the 10 Nov LANL runs). Log-odds keep the same order where the
        probability is not saturated and keep separating rows where it is.
        """
        from ma_ids.lanl_shared.methodology import _score   # lazy: avoids a cycle
        return np.asarray(_score(self.model, X), dtype=np.float64)


def train_centralized_rl(agent_cls, settings, X, y, Xsel, ysel, seed, ckpt) -> TrainedModel:
    agent = agent_cls(settings)
    t0 = time.perf_counter()
    info = agent.train(X, y, Xsel, ysel, seed, best_checkpoint_path=ckpt)
    return TrainedModel(agent, {"train_seconds": round(time.perf_counter() - t0, 1),
                                "model_selection": info.get("model_selection")})


def train_local_rl(agent_cls, settings, X, y, sel, seed, ckpt) -> TrainedModel:
    """sel = (Xsel, ysel) from this segment's own validation, or None."""
    agent = agent_cls(settings)
    t0 = time.perf_counter()
    if sel is None:
        info = agent.train(X, y, X[:1], y[:1], seed, best_checkpoint_path=None)
        info["model_selection"] = {"rule": "last_step_model",
                                   "reason": "segment validation has no positives"}
    else:
        info = agent.train(X, y, sel[0], sel[1], seed, best_checkpoint_path=ckpt)
    return TrainedModel(agent, {"train_seconds": round(time.perf_counter() - t0, 1),
                                "train_rows": int(len(y)), "train_positives": int(y.sum()),
                                "model_selection": info.get("model_selection")})


def train_federated_rl(agent_cls, settings, clients: list[tuple], Xsel, ysel, seed: int,
                       rounds: int, total_steps_per_client: int,
                       dp_sigma: Optional[float] = None, clip_norm: float = 1.0,
                       delta: float = 1e-5, adaptive_validation=None) -> TrainedModel:
    """clients: list of (X_train, y_train) per segment. Returns the global model."""
    if rounds < 1 or len(clients) < 2:
        raise ValueError("federated training needs >= 1 round and >= 2 segments")
    if adaptive_validation is not None and dp_sigma is not None:
        raise ValueError('Adaptive weighting and existing equal-weight DP accounting cannot be mixed')
    if adaptive_validation is not None and len(adaptive_validation) != len(clients):
        raise ValueError('Validation client list must exactly match training client list')
    t0 = time.perf_counter()
    steps = max(1, total_steps_per_client // rounds)
    agents = []
    for k, (X, y) in enumerate(clients):
        a = agent_cls(settings)
        a.begin_local_training(X, y, seed=seed * 1000 + k,
                               planned_local_steps=a.effective_local_steps(steps) * rounds)
        agents.append(a)
    global_p = agents[0].get_parameters()
    for a in agents[1:]:
        a.set_parameters(global_p)
    n_params = int(sum(p.size for p in global_p))
    bytes_per_model = int(sum(p.nbytes for p in global_p))
    weights = ([1.0] * len(agents) if dp_sigma else [float(len(y)) for _, y in clients])
    history, best = [], (-1.0, None, 0)
    adaptive_history = []
    for r in range(1, rounds + 1):
        updates = []
        for a in agents:
            a.set_parameters(global_p)
            a.train_local(steps)
            local = a.get_parameters()
            if dp_sigma:
                local = privatize_update(local, global_p, clip_norm=clip_norm,
                                         sigma=dp_sigma, num_clients=len(agents))
            updates.append(local)
        if adaptive_validation is not None:
            validation_stats = []
            for agent, split in zip(agents, adaptive_validation):
                if split is None:
                    validation_stats.append(None)
                else:
                    Xv, yv = split
                    if len(yv) == 0:
                        validation_stats.append(None)
                    else:
                        pred = np.asarray(agent.predict(Xv)).reshape(-1)
                        if len(pred) != len(yv):
                            raise ValueError('Client prediction/validation length mismatch')
                        validation_stats.append(detection_metrics(yv, pred))
            weights, audit = reliability_weights([len(y) for _, y in clients], validation_stats)
            adaptive_history.append({'round': r, **audit})
        global_p = fedavg(updates, weights)
        agents[0].set_parameters(global_p)
        m = detection_metrics(ysel, agents[0].predict(Xsel), agents[0].scores(Xsel))
        history.append({"round": r, "val_f1": m["f1"], "val_recall": m["recall"],
                        "val_fpr": m["false_positive_rate"]})
        if m["f1"] > best[0]:
            best = (m["f1"], [p.copy() for p in global_p], r)
    agents[0].set_parameters(best[1])
    eps = epsilon_upper_bound(rounds, dp_sigma, delta) if dp_sigma else None
    return TrainedModel(agents[0], {
        "train_seconds": round(time.perf_counter() - t0, 1),
        "rounds": rounds, "local_steps_per_round": agents[0].effective_local_steps(steps),
        "segments": len(agents), "aggregation": ("validation-adaptive FedAvg" if adaptive_validation is not None
                        else "equal-weight FedAvg" if dp_sigma else "sample-weighted FedAvg"),
        "model_selection": {"rule": "best_round_by_federated_validation_f1",
                            "selected_round": best[2], "selected_val_f1": best[0]},
        "history": history,
        "adaptive_weights_history": adaptive_history if adaptive_validation is not None else None,
        "adaptive_method": "validation_client_balanced_accuracy" if adaptive_validation is not None else None,
        "dp": {"sigma": dp_sigma, "clip_norm": clip_norm, "delta": delta,
               "epsilon_upper_bound": eps,
               "unit": "site-level (one segment's whole update), RDP, distributed noise"}
        if dp_sigma else None,
        "communication": {"parameters": n_params, "bytes_per_model": bytes_per_model,
                          "bytes_total_up_and_down": 2 * bytes_per_model * len(agents) * rounds},
    })


def train_central_rf(X, y, seed: int) -> TrainedModel:
    t0 = time.perf_counter()
    rf = RandomForestClassifier(n_estimators=200, min_samples_leaf=2,
                                class_weight="balanced_subsample", n_jobs=-1,
                                random_state=seed)
    rf.fit(X, y)
    return TrainedModel(rf, {"train_seconds": round(time.perf_counter() - t0, 1),
                             "model": "RandomForest(200, balanced_subsample)"})
