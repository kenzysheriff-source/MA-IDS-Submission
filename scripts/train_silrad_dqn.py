
"""MA-IDS Agent 4: SILRAD file-focused DQN experiment.

Real SILRAD data only. Checkpoint and threshold selection use
validation data; test data is evaluated only after selection.

DQN operates as a contextual-bandit-style detection baseline.
"""

import argparse
import json
import random
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from gymnasium import spaces
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from stable_baselines3 import DQN


class FileDetectionEnv(gym.Env):
    """Binary alert decisions; transitions do not depend on actions."""

    metadata = {"render_modes": []}

    def __init__(self, X, y, seed=42, episode_length=256):
        super().__init__()

        self.X = np.asarray(X, dtype=np.float32)
        self.y = np.asarray(y, dtype=np.int64)

        if len(self.X) != len(self.y) or len(self.X) == 0:
            raise ValueError("Invalid training arrays")

        if set(np.unique(self.y)) != {0, 1}:
            raise ValueError("Training requires both classes")

        self.rng = np.random.default_rng(seed)
        self.episode_length = episode_length
        self.step_count = 0
        self.current_idx = 0

        self.indices = {
            0: np.flatnonzero(self.y == 0),
            1: np.flatnonzero(self.y == 1),
        }

        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(self.X.shape[1],),
            dtype=np.float32,
        )
        self.action_space = spaces.Discrete(2)

    def _sample_observation(self):
        # Balanced sampling for TRAINING only.
        label = int(self.rng.integers(0, 2))
        self.current_idx = int(self.rng.choice(self.indices[label]))
        return self.X[self.current_idx]

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.step_count = 0
        return self._sample_observation(), {}

    def step(self, action):
        label = int(self.y[self.current_idx])
        action = int(action)

        # Higher cost for missing ransomware-associated activity.
        if action == 1 and label == 1:
            reward = 2.0
        elif action == 0 and label == 0:
            reward = 1.0
        elif action == 1 and label == 0:
            reward = -1.0
        else:
            reward = -3.0

        self.step_count += 1
        terminated = self.step_count >= self.episode_length

        if terminated:
            observation = np.zeros(
                self.observation_space.shape, dtype=np.float32
            )
        else:
            observation = self._sample_observation()

        return observation, reward, terminated, False, {}


@torch.no_grad()
def dqn_scores(model, X, batch_size=4096):
    """Ranking score: Q(alert) minus Q(normal)."""

    model.policy.set_training_mode(False)
    scores = []

    for start in range(0, len(X), batch_size):
        batch = torch.as_tensor(
            X[start:start + batch_size],
            dtype=torch.float32,
            device=model.device,
        )
        q = model.policy.q_net(batch)
        delta = q[:, 1] - q[:, 0]
        scores.append(delta.detach().cpu().numpy())

    return np.concatenate(scores)


def metrics(y, scores, threshold):
    predictions = (scores >= threshold).astype(np.int64)

    precision, recall, f1, _ = precision_recall_fscore_support(
        y, predictions, average="binary", zero_division=0
    )

    tn, fp, fn, tp = confusion_matrix(
        y, predictions, labels=[0, 1]
    ).ravel()

    return {
        "n": int(len(y)),
        "threshold": float(threshold),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "false_positive_rate": float(fp / max(fp + tn, 1)),
        "accuracy": float((tp + tn) / max(len(y), 1)),
        "pr_auc": (
            float(average_precision_score(y, scores))
            if len(np.unique(y)) == 2 else None
        ),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
    }


def choose_threshold(y, scores):
    """Select a max-F1 threshold from validation scores only."""
    candidates = np.unique(
        np.concatenate([
            [0.0],
            np.quantile(scores, np.linspace(0, 1, 301)),
        ])
    )

    best = None
    best_f1 = -1.0

    for threshold in candidates:
        result = metrics(y, scores, float(threshold))
        if result["f1"] > best_f1:
            best_f1 = result["f1"]
            best = float(threshold)

    return best


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data",
        default="data/silrad_processed_v1/file_focused.npz",
    )
    parser.add_argument(
        "--output",
        default="results/silrad_dqn_file_v1",
    )
    parser.add_argument("--steps", type=int, default=50000)
    parser.add_argument("--eval-every", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--federated", action="store_true")
    parser.add_argument("--clients", type=int, default=5)
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--local-steps", type=int, default=2000)
    parser.add_argument("--dirichlet-alpha", type=float, default=0.5)
    parser.add_argument(
        "--site-ids",
        default=None,
        help="Approved comma-separated site IDs for federated clients",
    )
    args = parser.parse_args()

    if args.federated:
        run_federated_silrad(args)
        return

    if args.steps <= 0 or args.eval_every <= 0:
        parser.error("Steps and evaluation interval must be positive")

    output = Path(args.output)
    if output.exists():
        raise FileExistsError(
            f"Output already exists: {output}. Use a new output folder."
        )

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(min(4, torch.get_num_threads()))

    with np.load(args.data) as data:
        arrays = {key: data[key] for key in data.files}

    required = (
        "X_train", "y_train",
        "X_val", "y_val",
        "X_test", "y_test",
        "X_test_overlap_excluded",
        "y_test_overlap_excluded",
    )
    missing = [key for key in required if key not in arrays]
    if missing:
        raise ValueError(f"Missing dataset arrays: {missing}")

    X_train = arrays["X_train"]
    y_train = arrays["y_train"]
    X_val = arrays["X_val"]
    y_val = arrays["y_val"]

    if len(np.unique(y_val)) != 2:
        raise ValueError("Validation must contain both classes")

    for split in ("train", "val", "test", "test_overlap_excluded"):
        X = arrays[f"X_{split}"]
        y = arrays[f"y_{split}"]
        if len(X) != len(y) or not np.isfinite(X).all():
            raise ValueError(f"Invalid {split} arrays")
        if X.shape[1] != X_train.shape[1]:
            raise ValueError(f"Feature mismatch in {split}")

    output.mkdir(parents=True)
    start_time = time.time()

    print("=== SILRAD AGENT 4 DQN ===", flush=True)
    print("Training:", X_train.shape, flush=True)
    print("Validation:", X_val.shape, flush=True)
    print("Features:", X_train.shape[1], flush=True)

    env = FileDetectionEnv(X_train, y_train, seed=args.seed)

    model = DQN(
        "MlpPolicy",
        env,
        learning_rate=1e-4,
        buffer_size=50000,
        learning_starts=1000,
        batch_size=128,
        gamma=0.0,  # Contextual-bandit-style baseline.
        train_freq=4,
        gradient_steps=1,
        target_update_interval=1000,
        exploration_fraction=0.2,
        exploration_initial_eps=1.0,
        exploration_final_eps=0.05,
        policy_kwargs={"net_arch": [128, 128]},
        seed=args.seed,
        device="cpu",
        verbose=0,
    )

    checkpoint = output / "best_checkpoint"
    history = []
    best_ap = float("-inf")
    best_step = None
    trained = 0

    while trained < args.steps:
        chunk = min(args.eval_every, args.steps - trained)

        model.learn(
            total_timesteps=chunk,
            reset_num_timesteps=(trained == 0),
        )
        trained += chunk

        val_scores = dqn_scores(model, X_val)
        ap = float(average_precision_score(y_val, val_scores))

        history.append({
            "step": trained,
            "validation_pr_auc": ap,
        })

        print(
            f"Step {trained:>6} | Validation PR-AUC: {ap:.4f}",
            flush=True,
        )

        if ap > best_ap:
            best_ap = ap
            best_step = trained
            model.save(str(checkpoint))

    # Reopen the selected checkpoint, not the final in-memory model.
    best_model = DQN.load(str(checkpoint), device="cpu")

    val_scores = dqn_scores(best_model, X_val)
    dqn_threshold = choose_threshold(y_val, val_scores)

    # Persist the threshold separately from the SB3 ZIP checkpoint.
    calibration = {
        "agent": "file_integrity",
        "algorithm": "DQN",
        "score_kind": "q_alert_minus_q_normal",
        "threshold": dqn_threshold,
        "selection_source": "validation_only",
        "selection_rule": "max_validation_f1",
        "selected_checkpoint_step": best_step,
    }

    (output / "best_checkpoint.calibration.json").write_text(
        json.dumps(calibration, indent=2)
    )

    # Supervised comparison: training and validation data only.
    baseline = LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=args.seed,
    )
    baseline.fit(X_train, y_train)

    baseline_val_scores = baseline.predict_proba(X_val)[:, 1]
    baseline_threshold = choose_threshold(
        y_val, baseline_val_scores
    )

    import joblib
    joblib.dump(baseline, output / "logistic_baseline.joblib")

    report = {
        "dataset": "SILRAD",
        "agent": "file_integrity",
        "algorithm": "DQN",
        "seed": args.seed,
        "timesteps": trained,
        "selected_step": best_step,
        "selected_validation_pr_auc": best_ap,
        "n_features": int(X_train.shape[1]),
        "training_note": (
            "Real SILRAD file-related Sysmon events. "
            "Balanced training sampling only. "
            "Action-independent contextual-bandit-style DQN."
        ),
        "dqn_threshold": calibration,
        "logistic_threshold": float(baseline_threshold),
        "dqn": {
            "validation": metrics(
                y_val, val_scores, dqn_threshold
            )
        },
        "logistic_regression": {
            "validation": metrics(
                y_val, baseline_val_scores,
                baseline_threshold
            )
        },
        "learning_curve": history,
        "limitations": [
            "Ransomware-associated event detection, not hash verification.",
            "No execution IDs for independent-run split verification.",
            "Exact feature duplicates may exist in the published test.",
            "Q-value differences are ranking scores, not probabilities.",
        ],
    }

    # Evaluate test datasets only AFTER checkpoint and
    # threshold selection are finished.
    for split, name in (
        ("test", "published_test"),
        ("test_overlap_excluded", "overlap_excluded_test"),
    ):
        X = arrays[f"X_{split}"]
        y = arrays[f"y_{split}"]

        report["dqn"][name] = metrics(
            y, dqn_scores(best_model, X), dqn_threshold
        )
        report["logistic_regression"][name] = metrics(
            y, baseline.predict_proba(X)[:, 1],
            baseline_threshold,
        )

    report["seconds"] = round(time.time() - start_time, 2)

    (output / "metrics.json").write_text(
        json.dumps(report, indent=2)
    )

    print("\n=== FINAL TEST RESULTS ===", flush=True)

    for name in ("dqn", "logistic_regression"):
        for split in ("published_test", "overlap_excluded_test"):
            m = report[name][split]
            print(
                f"{name} / {split}: "
                f"F1={m['f1']:.4f} "
                f"Recall={m['recall']:.4f} "
                f"FPR={m['false_positive_rate']:.4f} "
                f"PR-AUC={m['pr_auc']:.4f}",
                flush=True,
            )

    print("\nResults:", output / "metrics.json")
    env.close()



def _silrad_partition(y, clients, alpha, seed):
    """Disjoint non-IID training partitions with both classes per client."""
    y = np.asarray(y, dtype=np.int64)
    if set(np.unique(y)) != {0, 1}:
        raise ValueError("Training must contain both binary classes")
    if clients < 2 or alpha <= 0:
        raise ValueError("Require at least two clients and positive alpha")

    counts = np.bincount(y, minlength=2)
    if np.min(counts) < clients:
        raise ValueError(
            "Not enough examples of each class to supply every client"
        )

    rng = np.random.default_rng(seed)

    for _ in range(1000):
        partitions = [[] for _ in range(clients)]

        for label in (0, 1):
            indices = rng.permutation(np.flatnonzero(y == label))
            weights = rng.dirichlet(np.full(clients, alpha))
            allocation = rng.multinomial(len(indices), weights)
            offsets = np.cumsum(np.r_[0, allocation])

            for cid in range(clients):
                partitions[cid].extend(
                    indices[offsets[cid]:offsets[cid + 1]].tolist()
                )

        if all(set(y[idx]) == {0, 1} for idx in partitions):
            result = [
                rng.permutation(np.asarray(idx, dtype=np.int64))
                for idx in partitions
            ]
            combined = np.concatenate(result)
            if (
                len(combined) != len(y)
                or len(np.unique(combined)) != len(y)
                or not np.array_equal(
                    np.sort(combined), np.arange(len(y))
                )
            ):
                raise RuntimeError("Invalid federated partition coverage")
            return result

    raise ValueError(
        "Could not produce valid non-IID partitions without "
        "duplicating training observations"
    )


def _silrad_model(env, seed):
    """Original SILRAD DQN architecture and hyperparameters."""
    return DQN(
        "MlpPolicy",
        env,
        learning_rate=1e-4,
        buffer_size=50000,
        learning_starts=1000,
        batch_size=128,
        gamma=0.0,
        train_freq=4,
        gradient_steps=1,
        target_update_interval=1000,
        exploration_fraction=0.2,
        exploration_initial_eps=1.0,
        exploration_final_eps=0.05,
        policy_kwargs={"net_arch": [128, 128]},
        seed=seed,
        device="cpu",
        verbose=0,
    )


def _silrad_weights(model):
    """Copy only the online Q-network parameters."""
    return {
        key: value.detach().cpu().clone()
        for key, value in model.policy.q_net.state_dict().items()
    }


def _silrad_load_weights(model, state):
    """Synchronize online and target networks to the global policy."""
    model.policy.q_net.load_state_dict(state, strict=True)
    model.policy.q_net_target.load_state_dict(state, strict=True)


def _silrad_fedavg(states, sample_counts):
    """Weighted aggregation with strict tensor validation."""
    if not states or len(states) != len(sample_counts):
        raise ValueError("Invalid federated update collection")

    if any(n <= 0 for n in sample_counts):
        raise ValueError("Invalid client sample count")

    reference = states[0]
    keys = tuple(reference)

    for state in states:
        if tuple(state) != keys:
            raise ValueError("Model parameter keys do not match")

        for key in keys:
            current = state[key]
            expected = reference[key]

            if (
                current.shape != expected.shape
                or current.dtype != expected.dtype
                or not torch.is_floating_point(current)
                or not torch.isfinite(current).all()
            ):
                raise ValueError(
                    f"Incompatible federated parameter: {key}"
                )

    total = float(sum(sample_counts))
    aggregated = {}

    for key in keys:
        value = torch.zeros_like(reference[key], dtype=torch.float64)

        for state, n in zip(states, sample_counts):
            value += state[key].to(torch.float64) * (n / total)

        aggregated[key] = value.to(reference[key].dtype)

    return aggregated


def run_federated_silrad(args):
    """Horizontal five-site SILRAD DQN FedAvg simulation.

    Only training observations are partitioned. Validation selects
    the checkpoint and threshold. Test sets are evaluated afterward.
    Local replay buffers and optimizer states are never aggregated.
    """
    # MA_IDS_RL_MINIMUM_STEPS_GUARD
    if args.local_steps <= 1000:
        raise ValueError(
            "RL_LEARNING_NOT_STARTED: local_steps must exceed "
            "the configured learning_starts=1000."
        )
    from sklearn.metrics import average_precision_score

    if args.rounds <= 0 or args.local_steps <= 0:
        raise ValueError("Rounds and local steps must be positive")

    output = Path(args.output)
    if output.exists():
        raise FileExistsError(
            f"Output already exists: {output}"
        )

    with np.load(args.data) as data:
        arrays = {key: data[key] for key in data.files}

    required = (
        "X_train", "y_train",
        "X_val", "y_val",
        "X_test", "y_test",
        "X_test_overlap_excluded",
        "y_test_overlap_excluded",
    )

    missing = [name for name in required if name not in arrays]
    if missing:
        raise ValueError(f"Missing SILRAD arrays: {missing}")

    X = np.asarray(arrays["X_train"], dtype=np.float32)
    y = np.asarray(arrays["y_train"], dtype=np.int64)

    if X.ndim != 2 or X.shape[1] != 35:
        raise ValueError(
            "Expected original 35-feature SILRAD observations"
        )

    if set(np.unique(arrays["y_val"])) != {0, 1}:
        raise ValueError("Validation must contain both classes")

    for split in (
        "train", "val", "test", "test_overlap_excluded"
    ):
        x_split = np.asarray(arrays[f"X_{split}"])
        y_split = np.asarray(arrays[f"y_{split}"])

        if (
            x_split.ndim != 2
            or x_split.shape[1] != X.shape[1]
            or len(x_split) != len(y_split)
            or not np.isfinite(x_split).all()
            or not np.isin(y_split, [0, 1]).all()
        ):
            raise ValueError(f"Invalid SILRAD split: {split}")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    partitions = _silrad_partition(
        y, args.clients, args.dirichlet_alpha, args.seed
    )

    # SILRAD_SITE_AUTHORIZATION_V1
    # Authorize every simulated training client before model training.
    import os
    from types import SimpleNamespace
    from ma_ids.federated.client import FederatedClient
    from ma_ids.federated.site_config import load_site_registry
    from ma_ids.federated.site_authorization import (
        ClientSiteBinding,
        validate_client_site_bindings,
    )

    registry_path = os.environ.get("MA_IDS_SITE_REGISTRY")
    if not registry_path:
        raise ValueError("SITE_CONFIG_REQUIRED")

    if not args.site_ids:
        raise ValueError("SITE_IDS_REQUIRED")

    site_ids = [v.strip() for v in args.site_ids.split(",")]

    if (
        len(site_ids) != len(partitions)
        or any(not v for v in site_ids)
        or len(set(site_ids)) != len(site_ids)
    ):
        raise ValueError("SITE_BINDING_INVALID")

    auth_clients = [
        FederatedClient(
            cid,
            SimpleNamespace(name="file_integrity"),
            int(len(indices)),
        )
        for cid, indices in enumerate(partitions)
    ]

    bindings = [
        ClientSiteBinding(client_id=cid, site_id=site_id)
        for cid, site_id in enumerate(site_ids)
    ]

    registry = load_site_registry(registry_path)

    validate_client_site_bindings(
        auth_clients,
        registry,
        bindings,
        "file_integrity",
    )

    print(
        f"Authorized {len(auth_clients)} clients "
        "for file_integrity",
        flush=True,
    )

    clients = []
    for cid, indices in enumerate(partitions):
        env = FileDetectionEnv(
            X[indices],
            y[indices],
            seed=args.seed + cid,
        )
        model = _silrad_model(env, args.seed + cid)
        clients.append((model, len(indices)))

    # Identical global initialization across clients.
    global_state = _silrad_weights(clients[0][0])
    for model, _ in clients:
        _silrad_load_weights(model, global_state)

    X_val = np.asarray(arrays["X_val"], dtype=np.float32)
    y_val = np.asarray(arrays["y_val"], dtype=np.int64)

    output.mkdir(parents=True)
    checkpoint = output / "best_checkpoint"

    history = []
    best_ap = float("-inf")
    best_round = 0
    start = time.time()

    print("=== FEDERATED SILRAD DQN ===", flush=True)
    print("Training shape:", X.shape, flush=True)
    print(
        "Client sizes:",
        [n for _, n in clients],
        flush=True,
    )

    for round_number in range(1, args.rounds + 1):
        updates = []
        sample_counts = []

        for cid, (model, n_samples) in enumerate(clients):
            _silrad_load_weights(model, global_state)

            # Each site trains its own DQN on its own local environment.
            model.learn(
                total_timesteps=args.local_steps,
                reset_num_timesteps=(round_number == 1),
            )

            updates.append(_silrad_weights(model))
            sample_counts.append(n_samples)

        # MA_IDS_LOCAL_GLOBAL_AUDIT_V1
        previous_global = {
            key: value.detach().cpu().clone()
            for key, value in global_state.items()
        }

        def parameter_delta(left, right):
            squared = 0.0
            changed = 0
            for key in left:
                diff = (
                    right[key].detach().cpu().double()
                    - left[key].detach().cpu().double()
                )
                squared += float(torch.sum(diff ** 2).item())
                changed += int(torch.count_nonzero(diff).item())
            return {
                "l2": squared ** 0.5,
                "changed_parameters": changed,
            }

        local_audits = []
        for cid, ((model, _), local_state) in enumerate(
            zip(clients, updates)
        ):
            local_scores = dqn_scores(model, X_val)
            local_audits.append({
                "client": cid,
                "validation_pr_auc": float(
                    average_precision_score(y_val, local_scores)
                ),
                "update": parameter_delta(
                    previous_global, local_state
                ),
            })

        # MA_IDS_AGGREGATION_STRATEGY_V2
        # Compare both choices on identical local updates and validation data.
        # A temporary evaluator avoids overwriting any local client's parameters.
        _strategy_eval = clients[0][0]
        _strategy_original = _silrad_weights(_strategy_eval)
        _strategy_states = {
            "sample_weighted": _silrad_fedavg(updates, sample_counts),
            "uniform": _silrad_fedavg(updates, [1] * len(updates)),
        }
        _strategy_ap = {}
        try:
            for _strategy_name, _strategy_weights in _strategy_states.items():
                _silrad_load_weights(_strategy_eval, _strategy_weights)
                _strategy_scores = dqn_scores(_strategy_eval, X_val)
                _strategy_ap[_strategy_name] = float(
                    average_precision_score(y_val, _strategy_scores)
                )
        finally:
            _silrad_load_weights(_strategy_eval, _strategy_original)

        # Deterministic tie-break keeps the original sample-weighted baseline.
        selected_strategy = max(
            ("sample_weighted", "uniform"),
            key=lambda k: (_strategy_ap[k], k == "sample_weighted"),
        )
        global_state = _strategy_states[selected_strategy]
        _comparison_record = {
            "round": round_number,
            "validation_pr_auc": _strategy_ap,
            "selected_strategy": selected_strategy,
            "client_sample_counts": [int(v) for v in sample_counts],
            "selection_uses_test_labels": False,
        }
        with (output / "aggregation_comparison.jsonl").open(
            "a", encoding="utf-8"
        ) as _comparison_output:
            _comparison_output.write(json.dumps(_comparison_record) + "\n")
        print("FEDAVG STRATEGY COMPARISON:", json.dumps(_comparison_record), flush=True)

        global_delta = parameter_delta(
            previous_global, global_state
        )

        # Evaluate the global model after collecting local results.
        evaluator = clients[0][0]
        _silrad_load_weights(evaluator, global_state)
        scores = dqn_scores(evaluator, X_val)

        ap = float(
            average_precision_score(y_val, scores)
        )

        audit = {
            "round": round_number,
            "clients": local_audits,
            "global_validation_pr_auc": ap,
            "global_weight_delta": global_delta,
            "client_sample_counts": sample_counts,
            "local_mean_validation_pr_auc": float(
                np.mean([
                    item["validation_pr_auc"]
                    for item in local_audits
                ])
            ),
        }

        with (output / "local_global_audit.jsonl").open(
            "a", encoding="utf-8"
        ) as audit_file:
            audit_file.write(json.dumps(audit) + "\\n")

        print(
            "LOCAL VS GLOBAL AUDIT:",
            json.dumps(audit),
            flush=True,
        )

        history.append({
            "round": round_number,
            "validation_pr_auc": ap,
            "client_steps": args.local_steps * len(clients),
            "aggregation_strategy": selected_strategy,
        })

        print(
            f"Round {round_number}/{args.rounds}: "
            f"validation PR-AUC={ap:.4f}",
            flush=True,
        )

        if ap > best_ap:
            best_ap = ap
            best_round = round_number
            evaluator.save(str(checkpoint))

    best_model = DQN.load(str(checkpoint), device="cpu")

    validation_scores = dqn_scores(best_model, X_val)
    threshold = choose_threshold(y_val, validation_scores)

    evaluation = {}
    for split in ("val", "test", "test_overlap_excluded"):
        scores = dqn_scores(
            best_model,
            np.asarray(arrays[f"X_{split}"], dtype=np.float32),
        )
        evaluation[split] = metrics(
            arrays[f"y_{split}"], scores, threshold
        )

    calibration = {
        "agent": "file_integrity",
        "algorithm": "DQN",
        "mode": "fedavg",
        "score_kind": "q_alert_minus_q_normal",
        "threshold": float(threshold),
        "selection_source": "validation_only",
        "selection_rule": "max_validation_f1",
        "selected_checkpoint_round": best_round,
    }

    (output / "best_checkpoint.calibration.json").write_text(
        json.dumps(calibration, indent=2)
    )

    report = {
        "agent": "file_integrity",
        "algorithm": "DQN",
        "federation": "horizontal_fedavg_simulation",
        "privacy": {
            "raw_training_data_uploaded": False,
            "differential_privacy_verified": False,
            "secure_aggregation_verified": False,
        },
        "dataset": args.data,
        "clients": args.clients,
        "rounds": args.rounds,
        "local_steps": args.local_steps,
        "total_client_steps": (
            args.clients * args.rounds * args.local_steps
        ),
        "dirichlet_alpha": args.dirichlet_alpha,
        "client_sample_counts": [n for _, n in clients],
        "client_attack_shares": [
            float(y[indices].mean()) for indices in partitions
        ],
        "best_round": best_round,
        "best_validation_pr_auc": best_ap,
        "validation": evaluation["val"],
        "test": evaluation["test"],
        "test_overlap_excluded": evaluation[
            "test_overlap_excluded"
        ],
        "round_history": history,
        "aggregation_strategy_comparison": "aggregation_comparison.jsonl",
        "duration_seconds": round(time.time() - start, 2),
    }

    (output / "metrics.json").write_text(
        json.dumps(report, indent=2)
    )

    print("Selected global round:", best_round)
    print("Test F1:", report["test"]["f1"])
    print("Test FPR:", report["test"]["false_positive_rate"])
    print("Results saved:", output)


if __name__ == "__main__":
    main()
