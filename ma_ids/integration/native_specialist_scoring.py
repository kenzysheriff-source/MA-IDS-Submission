"""Source-native federated scoring for MA-IDS Agents 3 and 4.

These functions accept already constructed native model features.
They do not construct substitute measurements from unrelated logs.
"""

import json
from pathlib import Path

import joblib
import numpy as np
import torch

from ma_ids.integration.federated_checkpoint_registry import (
    load_federated_checkpoint,
    validate_native_observation,
)

ROOT = Path(__file__).resolve().parents[2]


def _verified_matrix(X, dimensions):
    return validate_native_observation(
        X, expected_dimensions=dimensions
    )


def score_adfa_native_features(X_ngram):
    """Score genuine 384-column ADFA-LD n-gram vectors.

    X_ngram must be produced by the original training transform()
    using the saved vocabulary and its original column ordering.
    """
    X = _verified_matrix(X_ngram, 384)

    directory = ROOT / "results/adfa_sac_authorized_v1"
    metrics = json.loads((directory / "metrics.json").read_text())
    vocabulary = json.loads(
        (directory / "vocabulary.json").read_text()
    )
    scaler = joblib.load(directory / "scaler.joblib")

    if (
        metrics.get("agent") != "privilege_escalation"
        or metrics.get("algorithm") != "SAC"
        or any(len(vocabulary.get(str(n), [])) != 128 for n in (3, 5, 7))
        or int(getattr(scaler, "n_features_in_", -1)) != 384
    ):
        raise ValueError("ADFA_NATIVE_ARTIFACT_CONTRACT_MISMATCH")

    threshold = float(metrics["threshold"])
    if not np.isfinite(threshold):
        raise ValueError("INVALID_SAC_THRESHOLD")

    X_scaled = _verified_matrix(scaler.transform(X), 384)
    loaded = load_federated_checkpoint("privilege_escalation")
    model = loaded["model"]

    scores = []
    for start in range(0, len(X_scaled), 4096):
        actions, _ = model.predict(
            X_scaled[start:start + 4096],
            deterministic=True,
        )
        scores.append(np.asarray(actions).reshape(-1))

    scores = np.concatenate(scores)
    if len(scores) != len(X_scaled) or not np.isfinite(scores).all():
        raise ValueError("INVALID_SAC_SCORES")

    return {
        "agent": "privilege_escalation",
        "model": "federated_SAC",
        "score_type": "deterministic_sac_action",
        "scores": scores,
        "threshold": threshold,
        "predictions": (scores >= threshold).astype(int),
        "checkpoint_sha256": loaded["sha256"],
        "aggregation": "window_level",
    }


def score_silrad_native_features(X_silrad):
    """Score genuine 35-column SILRAD features in original order."""
    X = _verified_matrix(X_silrad, 35)

    directory = ROOT / "results/silrad_federated_10round_v1"
    calibration = json.loads(
        (directory / "best_checkpoint.calibration.json").read_text()
    )

    if (
        calibration.get("agent") != "file_integrity"
        or calibration.get("algorithm") != "DQN"
        or calibration.get("score_kind") != "q_alert_minus_q_normal"
        or calibration.get("selected_checkpoint_round") != 10
    ):
        raise ValueError("SILRAD_CALIBRATION_CONTRACT_MISMATCH")

    threshold = float(calibration["threshold"])
    if not np.isfinite(threshold):
        raise ValueError("INVALID_DQN_THRESHOLD")

    loaded = load_federated_checkpoint("file_integrity")
    model = loaded["model"]
    model.policy.set_training_mode(False)

    scores = []
    with torch.no_grad():
        for start in range(0, len(X), 4096):
            batch = torch.as_tensor(
                X[start:start + 4096],
                dtype=torch.float32,
                device=model.device,
            )
            q_values = model.policy.q_net(batch)

            if q_values.ndim != 2 or q_values.shape[1] != 2:
                raise ValueError("UNEXPECTED_DQN_ACTION_SPACE")

            delta = q_values[:, 1] - q_values[:, 0]
            scores.append(delta.cpu().numpy())

    scores = np.concatenate(scores)

    if len(scores) != len(X) or not np.isfinite(scores).all():
        raise ValueError("INVALID_DQN_SCORES")

    return {
        "agent": "file_integrity",
        "model": "federated_DQN",
        "score_type": "q_alert_minus_q_normal",
        "scores": scores,
        "threshold": threshold,
        "predictions": (scores >= threshold).astype(int),
        "checkpoint_sha256": loaded["sha256"],
    }


# MA_IDS_ADFA_NATIVE_SEQUENCE_ADAPTER_V1

def score_adfa_syscall_sequences(sequences):
    """Score observed ADFA syscall windows with the frozen training vocabulary."""
    from scripts.train_privilege_sac_ngram import transform

    if not isinstance(sequences, (list, tuple)) or not sequences:
        raise ValueError("ADFA_SEQUENCES_REQUIRED")

    for sequence in sequences:
        if (
            not isinstance(sequence, (list, tuple))
            or len(sequence) < 7
            or any(
                isinstance(token, (list, tuple, dict))
                or token is None
                or str(token).strip() == ""
                for token in sequence
            )
        ):
            raise ValueError("INVALID_ADFA_SYSCALL_SEQUENCE")

    path = ROOT / "results/adfa_sac_authorized_v1/vocabulary.json"
    saved = json.loads(path.read_text(encoding="utf-8"))

    if set(saved) != {"3", "5", "7"}:
        raise ValueError("ADFA_VOCABULARY_SCHEMA_MISMATCH")

    vocabulary = {}

    for n in (3, 5, 7):
        terms = saved[str(n)]

        if len(terms) != 128:
            raise ValueError("ADFA_VOCABULARY_SIZE_MISMATCH")

        if any(
            not isinstance(term, list) or len(term) != n
            for term in terms
        ):
            raise ValueError("ADFA_VOCABULARY_TERM_MISMATCH")

        vocabulary[n] = [tuple(term) for term in terms]

        if len(set(vocabulary[n])) != len(vocabulary[n]):
            raise ValueError("ADFA_DUPLICATE_VOCABULARY_TERMS")

    X = transform(sequences, vocabulary)

    if X.shape != (len(sequences), 384):
        raise ValueError("ADFA_TRANSFORM_DIMENSION_MISMATCH")

    result = score_adfa_native_features(X)
    result["feature_source"] = "observed_adfa_syscall_sequences"
    result["preprocessing"] = "original_frozen_ngram_vocabulary_and_scaler"
    return result


# MA_IDS_SILRAD_NATIVE_DATASET_V1

def score_silrad_native_split(dataset_path, split="test"):
    """Score original SILRAD prepared observations, without reconstruction."""
    if split not in {"val", "test", "test_overlap_excluded"}:
        raise ValueError("UNSUPPORTED_SILRAD_SPLIT")

    path = Path(dataset_path).resolve()
    if not path.is_file() or path.suffix != ".npz":
        raise ValueError("SILRAD_DATASET_REQUIRED")

    with np.load(path, allow_pickle=False) as data:
        required = (
            f"X_{split}",
            f"y_{split}",
        )
        if any(key not in data.files for key in required):
            raise ValueError("SILRAD_NATIVE_SPLIT_MISSING")

        X = np.asarray(data[required[0]], dtype=np.float32)
        y = np.asarray(data[required[1]])

    X = _verified_matrix(X, 35)

    if (
        y.ndim != 1
        or len(y) != len(X)
        or not np.isin(y, [0, 1]).all()
    ):
        raise ValueError("SILRAD_LABEL_CONTRACT_MISMATCH")

    result = score_silrad_native_features(X)
    result["source"] = str(path)
    result["split"] = split
    result["ground_truth_used_for_predictions"] = False
    return result
