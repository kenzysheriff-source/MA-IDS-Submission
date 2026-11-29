"""Evaluate a saved federated Traffic Monitor on canonical UNSW-NB15 data."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
)
from stable_baselines3 import DQN

from ma_ids.config.settings import load_settings
from ma_ids.datasets.unsw_nb15 import UNSWNB15Adapter


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    if not args.checkpoint.is_file():
        raise FileNotFoundError(args.checkpoint)
    if args.output.exists():
        raise FileExistsError(args.output)

    # Load permanent dataset configuration for standalone inference.
    config_path = Path("config/end_to_end.json")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    dataset_paths = config["dataset_paths"]

    train_path = Path(dataset_paths["unsw_nb15_train"]).resolve()
    test_path = Path(dataset_paths["unsw_nb15_test"]).resolve()

    if not train_path.is_file() or not test_path.is_file():
        raise FileNotFoundError(
            f"UNSW-NB15 dataset missing: {train_path}, {test_path}"
        )

    os.environ["UNSW_NB15_TRAIN_PATH"] = str(train_path)
    os.environ["UNSW_NB15_TEST_PATH"] = str(test_path)

    # Rebuild train-fitted preprocessing using the existing adapter.
    # This must use the identical dataset and configuration as training.
    settings = load_settings()
    bundle = UNSWNB15Adapter(settings).build()

    model = DQN.load(str(args.checkpoint), device="cpu")
    X = bundle.X_test
    y = np.asarray(bundle.y_test, dtype=np.int64)

    if X.shape[1] != 192 or model.observation_space.shape != (192,):
        raise ValueError("Training/inference feature dimension mismatch")

    if not np.array_equal(np.unique(y), np.array([0, 1])):
        raise ValueError("Expected binary UNSW-NB15 test labels")

    args.output.mkdir(parents=True)
    prediction_path = args.output / "predictions.jsonl"
    alert_path = args.output / "alerts.jsonl"

    tp = fp = tn = fn = 0
    predicted = []

    with prediction_path.open("x") as predictions, \
         alert_path.open("x") as alerts:

        for start in range(0, len(y), 512):
            end = min(start + 512, len(y))
            batch = X[start:end]

            if hasattr(batch, "toarray"):
                batch = batch.toarray()

            batch = np.asarray(batch, dtype=np.float32)
            decisions, _ = model.predict(batch, deterministic=True)

            for offset, decision in enumerate(np.asarray(decisions).reshape(-1)):
                i = start + offset
                decision = int(decision)
                truth = int(y[i])
                predicted.append(decision)

                event_id = f"unsw_test_{i:06d}"

                event = {
                    "event_id": event_id,
                    "dataset": "unsw_nb15",
                    "split": "official_test",
                    "test_row_index": i,
                    "agent": "traffic_monitor",
                    "model": "federated_dqn",
                    "checkpoint": str(args.checkpoint.resolve()),
                    "decision": decision,
                    "ground_truth": truth,
                    "ground_truth_used_for_prediction": False
                }

                predictions.write(json.dumps(event) + "\n")

                if decision == 1:
                    alerts.write(json.dumps(event) + "\n")

                if truth == 1 and decision == 1:
                    tp += 1
                elif truth == 0 and decision == 1:
                    fp += 1
                elif truth == 0:
                    tn += 1
                else:
                    fn += 1

    predicted = np.asarray(predicted, dtype=np.int64)

    report = {
        "dataset": "unsw_nb15",
        "agent": "traffic_monitor",
        "model_family": "federated_dqn",
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_sha256": hashlib.sha256(
            args.checkpoint.read_bytes()
        ).hexdigest(),
        "test_records": int(len(y)),
        "predictions": int(len(predicted)),
        "alerts": int(predicted.sum()),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "accuracy": float(accuracy_score(y, predicted)),
        "precision": float(precision_score(y, predicted, zero_division=0)),
        "recall": float(recall_score(y, predicted, zero_division=0)),
        "f1": float(f1_score(y, predicted, zero_division=0)),
        "fpr": float(fp / (fp + tn)) if fp + tn else None,
        "mcc": float(matthews_corrcoef(y, predicted)),
        "feature_schema": "unsw_nb15_192",
        "preprocessing": "rebuilt_train_fitted_adapter",
        "preprocessing_equivalence_independently_verified": False,
        "ground_truth_used_only_for_evaluation": True,
    }

    write_json(args.output / "evaluation.json", report)

    print("\n=== FEDERATED DQN INFERENCE ===")
    print("Test records:", report["test_records"])
    print("Alerts:", report["alerts"])
    print("F1:", round(report["f1"], 4))
    print("Recall:", round(report["recall"], 4))
    print("FPR:", round(report["fpr"], 4))
    print("Output:", args.output)


if __name__ == "__main__":
    main()
