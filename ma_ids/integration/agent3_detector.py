import argparse
import csv
import json
import sys
from pathlib import Path

import joblib
import numpy as np
from stable_baselines3 import SAC

ROOT = Path(__file__).resolve().parents[2]

# Support existing training scripts with local imports.
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from scripts import train_privilege_sac_ngram as experiment
from scripts.evaluate_privilege_traces import load_vocabulary

MODEL_DIR = (
    ROOT
    / "results/adfa_ld_encoder_comparison/ngram/"
      "privilege_escalation/seed3"
)


def load_detector():
    required = [
        "best_checkpoint.zip",
        "vocabulary.json",
        "scaler.joblib",
        "trace_validation_metrics.json",
    ]

    for name in required:
        path = MODEL_DIR / name
        if not path.is_file():
            raise FileNotFoundError(path)

    vocab = load_vocabulary(
        MODEL_DIR / "vocabulary.json"
    )
    scaler = joblib.load(
        MODEL_DIR / "scaler.joblib"
    )
    model = SAC.load(
        str(MODEL_DIR / "best_checkpoint.zip"),
        device="cpu",
    )

    metrics = json.loads(
        (MODEL_DIR / "trace_validation_metrics.json").read_text()
    )

    return (
        vocab,
        scaler,
        model,
        float(metrics["trace_threshold"]),
    )


def detect_trace(path, vocab, scaler, model, threshold):
    sequence = experiment.read_trace(path)
    windows = experiment.trace_windows(sequence)

    # Short traces produce no model inference.
    if not windows:
        return {
            "trace_id": str(path),
            "syscall_count": len(sequence),
            "window_count": 0,
            "raw_score": None,
            "threshold": threshold,
            "alert": False,
            "status": "insufficient_syscalls",
        }

    X = experiment.transform(windows, vocab)

    if X.shape[1] != model.observation_space.shape[0]:
        raise ValueError(
            f"Feature mismatch: got {X.shape[1]}, "
            f"expected {model.observation_space.shape[0]}"
        )

    X = scaler.transform(X).astype(np.float32)

    if not np.isfinite(X).all():
        raise ValueError("Non-finite syscall features")

    window_scores = experiment.sac_scores(model, X)

    # Same aggregation used during validation.
    trace_score = float(np.max(window_scores))

    return {
        "trace_id": str(path),
        "syscall_count": len(sequence),
        "window_count": len(windows),
        "raw_score": trace_score,
        "threshold": threshold,
        "alert": bool(trace_score >= threshold),
        "status": "scored",
    }


def main():
    parser = argparse.ArgumentParser(
        description="MA-IDS Agent 3 SAC trace detector"
    )

    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--input-file", type=Path)
    group.add_argument("--input-dir", type=Path)

    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results/integration/agent3_detections.csv",
    )
    parser.add_argument(
        "--max-files", type=int, default=100
    )
    args = parser.parse_args()

    if args.max_files < 1:
        parser.error("--max-files must be positive")

    vocab, scaler, model, threshold = load_detector()

    if args.input_file:
        paths = [args.input_file]
    else:
        if not args.input_dir.is_dir():
            raise NotADirectoryError(args.input_dir)

        paths = [
            p for p in sorted(args.input_dir.rglob("*"))
            if p.is_file()
        ][:args.max_files]

    if not paths:
        raise ValueError("No input trace files found")

    results = []

    for path in paths:
        record = detect_trace(
            path, vocab, scaler, model, threshold
        )

        results.append({
            "agent_id": "agent_3",
            "agent_name": "Privilege Escalation",
            "algorithm": "SAC",
            "dataset": "ADFA-LD",
            "entity_id": record["trace_id"],
            "raw_score": record["raw_score"],
            "threshold": record["threshold"],
            "alert": record["alert"],
            "model_version": "ngram_seed3",
            "score_type": "sac_deterministic_action_max_window",
            "syscall_count": record["syscall_count"],
            "window_count": record["window_count"],
            "status": record["status"],
        })

    args.output.parent.mkdir(
        parents=True, exist_ok=True
    )

    columns = [
        "agent_id", "agent_name", "algorithm",
        "dataset", "entity_id", "raw_score",
        "threshold", "alert", "model_version",
        "score_type", "syscall_count",
        "window_count", "status",
    ]

    with args.output.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=columns
        )
        writer.writeheader()
        writer.writerows(results)

    scored = [
        r for r in results if r["status"] == "scored"
    ]

    alerts = sum(bool(r["alert"]) for r in scored)

    print("=== MA-IDS AGENT 3 SAC INFERENCE ===")
    print("Model: n-gram SAC seed 3")
    print("Observation dimensions:",
          model.observation_space.shape)
    print("Trace threshold:", threshold)
    print("Traces processed:", len(results))
    print("Traces scored:", len(scored))
    print("Passive alerts:", alerts)
    print("Output:", args.output)
    print("No response actions performed.")


if __name__ == "__main__":
    main()
