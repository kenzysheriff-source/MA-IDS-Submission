
"""Validation-only trace and category evaluation for ADFA-LD SAC.

Loads saved n-gram SAC checkpoints without retraining.
Never scores or calibrates on the test partition.
"""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from stable_baselines3 import SAC

from scripts import train_privilege_sac_ngram as experiment
from scripts.prepare_adfa_splits import prepare_split_groups

ROOT = Path("results/adfa_ld_encoder_comparison")


def load_vocabulary(path):
    saved = json.loads(path.read_text())

    # Restore tuples used by the n-gram transform().
    return {
        int(n): [tuple(term) for term in terms]
        for n, terms in saved.items()
    }


def evaluate_seed(seed, data):
    directory = (
        ROOT / "ngram"
        / "privilege_escalation"
        / f"seed{seed}"
    )

    required = [
        directory / "best_checkpoint.zip",
        directory / "vocabulary.json",
        directory / "scaler.joblib",
        directory / "validation_metrics.json",
    ]

    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing experiment artifacts:\n"
            + "\n".join(missing)
        )

    vocabulary = load_vocabulary(
        directory / "vocabulary.json"
    )
    scaler = joblib.load(
        directory / "scaler.joblib"
    )

    # Transform only validation data using training-fitted
    # vocabulary and scaler from the saved experiment.
    X_val = experiment.transform(
        data["val"]["sequences"],
        vocabulary,
    )
    X_val = scaler.transform(X_val).astype(np.float32)

    sac = SAC.load(
        directory / "best_checkpoint.zip",
        device="cpu",
    )

    window_scores = experiment.sac_scores(sac, X_val)
    window_y = data["val"]["y"]

    saved_metrics = json.loads(
        (directory / "validation_metrics.json").read_text()
    )

    window_threshold = float(
        saved_metrics["sac_threshold"]
    )

    # Group windows by their original trace.
    trace_y, trace_risk, trace_rows = experiment.trace_scores(
        data["val"], window_scores
    )

    # Calibration on validation traces only.
    # These are exploratory validation estimates, not
    # independent holdout estimates.
    trace_threshold = experiment.choose_threshold(
        trace_y, trace_risk
    )

    trace_metrics = experiment.measure(
        trace_y, trace_risk, trace_threshold
    )

    window_metrics = experiment.measure(
        window_y,
        window_scores,
        window_threshold,
    )

    categories = {}

    for category in sorted({
        row["category"] for row in trace_rows
    }):
        subset = [
            row for row in trace_rows
            if row["category"] == category
        ]

        scores = np.array(
            [row["score"] for row in subset],
            dtype=float,
        )

        categories[category] = {
            "total_traces": len(subset),
            "flagged_traces": int(
                (scores >= trace_threshold).sum()
            ),
            "flag_rate": float(
                (scores >= trace_threshold).mean()
            ),
        }

    output = {
        "seed": seed,
        "partition": "validation",
        "aggregation": "max_window_risk",
        "window_threshold": window_threshold,
        "trace_threshold": float(trace_threshold),
        "window_metrics": window_metrics,
        "trace_metrics": trace_metrics,
        "categories": categories,
    }

    destination = directory / "trace_validation_metrics.json"
    destination.write_text(
        json.dumps(output, indent=2)
    )

    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--seeds", type=int, nargs="+",
        default=[0, 1, 2, 3, 4],
    )
    args = parser.parse_args()

    groups = prepare_split_groups(
        root=experiment.ROOT,
        split_seed=42,
        out="data/processed/adfa_ld_frozen",
    )

    data, _ = experiment.load_data(groups)

    print("\n=== TRACE-LEVEL VALIDATION ===")

    results = []

    for seed in args.seeds:
        result = evaluate_seed(seed, data)
        results.append(result)

        m = result["trace_metrics"]

        print(
            f"Seed {seed}: "
            f"F1={m['f1']:.4f} "
            f"Recall={m['recall']:.4f} "
            f"FPR={m['false_positive_rate']:.4f} "
            f"PR-AUC={m['pr_auc']:.4f}"
        )

        print("  Attack-category trace flag rates:")

        for name, cat in result["categories"].items():
            print(
                f"    {name:20s} "
                f"{cat['flag_rate']:.2%} "
                f"({cat['flagged_traces']}/"
                f"{cat['total_traces']})"
            )

    print("\n=== FIVE-SEED TRACE SUMMARY ===")

    metrics = (
        "precision",
        "recall",
        "f1",
        "false_positive_rate",
        "pr_auc",
    )

    for metric in metrics:
        values = np.asarray([
            r["trace_metrics"][metric]
            for r in results
        ])

        sd = (
            np.std(values, ddof=1)
            if len(values) > 1 else 0.0
        )

        print(
            f"{metric:22s}: "
            f"{values.mean():.4f} +/- {sd:.4f}"
        )

    print("\n=== CATEGORY SUMMARY ===")

    for category in sorted(results[0]["categories"]):
        values = np.asarray([
            r["categories"][category]["flag_rate"]
            for r in results
        ])

        sd = (
            np.std(values, ddof=1)
            if len(values) > 1 else 0.0
        )

        print(
            f"{category:20s}: "
            f"{values.mean():.2%} +/- {sd:.2%}"
        )

    summary_path = (
        ROOT / "ngram"
        / "trace_validation_summary.json"
    )

    summary_path.write_text(
        json.dumps(results, indent=2)
    )

    print("\nSaved summary:", summary_path)


if __name__ == "__main__":
    main()
