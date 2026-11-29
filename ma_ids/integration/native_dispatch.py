
"""MA-IDS native specialist inference dispatcher.

Uses the existing trained specialist interfaces. No fabricated scores,
cross-dataset event matches, or automatic feature imputation.

Usage:
    python -m ma_ids.integration.native_dispatch \
        --manifest config/native_inference_manifest.json \
        --output results/integration/native_predictions.json

The manifest selects compatible input sources for each specialist.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from ma_ids.integration.scored_coordination import (
    NativePrediction,
    validate_prediction,
)

ROOT = Path(__file__).resolve().parents[2]

AGENTS = (
    "traffic_monitor",
    "behavior_analyst",
    "privilege_escalation",
    "file_integrity",
    "lateral_movement",
)


def resolve(path):
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def require_file(path):
    result = resolve(path)
    if not result.is_file():
        raise FileNotFoundError(result)
    return result



def normalize_timestamp(value, *, source_timezone="UTC"):
    """Convert a real calendar timestamp to UTC.

    CERT feature windows may be timezone-naive. UTC is the default
    convention for this research prototype; override source_timezone
    if your CERT preprocessing used another zone.
    """
    if pd.isna(value):
        raise ValueError("Missing calendar timestamp")
    text = str(value).strip()
    if not text or text.isdecimal():
        raise ValueError("Expected calendar timestamp, not relative seconds")
    try:
        stamp = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"Invalid calendar timestamp: {text!r}") from exc
    if stamp.tzinfo is None:
        if source_timezone is None:
            raise ValueError("Naive timestamp requires source_timezone")
        stamp = stamp.replace(tzinfo=ZoneInfo(source_timezone))
    return stamp.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def normalize_lanl_timestamp(value, *, timeline_origin=None):
    """Map LANL relative seconds to an internal UTC coordinate.

    Default origin is a *synthetic* Unix-zero anchor, not a claim
    about real capture dates. This permits within-LANL ordering only;
    do not correlate with unrelated real UTC datasets using this clock.
    """
    try:
        seconds = float(str(value).strip())
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid LANL relative seconds: {value!r}") from exc
    if not np.isfinite(seconds) or seconds < 0:
        raise ValueError("LANL relative seconds must be finite and nonnegative")
    origin = timeline_origin or "1970-01-01T00:00:00Z"
    start = datetime.fromisoformat(str(origin).replace("Z", "+00:00"))
    if start.tzinfo is None:
        raise ValueError("LANL timeline origin must include UTC offset")
    result = start.astimezone(timezone.utc) + timedelta(seconds=seconds)
    return result.strftime("%Y-%m-%dT%H:%M:%SZ")


def output_record(
    site_id, dataset_id, event_id, agent, timestamp,
    decision, score=None, score_kind=None,
    verified=False,
):
    prediction = NativePrediction(
        site_id=str(site_id),
        dataset_id=str(dataset_id),
        event_id=str(event_id),
        agent=agent,
        timestamp=str(timestamp),
        decision=int(decision),
        score=None if score is None else float(score),
        score_kind=score_kind,
        verified_event_alignment=bool(verified),
    )
    validate_prediction(prediction)
    return prediction


def run_agent1(config, site_id):
    """DQN inference on an existing, correctly preprocessed matrix.

    Input must be an NPZ with X and an equally sized JSON list of
    event metadata. This does not convert arbitrary flow logs into
    NSL-KDD features.
    """
    from stable_baselines3 import DQN

    checkpoint = require_file(config["checkpoint"])
    observations = require_file(config["observations"])
    metadata_path = require_file(config["metadata"])

    with np.load(observations, allow_pickle=False) as data:
        X = np.asarray(data["X"], dtype=np.float32)

    metadata = json.loads(metadata_path.read_text())

    if X.ndim != 2 or not np.isfinite(X).all():
        raise ValueError("Invalid DQN observation matrix")

    if not isinstance(metadata, list) or len(metadata) != len(X):
        raise ValueError("DQN event metadata does not match observations")

    model = DQN.load(str(checkpoint), device="cpu")

    if tuple(model.observation_space.shape) != (X.shape[1],):
        raise ValueError("DQN observation schema mismatch")

    predictions = []

    for start in range(0, len(X), 2048):
        batch = X[start:start + 2048]
        decisions, _ = model.predict(batch, deterministic=True)

        for item, decision in zip(
            metadata[start:start + len(batch)], decisions
        ):
            predictions.append(output_record(
                site_id,
                item["dataset_id"],
                item["event_id"],
                "traffic_monitor",
                item["timestamp"],
                int(decision),
                verified=item.get("verified_event_alignment", False),
            ))

    return predictions, "trained_dqn_inference"


def run_agent2(config, site_id):
    """Run the existing CERT temporal PU fusion implementation."""
    from ma_ids.integration.ma_ids_runtime import predict_agent2

    path = require_file(config["input"])
    frame = pd.read_csv(path)

    required = {"user", "hour"}
    missing = required - set(frame.columns)

    if missing:
        raise ValueError(
            f"Missing CERT identity columns: {sorted(missing)}"
        )

    # predict_agent2 checks the trained temporal feature schema.
    results = predict_agent2(frame)

    if len(results) != len(frame):
        raise ValueError("Agent 2 prediction count mismatch")

    dataset_id = config.get("dataset_id", "cert_r4_2")
    predictions = []

    for index, record in enumerate(
        results.itertuples(index=False)
    ):
        source_row = frame.iloc[index]

        # Identity is scoped to this source record, not assumed to
        # match unrelated LANL/NSL-KDD/ADFA observations.
        event_id = (
            str(source_row["event_id"])
            if "event_id" in frame.columns
            else f"cert_window:{index}:{source_row['user']}:"
                 f"{source_row['hour']}"
        )

        predictions.append(output_record(
            site_id,
            dataset_id,
            event_id,
            "behavior_analyst",
            normalize_timestamp(
                record.timestamp,
                source_timezone=config.get("source_timezone", "UTC"),
            ),
            int(record.alert),
            record.raw_score,
            "ranking_percentile",
            verified=False,
        ))

    return predictions, "trained_cert_temporal_fusion"


def run_agent3(config, site_id):
    """Use the existing ADFA-LD syscall n-gram SAC detector."""
    from ma_ids.integration.agent3_detector import (
        detect_trace,
        load_detector,
    )

    directory = resolve(config["input_dir"])

    if not directory.is_dir():
        raise NotADirectoryError(directory)

    paths = sorted(
        path for path in directory.rglob("*")
        if path.is_file()
    )

    max_files = int(config.get("max_files", 100))

    if max_files < 1:
        raise ValueError("max_files must be positive")

    vocab, scaler, model, threshold = load_detector()

    # Genuine trace timestamps must be supplied separately.
    # Filesystem modification timestamps are not event timestamps.
    metadata_path = require_file(config["metadata"])
    metadata = json.loads(metadata_path.read_text())
    if not isinstance(metadata, dict):
        raise ValueError("Agent 3 metadata must be a JSON object")

    predictions = []

    for path in paths[:max_files]:
        key = str(path.relative_to(directory))
        info = metadata.get(key)

        if info is None:
            continue

        result = detect_trace(
            path, vocab, scaler, model, threshold
        )

        if result["status"] != "scored":
            continue

        predictions.append(output_record(
            site_id,
            info["dataset_id"],
            info["event_id"],
            "privilege_escalation",
            normalize_timestamp(
                info["timestamp"],
                source_timezone=config.get("source_timezone", "UTC"),
            ),
            int(result["alert"]),
            # SAC raw action score is not a probability.
            score=None,
            score_kind=None,
            verified=info.get("verified_event_alignment", False),
        ))

    return predictions, "trained_adfa_ld_sac_inference"


def run_agent4(config, site_id):
    """Process normalized file telemetry through the local detector.

    This path runs existing file-integrity evidence checks.
    It does NOT claim the SILRAD DQN checkpoint was executed.
    """
    from ma_ids.agents.file_integrity.integrity_engine import FileEvent
    from ma_ids.agents.file_integrity.detector import (
        FileIntegrityDetector,
    )
    from ma_ids.agents.file_integrity.reputation import (
        ReputationEngine,
    )
    from ma_ids.agents.file_integrity.signatures import (
        HashReferenceChecker,
    )

    path = require_file(config["input"])
    dataset_id = config.get("dataset_id", "file_telemetry")

    references = config.get("reference_csv")

    checker = (
        HashReferenceChecker.from_csv(
            require_file(references)
        )
        if references else HashReferenceChecker([])
    )

    detector = FileIntegrityDetector(
        ReputationEngine(checker)
    )

    predictions = []

    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue

            record = json.loads(line)
            if not isinstance(record, dict):
                raise ValueError(f"File event line {line_number} is not a JSON object")
            event = FileEvent(**record)
            finding = detector.analyze(event)

            predictions.append(output_record(
                site_id,
                dataset_id,
                event.event_id,
                "file_integrity",
                normalize_timestamp(
                    event.timestamp,
                    source_timezone=config.get("source_timezone", "UTC"),
                ),
                int(finding.alert),
                verified=False,
            ))

    return predictions, "file_integrity_evidence_rules_not_silrad_dqn"


def run_agent5(config, site_id):
    """Run existing frozen LANL classifier on its original 44 features."""
    import csv
    from tempfile import TemporaryDirectory

    from ma_ids.integration.ma_ids_runtime import (
        predict_agent5_observations,
    )

    source = require_file(config["observations"])
    dataset_id = config.get("dataset_id", "lanl_agent5_v1")

    with TemporaryDirectory() as folder:
        output = Path(folder) / "agent5_scored.csv"

        result = predict_agent5_observations(
            source,
            output,
            split=config.get("split", "test"),
        )

        if result["status"] != "analyzed":
            return [], result["status"]

        predictions = []

        with output.open(newline="", encoding="utf-8") as stream:
            for record in csv.DictReader(stream):
                predictions.append(output_record(
                    site_id,
                    dataset_id,
                    record["event_id"],
                    "lateral_movement",
                    normalize_lanl_timestamp(
                        record["timestamp"],
                        timeline_origin=config.get("timeline_origin"),
                    ),
                    int(record["decision"]),
                    float(record["score"]),
                    "calibrated_probability"
                    if config.get("probability_calibrated") is True
                    else "uncalibrated_classifier_score",
                    verified=False,
                ))

    return predictions, "trained_frozen_lanl_classifier_relative_timeline"


RUNNERS = {
    "traffic_monitor": run_agent1,
    "behavior_analyst": run_agent2,
    "privilege_escalation": run_agent3,
    "file_integrity": run_agent4,
    "lateral_movement": run_agent5,
}



def _ioc_records_for_scored_events(agent, config, site_id, predictions):
    """Attach only real telemetry IOCs to *successfully scored* event IDs.

    Agent 4 uses its actual JSONL input. Agents 1–3 may carry IOCs in
    their existing event metadata/CSV; Agent 5 requires an explicit
    `ioc_input` mapping because its scored feature CSV is not raw telemetry.
    No matching across datasets or by row position is performed.
    """
    from src.enrichment.multi_ioc import extract_iocs

    if agent == "file_integrity":
        location = config.get("input")
    elif agent == "traffic_monitor":
        location = config.get("metadata")
    elif agent == "behavior_analyst":
        location = config.get("input")
    elif agent == "privilege_escalation":
        location = config.get("metadata")
    else:
        location = config.get("ioc_input")
    if not location or not predictions:
        return []

    path = require_file(location)
    if path.suffix.lower() == ".csv":
        records = pd.read_csv(path).to_dict("records")
    elif path.suffix.lower() == ".jsonl":
        with path.open(encoding="utf-8") as stream:
            records = [json.loads(line) for line in stream if line.strip()]
    elif path.suffix.lower() == ".json":
        records = json.loads(path.read_text(encoding="utf-8"))
    else:
        return []
    if isinstance(records, dict):
        # ADFA-LD metadata is keyed by trace path, with event_id in its values.
        records = list(records.values())
    if not isinstance(records, list):
        raise ValueError("IOC metadata must be an array or mapping")

    allowed = {(str(p.dataset_id), str(p.event_id)) for p in predictions}
    default_dataset = {
        "file_integrity": "file_telemetry", "behavior_analyst": "cert_r4_2",
        "lateral_movement": "lanl_agent5_v1",
    }.get(agent)
    default_dataset = config.get("dataset_id", default_dataset)
    output = []
    for record in records:
        if not isinstance(record, dict) or "event_id" not in record:
            continue
        dataset_id = record.get("dataset_id", default_dataset)
        event_id = str(record["event_id"])
        if (str(dataset_id), event_id) not in allowed:
            continue
        iocs = extract_iocs([{**record, "agent": agent}])
        if iocs:
            output.append({
                "site_id": str(site_id), "dataset_id": str(dataset_id),
                "event_id": event_id, "agent": agent, "iocs": iocs,
            })
    return output


def run_dispatch(manifest):
    site_id = manifest["site_id"]
    sources = manifest.get("agents", {})

    unknown = set(sources) - set(AGENTS)

    if unknown:
        raise ValueError(f"Unknown agents: {sorted(unknown)}")

    predictions = []
    statuses = {}
    ioc_records = []

    for agent in AGENTS:
        config = sources.get(agent)

        if not config:
            statuses[agent] = {
                "status": "missing_input",
                "predictions": 0,
            }
            continue

        try:
            rows, detector = RUNNERS[agent](
                config, site_id
            )

            # IOC extraction must never discard successfully scored predictions.
            ioc_error = None
            try:
                ioc_records.extend(_ioc_records_for_scored_events(
                    agent, config, site_id, rows
                ))
            except (OSError, ValueError, TypeError, KeyError) as exc:
                ioc_error = f"{type(exc).__name__}: {exc}"
            predictions.extend(rows)

            statuses[agent] = {
                "status": "scored" if rows else "no_scored_events",
                "detector": detector,
                "predictions": len(rows),
            }
            if ioc_error:
                statuses[agent]["ioc_extraction_warning"] = ioc_error

        except (
            FileNotFoundError,
            NotADirectoryError,
        ) as exc:
            statuses[agent] = {
                "status": "missing_artifact_or_input",
                "reason": str(exc),
                "predictions": 0,
            }

        except (
            ValueError,
            KeyError,
            TypeError,
        ) as exc:
            statuses[agent] = {
                "status": "incompatible_input",
                "reason": f"{type(exc).__name__}: {exc}",
                "predictions": 0,
            }

        except Exception as exc:
            statuses[agent] = {
                "status": "inference_error",
                "reason": f"{type(exc).__name__}: {exc}",
                "predictions": 0,
            }

    return {
        "site_id": site_id,
        "agents": statuses,
        "predictions": [
            asdict(row) for row in predictions
        ],
        "native_prediction_count": len(predictions),
        "ioc_records": ioc_records,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    manifest = json.loads(
        require_file(args.manifest).read_text()
    )

    report = run_dispatch(manifest)

    destination = resolve(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    for agent, status in report["agents"].items():
        print(
            f"{agent}: {status['status']} "
            f"({status['predictions']} predictions)"
        )
        if status.get("reason"):
            print("  Reason:", status["reason"])

    print("Saved:", destination)


if __name__ == "__main__":
    main()
