
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from math import isfinite
from pathlib import Path
from typing import Callable

import joblib
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results" / "integration"


# ============================================================
# Existing trained model registry
# ============================================================

ARTIFACTS = {
    "agent_1": {
        "name": "Traffic Monitor",
        "algorithm": "DQN",
        "path": (
            "results/nsl_kdd/traffic_monitor/"
            "seed0/best_checkpoint.zip"
        ),
        "adapter": "requires_original_nsl_kdd_features",
        "limitation": "Requires validated 121-feature input.",
    },
    "agent_2": {
        "name": "Behavior Analyst",
        "algorithm": "PU Random Forest temporal fusion",
        "path": (
            "results/agent2_temporal_fusion_v1/"
            "fusion_25pct_candidate.joblib"
        ),
        "adapter": "cert_temporal_inference",
        "limitation": "Requires CERT multiscale temporal features.",
    },
    "agent_3": {
        "name": "Privilege Escalation",
        "algorithm": "SAC",
        "path": (
            "results/adfa_ld_encoder_comparison/ngram/"
            "privilege_escalation/seed3/best_checkpoint.zip"
        ),
        "adapter": "requires_syscall_encoder",
        "limitation": "Requires compatible syscall representation.",
    },
    "agent_4": {
        "name": "File Integrity",
        "algorithm": "DQN",
        "path": "results/silrad_dqn_file_v1/best_checkpoint.zip",
        "adapter": "requires_file_event_encoder",
        "limitation": "Requires compatible SILRAD file features.",
    },
    "agent_5": {
        "name": "Lateral Movement",
        "algorithm": "GAT + Logistic Regression",
        "path": (
            "results/lanl_agent5_final_v1/"
            "logistic_regression.joblib"
        ),
        "adapter": "frozen_gat_observation_inference",
        "limitation": (
            "Requires frozen GAT-derived observations, "
            "not raw authentication columns."
        ),
    },
}


AGENT_CAPABILITIES = {
    "traffic_monitor": {
        "agent_id": "agent_1",
        "telemetry": ("flows",),
        "algorithm": "DQN",
    },
    "behavior_analyst": {
        "agent_id": "agent_2",
        "telemetry": ("auth",),
        "algorithm": "PU temporal fusion",
    },
    "privilege_escalation": {
        "agent_id": "agent_3",
        "telemetry": ("syscalls",),
        "algorithm": "SAC",
    },
    "file_integrity": {
        "agent_id": "agent_4",
        "telemetry": ("file_events",),
        "algorithm": "DQN",
    },
    "lateral_movement": {
        "agent_id": "agent_5",
        "telemetry": ("auth",),
        "algorithm": "GAT + Logistic Regression",
    },
}


TELEMETRY_SCHEMAS = {
    "auth": 9,
    "flows": 9,
    "dns": 3,
}


def file_hash(path):
    digest = hashlib.sha256()

    with Path(path).open("rb") as handle:
        for chunk in iter(
            lambda: handle.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def save_json(data, destination):
    destination = Path(destination)
    destination.parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    destination.write_text(
        json.dumps(data, indent=2),
        encoding="utf-8",
    )
    return destination


# ============================================================
# Telemetry discovery
# ============================================================

def discover_telemetry(directory):
    directory = Path(directory)

    if not directory.is_dir():
        raise FileNotFoundError(directory)

    discovered = {}

    for source, columns in TELEMETRY_SCHEMAS.items():
        candidates = (
            directory / f"{source}_window.csv",
            directory / f"{source}.csv",
            directory / f"{source}.txt",
            directory / source,
        )

        path = next(
            (p for p in candidates if p.is_file()),
            None,
        )

        if path is None:
            continue

        with path.open(
            newline="",
            encoding="utf-8",
        ) as handle:
            first = next(csv.reader(handle), None)

        discovered[source] = {
            "status": (
                "available"
                if first and len(first) == columns
                else "incompatible_schema"
            ),
            "path": str(path.resolve()),
            "columns": columns,
        }

    for source in ("syscalls", "file_events"):
        candidates = (
            directory / f"{source}_window.csv",
            directory / f"{source}.csv",
            directory / f"{source}.txt",
        )

        path = next(
            (p for p in candidates if p.is_file()),
            None,
        )

        if path:
            discovered[source] = {
                "status": "schema_validation_required",
                "path": str(path.resolve()),
                "columns": None,
            }

    return discovered


def inspect_agent_capability(agent, telemetry):
    required = AGENT_CAPABILITIES[agent]["telemetry"]

    missing = [
        source for source in required
        if source not in telemetry
    ]

    incompatible = [
        source for source in required
        if source in telemetry
        and telemetry[source]["status"] != "available"
    ]

    if missing:
        status = "missing_telemetry"
    elif incompatible:
        status = "incompatible_schema"
    else:
        status = "telemetry_ready"

    return {
        "status": status,
        "required_sources": list(required),
        "missing_sources": missing,
        "incompatible_sources": incompatible,
    }


def audit():
    return [
        {
            "agent_id": agent_id,
            "agent_name": config["name"],
            "algorithm": config["algorithm"],
            "artifact_exists": (
                ROOT / config["path"]
            ).is_file(),
            "artifact_path": config["path"],
            "adapter_status": config["adapter"],
            "limitation": config["limitation"],
        }
        for agent_id, config in ARTIFACTS.items()
    ]


# ============================================================
# Existing Agent 2 native inference
# ============================================================

def features_to_array(frame, feature_names):
    missing = [
        name for name in feature_names
        if name not in frame.columns
    ]

    if missing:
        raise ValueError(
            f"Missing model features: {missing}"
        )

    values = frame[feature_names].to_numpy(
        dtype=np.float32,
        copy=True,
    )

    for index, name in enumerate(feature_names):
        if (
            name != "off_hours_ratio"
            and not name.startswith("device_file_")
        ):
            values[:, index] = np.log1p(
                np.maximum(values[:, index], 0)
            )

    if not np.isfinite(values).all():
        raise ValueError("Non-finite model input")

    return values


# MA_IDS_STRICT_FEATURE_CONTRACT_V1
_original_features_to_array = features_to_array

def features_to_array(frame, feature_names):
    """Fail closed when required model measurements are unavailable."""
    import numpy as np
    import pandas as pd

    names = list(feature_names)

    if not names or len(set(names)) != len(names):
        raise ValueError("INVALID_FEATURE_SCHEMA")

    missing = [name for name in names if name not in frame.columns]

    if missing:
        raise ValueError(
            "MISSING_REQUIRED_FEATURES: " + ", ".join(missing)
        )

    if frame.empty:
        raise ValueError("EMPTY_MODEL_OBSERVATIONS")

    values = frame.loc[:, names]

    if values.isna().any().any():
        invalid = values.columns[values.isna().any()].tolist()
        raise ValueError(
            "MISSING_FEATURE_MEASUREMENTS: " + ", ".join(invalid)
        )

    try:
        numeric = values.apply(
            pd.to_numeric, errors="raise"
        ).to_numpy(dtype=np.float64)
    except (ValueError, TypeError) as exc:
        raise ValueError(
            "NONNUMERIC_MODEL_MEASUREMENTS"
        ) from exc

    if not np.isfinite(numeric).all():
        raise ValueError("NONFINITE_MODEL_MEASUREMENTS")

    # Preserve the original runtime's conversion behavior.
    return _original_features_to_array(frame, names)


def percentile_scores(raw_scores, reference):
    reference = np.asarray(reference)

    if reference.size == 0:
        raise ValueError("Empty validation reference")

    return (
        np.searchsorted(
            reference,
            raw_scores,
            side="right",
        ) / len(reference)
    )


def predict_agent2(frame):
    model_path = ROOT / ARTIFACTS["agent_2"]["path"]
    artifact = joblib.load(model_path)

    if set(artifact["detectors"]) != {"24h", "7d"}:
        raise ValueError("Unexpected temporal fusion artifact")

    rankings = {}

    for name in ("24h", "7d"):
        detector = artifact["detectors"][name]

        X = features_to_array(
            frame,
            detector["features"],
        )

        scaled = detector["scaler"].transform(X)

        raw_score = detector["model"].predict_proba(
            scaled
        )[:, 1]

        rankings[name] = percentile_scores(
            raw_score,
            artifact["reference_unlabeled_scores"][name],
        )

    weight24 = float(artifact["weight24"])
    threshold = float(artifact["threshold"])

    scores = (
        weight24 * rankings["24h"]
        + (1.0 - weight24) * rankings["7d"]
    )

    if "hour" not in frame.columns:
        raise ValueError("Missing hour column")

    output = pd.DataFrame({
        "agent_id": "agent_2",
        "agent_name": "Behavior Analyst",
        "algorithm": "PU Random Forest temporal fusion",
        "dataset": "CERT r4.2",
        "timestamp": frame["hour"].astype(str).to_numpy(),
        "raw_score": scores,
        "threshold": threshold,
        "alert": scores >= threshold,
        "model_version": "fusion_25pct_candidate",
        "score_type": (
            "validation_background_percentile_fusion"
        ),
        "prediction_time": "end_of_hour",
    })

    output["entity_id"] = (
        frame["user"].astype(str).to_numpy()
        if "user" in frame.columns
        else ""
    )

    return output


# ============================================================
# Agent 5: genuine frozen model inference
# ============================================================

def predict_agent5_observations(
    observations_path,
    output_path,
    *,
    split=None,
):
    """
    Run the existing frozen LANL GAT-derived classifier.

    The 44 input features, threshold and model come
    from saved artifacts. No threshold is chosen from
    the evaluated observations.

    Writes event-level scored evidence, not alerts only.
    """
    observations_path = Path(observations_path)
    output_path = Path(output_path)

    selection_path = (
        ROOT
        / "results/lanl_agent5_final_v1/frozen_selection.json"
    )
    model_path = ROOT / ARTIFACTS["agent_5"]["path"]

    for path in (
        observations_path,
        selection_path,
        model_path,
    ):
        if not path.is_file():
            raise FileNotFoundError(path)

    selection = json.loads(
        selection_path.read_text(encoding="utf-8")
    )

    features = list(selection["feature_columns"])
    threshold = float(
        selection["thresholds"]["behavior_gat_lr"]
    )

    if (
        not features
        or len(set(features)) != len(features)
        or not isfinite(threshold)
        or not 0 <= threshold <= 1
    ):
        raise ValueError("Invalid frozen classifier contract")

    if selection.get("cross_host_only") is not True:
        raise ValueError("Cross-host model contract required")

    model = joblib.load(model_path)

    if not hasattr(model, "predict_proba"):
        raise ValueError("Classifier lacks predict_proba")

    model_features = getattr(
        model, "n_features_in_", None
    )
    if (
        model_features is not None
        and model_features != len(features)
    ):
        raise ValueError("Frozen feature dimension mismatch")

    classes = np.asarray(
        getattr(model, "classes_", [])
    )

    if not np.array_equal(classes, [0, 1]):
        raise ValueError("Unexpected classifier classes")

    if split not in (None, "train", "validation", "test"):
        raise ValueError("Unsupported evaluation split")

    source_digest = file_hash(observations_path)
    model_digest = file_hash(model_path)

    output_path.parent.mkdir(
        parents=True, exist_ok=True
    )

    # Refuse accidental overwrite of historical evidence.
    if output_path.exists():
        raise FileExistsError(output_path)

    total = 0
    evaluated = 0
    alerts = 0

    output_fields = (
        "site_id",
        "dataset_id",
        "event_id",
        "agent",
        "timestamp",
        "source_computer",
        "destination_computer",
        "split",
        "score",
        "threshold",
        "decision",
        "status",
        "model_version",
        "source_sha256",
    )

    with observations_path.open(
        newline="",
        encoding="utf-8",
    ) as source, output_path.open(
        "x",
        newline="",
        encoding="utf-8",
    ) as destination:

        reader = csv.DictReader(source)

        required = set(features) | {
            "self_host",
            "event_id",
            "timestamp",
            "source_computer",
            "destination_computer",
            "split",
        }

        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(
                f"Missing Agent 5 observations: {sorted(missing)}"
            )

        writer = csv.DictWriter(
            destination,
            fieldnames=output_fields,
        )
        writer.writeheader()

        batch = []

        def flush():
            nonlocal evaluated, alerts

            if not batch:
                return

            X = np.asarray(
                [
                    [float(row[name]) for name in features]
                    for row in batch
                ],
                dtype=np.float32,
            )

            if not np.isfinite(X).all():
                raise ValueError("Non-finite Agent 5 features")

            probabilities = model.predict_proba(X)[:, 1]

            for row, score in zip(batch, probabilities):
                score = float(score)

                if not isfinite(score) or not 0 <= score <= 1:
                    raise ValueError("Invalid model probability")

                decision = int(score >= threshold)

                writer.writerow({
                    "site_id": "",
                    "dataset_id": "",
                    "event_id": row["event_id"],
                    "agent": "lateral_movement",
                    "timestamp": row["timestamp"],
                    "source_computer": row["source_computer"],
                    "destination_computer": row["destination_computer"],
                    "split": row["split"],
                    "score": score,
                    "threshold": threshold,
                    "decision": decision,
                    "status": "scored",
                    "model_version": model_digest,
                    "source_sha256": source_digest,
                })

                evaluated += 1
                alerts += decision

            batch.clear()

        for row in reader:
            if split is not None and row["split"] != split:
                continue

            total += 1

            if int(float(row["self_host"])) != 0:
                continue

            batch.append(row)

            if len(batch) >= 1024:
                flush()

        flush()

    return {
        "agent": "lateral_movement",
        "status": "analyzed" if evaluated else "no_eligible_events",
        "observations_read": total,
        "events_scored": evaluated,
        "alerts": alerts,
        "model_version": model_digest,
        "threshold": threshold,
        "source_sha256": source_digest,
        "output": str(output_path),
        "split": split,
    }


# ============================================================
# Agent investigation state
# ============================================================

@dataclass(frozen=True)
class SpecialistFinding:
    agent: str
    site_id: str
    status: str
    reason: str
    required_telemetry: tuple[str, ...]
    available_telemetry: tuple[str, ...]
    prediction: int | None = None
    risk_score: float | None = None
    evidence_count: int = 0


def run_five_agent_investigation(
    telemetry_directory,
    *,
    site_id="sim_site_0",
    inference_adapters: dict[str, Callable] | None = None,
):
    if not site_id:
        raise ValueError("Site identity required")

    telemetry = discover_telemetry(telemetry_directory)
    adapters = dict(inference_adapters or {})

    unknown = set(adapters) - set(AGENT_CAPABILITIES)

    if unknown:
        raise ValueError(
            f"Unknown inference adapters: {sorted(unknown)}"
        )

    findings = []

    for agent, capability in AGENT_CAPABILITIES.items():
        required = tuple(capability["telemetry"])

        available = tuple(
            source for source in required
            if source in telemetry
            and telemetry[source]["status"] == "available"
        )

        readiness = inspect_agent_capability(
            agent, telemetry
        )

        if readiness["status"] != "telemetry_ready":
            findings.append(SpecialistFinding(
                agent=agent,
                site_id=site_id,
                status=readiness["status"],
                reason=(
                    f"Missing={readiness['missing_sources']}; "
                    f"incompatible={readiness['incompatible_sources']}"
                ),
                required_telemetry=required,
                available_telemetry=available,
            ))
            continue

        if agent not in adapters:
            findings.append(SpecialistFinding(
                agent=agent,
                site_id=site_id,
                status="model_integration_required",
                reason=(
                    "No validated model adapter for the "
                    "discovered input representation"
                ),
                required_telemetry=required,
                available_telemetry=available,
            ))
            continue

        try:
            result = adapters[agent](
                site_id=site_id,
                telemetry={
                    source: telemetry[source]["path"]
                    for source in required
                },
            )

            prediction = result["prediction"]
            risk = result["risk_score"]
            count = result["evidence_count"]

            if (
                type(prediction) is not int
                or prediction not in (0, 1)
            ):
                raise ValueError("Invalid prediction")

            if (
                isinstance(risk, bool)
                or not isinstance(risk, (int, float))
                or not isfinite(risk)
                or not 0 <= risk <= 1
            ):
                raise ValueError("Invalid risk score")

            if type(count) is not int or count < 1:
                raise ValueError("Invalid evidence count")

            findings.append(SpecialistFinding(
                agent=agent,
                site_id=site_id,
                status="analyzed",
                reason="Validated model inference",
                required_telemetry=required,
                available_telemetry=available,
                prediction=prediction,
                risk_score=float(risk),
                evidence_count=count,
            ))

        except Exception as exc:
            findings.append(SpecialistFinding(
                agent=agent,
                site_id=site_id,
                status="error",
                reason=f"{type(exc).__name__}: {exc}",
                required_telemetry=required,
                available_telemetry=available,
            ))

    return {
        "site_id": site_id,
        "telemetry": telemetry,
        "findings": [
            asdict(item) for item in findings
        ],
        "analyzed_agents": [
            item.agent for item in findings
            if item.status == "analyzed"
        ],
        "unresolved_agents": [
            item.agent for item in findings
            if item.status != "analyzed"
        ],
        "federated_exchange_performed": False,
        "incident_decision_performed": False,
        "ground_truth_used": False,
    }


# ============================================================
# Real telemetry investigation and correlation
# ============================================================

def correlate_telemetry(
    telemetry,
    *,
    site_id,
    window_seconds=300,
):
    evidence = defaultdict(
        lambda: {
            "auth": 0,
            "flows": 0,
            "dns": 0,
            "provenance": defaultdict(list),
        }
    )

    malformed = Counter()

    for source, description in telemetry.items():
        if (
            source not in TELEMETRY_SCHEMAS
            or description["status"] != "available"
        ):
            continue

        with open(
            description["path"],
            newline="",
            encoding="utf-8",
        ) as handle:
            for line_number, row in enumerate(
                csv.reader(handle), 1
            ):
                if len(row) != TELEMETRY_SCHEMAS[source]:
                    malformed[source] += 1
                    continue

                try:
                    timestamp = int(row[0])
                    if timestamp < 0:
                        raise ValueError
                except ValueError:
                    malformed[source] += 1
                    continue

                if source == "auth":
                    hosts = (row[3], row[4])
                elif source == "flows":
                    hosts = (row[2], row[4])
                else:
                    hosts = (row[1],)

                bucket = (
                    timestamp // window_seconds
                ) * window_seconds

                for host in set(hosts):
                    if not host or host == "?":
                        continue

                    record = evidence[
                        (site_id, host, bucket)
                    ]

                    record[source] += 1

                    samples = record["provenance"][source]
                    if len(samples) < 3:
                        samples.append({
                            "source": source,
                            "line": line_number,
                            "timestamp": timestamp,
                        })

    related = []
    independent = []

    for (site, host, bucket), record in sorted(
        evidence.items(),
        key=lambda item: (item[0][2], item[0][1]),
    ):
        sources = [
            source for source in TELEMETRY_SCHEMAS
            if record[source] > 0
        ]

        observation = {
            "site_id": site,
            "entity_id": host,
            "time_bucket": bucket,
            "available_sources": sources,
            "evidence_counts": {
                source: record[source]
                for source in sources
            },
            "provenance": {
                source: record["provenance"][source]
                for source in sources
            },
        }

        if len(sources) >= 2:
            observation["correlation_type"] = (
                "shared_host_time_window"
            )
            related.append(observation)
        else:
            independent.append(observation)

    return {
        "related_observations": related,
        "single_source_observations": independent,
        "malformed_records": dict(malformed),
    }


def investigate_telemetry(
    directory,
    *,
    window_seconds=300,
):
    if (
        type(window_seconds) is not int
        or window_seconds <= 0
    ):
        raise ValueError("Invalid investigation window")

    telemetry = discover_telemetry(directory)

    counts = defaultdict(
        lambda: {
            "auth_events": 0,
            "auth_success": 0,
            "auth_failure": 0,
            "flow_events": 0,
            "flow_bytes": 0,
            "dns_events": 0,
        }
    )

    malformed = Counter()

    for source, details in telemetry.items():
        if (
            source not in TELEMETRY_SCHEMAS
            or details["status"] != "available"
        ):
            continue

        with open(
            details["path"],
            newline="",
            encoding="utf-8",
        ) as handle:
            for row in csv.reader(handle):
                if len(row) != TELEMETRY_SCHEMAS[source]:
                    malformed[source] += 1
                    continue

                try:
                    timestamp = int(row[0])
                    if timestamp < 0:
                        raise ValueError
                except ValueError:
                    malformed[source] += 1
                    continue

                bucket = (
                    timestamp // window_seconds
                ) * window_seconds

                item = counts[bucket]

                if source == "auth":
                    item["auth_events"] += 1
                    if row[8] == "Success":
                        item["auth_success"] += 1
                    elif row[8] in ("Fail", "Failure"):
                        item["auth_failure"] += 1

                elif source == "flows":
                    item["flow_events"] += 1
                    try:
                        size = int(row[8])
                        if size >= 0:
                            item["flow_bytes"] += size
                    except ValueError:
                        malformed[source] += 1

                elif source == "dns":
                    item["dns_events"] += 1

    agents = {}

    for name, config in AGENT_CAPABILITIES.items():
        finding = inspect_agent_capability(name, telemetry)

        if finding["status"] == "telemetry_ready":
            finding["status"] = "model_integration_required"
            finding["reason"] = (
                "Native feature-compatible inference "
                "has not been executed"
            )

        finding["algorithm"] = config["algorithm"]
        finding["model_prediction"] = None
        finding["risk_score"] = None
        agents[name] = finding

    return {
        "experiment": "ma_ids_dynamic_investigation",
        "source_directory": str(Path(directory).resolve()),
        "telemetry": telemetry,
        "agents": agents,
        "malformed_records": dict(malformed),
        "timeline": [
            {"time_bucket": t, **summary}
            for t, summary in sorted(counts.items())
        ],
        "model_inference_executed": False,
        "federated_routing_executed": False,
        "incident_decisions_executed": False,
        "ground_truth_used_in_detection": False,
    }


# ============================================================
# Existing federated knowledge exchange
# ============================================================

def execute_authorized_knowledge_round(
    federated_coordinator,
    *,
    scored_uploads,
):
    from ma_ids.federated.paper_coordination_round import (
        PaperCoordinationRound,
        UploadEnvelope,
    )

    uploads = []

    for finding in scored_uploads:
        required = {
            "payload",
            "authenticated_site",
            "authenticated_agent",
        }

        missing = required - set(finding)

        if missing:
            raise ValueError(
                f"Incomplete knowledge upload: {sorted(missing)}"
            )

        uploads.append(
            UploadEnvelope(
                payload=finding["payload"],
                authenticated_site=finding["authenticated_site"],
                authenticated_agent=finding["authenticated_agent"],
            )
        )

    result = PaperCoordinationRound(
        federated_coordinator
    ).run(tuple(uploads))

    return {
        "upload_count": result.upload_count,
        "context_count": result.context_count,
        "deliveries": result.deliveries,
        "executed": result.upload_count > 0,
    }


# ============================================================
# Unified simulation
# ============================================================

def run_collaborative_simulation(
    telemetry_directory,
    *,
    site_id="sim_site_0",
    window_seconds=300,
    inference_adapters=None,
    agent5_observations=None,
    agent5_split=None,
):
    if (
        type(window_seconds) is not int
        or window_seconds <= 0
    ):
        raise ValueError("Invalid window_seconds")

    investigation = run_five_agent_investigation(
        telemetry_directory,
        site_id=site_id,
        inference_adapters=inference_adapters,
    )

    correlation = correlate_telemetry(
        investigation["telemetry"],
        site_id=site_id,
        window_seconds=window_seconds,
    )

    findings = investigation["findings"]
    native_results = {}

    # Native Agent 5 inference, if its validated frozen
    # observation representation is explicitly supplied.
    #
    # Do not silently correlate this result with raw telemetry
    # from a different day, capture or evaluation split.
    if agent5_observations is not None:
        path = Path(agent5_observations)

        try:
            result = predict_agent5_observations(
                path,
                RESULTS / (
                    "agent5_scored_"
                    + datetime.now(timezone.utc).strftime(
                        "%Y%m%dT%H%M%S%f"
                    )
                    + ".csv"
                ),
                split=agent5_split,
            )

            native_results["lateral_movement"] = result

            for finding in findings:
                if finding["agent"] == "lateral_movement":
                    finding["native_model_status"] = result["status"]
                    finding["native_evidence_count"] = (
                        result["events_scored"]
                    )
                    finding["native_output"] = result["output"]
                    finding["association_to_replay"] = (
                        "not_verified"
                    )

        except Exception as exc:
            native_results["lateral_movement"] = {
                "status": "error",
                "reason": f"{type(exc).__name__}: {exc}",
            }

    requests = []

    for finding in findings:
        if finding["status"] == "analyzed":
            continue

        required = set(
            AGENT_CAPABILITIES[finding["agent"]]["telemetry"]
        )
        available = set(finding["available_telemetry"])

        # Missing telemetry is an evidence request.
        # A missing model adapter is an engineering issue.
        if finding["status"] == "missing_telemetry":
            category = "evidence_request"
        else:
            category = "integration_requirement"

        requests.append({
            "agent": finding["agent"],
            "category": category,
            "status": finding["status"],
            "required_evidence": sorted(
                required - available
            ),
            "reason": finding["reason"],
            "dispatched": False,
        })

    native_inference = any(
        result.get("status") == "analyzed"
        for result in native_results.values()
    )

    # A model's native predictions from a separate observation
    # file do not establish cross-agent event alignment.
    #
    # Do not manufacture knowledge signals, recipient updates,
    # incident decisions or improvement metrics here.

    return {
        "experiment": "ma_ids_collaborative_investigation",
        "generated_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "site_id": site_id,
        "source_directory": str(
            Path(telemetry_directory).resolve()
        ),
        "window_seconds": window_seconds,
        "telemetry": investigation["telemetry"],
        "agents": findings,
        "native_inference_results": native_results,
        **correlation,
        "evidence_requests": requests,
        "summary": {
            "agents_considered": len(findings),
            "replay_agents_with_model_inference": len(
                investigation["analyzed_agents"]
            ),
            "native_inference_executed": native_inference,
            "linked_host_windows": len(
                correlation["related_observations"]
            ),
            "single_source_host_windows": len(
                correlation["single_source_observations"]
            ),
            "evidence_requests_generated": sum(
                r["category"] == "evidence_request"
                for r in requests
            ),
            "integration_requirements": sum(
                r["category"] == "integration_requirement"
                for r in requests
            ),
        },
        "federated_exchange_performed": False,
        "collaborative_model_updates_performed": False,
        "incident_decisions_performed": False,
        "detection_improvement_evaluated": False,
        "ground_truth_used_in_detection": False,
    }


# ============================================================
# Command-line interface
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="MA-IDS unified investigation runtime"
    )

    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--investigate", type=Path)
    parser.add_argument(
        "--five-agent-investigation",
        type=Path,
    )
    parser.add_argument(
        "--run-simulation",
        type=Path,
    )
    parser.add_argument("--agent2-input", type=Path)
    parser.add_argument(
        "--agent5-observations",
        type=Path,
    )
    parser.add_argument(
        "--agent5-split",
        choices=("train", "validation", "test"),
    )
    parser.add_argument(
        "--max-rows",
        type=int,
        default=5000,
    )
    parser.add_argument(
        "--site-id",
        default="sim_site_0",
    )
    parser.add_argument(
        "--window-seconds",
        type=int,
        default=300,
    )
    parser.add_argument("--output", type=Path)

    args = parser.parse_args()

    RESULTS.mkdir(
        parents=True,
        exist_ok=True,
    )

    if args.run_simulation:
        report = run_collaborative_simulation(
            args.run_simulation,
            site_id=args.site_id,
            window_seconds=args.window_seconds,
            agent5_observations=args.agent5_observations,
            agent5_split=args.agent5_split,
        )

        destination = save_json(
            report,
            args.output or (
                RESULTS / "collaborative_simulation.json"
            ),
        )

        print("\n=== MA-IDS INVESTIGATION ===")

        for finding in report["agents"]:
            print(
                finding["agent"],
                "=>",
                finding["status"],
            )

        print("\n=== NATIVE INFERENCE ===")

        for name, result in report[
            "native_inference_results"
        ].items():
            print(
                name,
                result["status"],
                "scored:",
                result.get("events_scored", 0),
                "alerts:",
                result.get("alerts", 0),
            )

        print("\n=== INVESTIGATION SUMMARY ===")

        for key, value in report["summary"].items():
            print(f"{key}: {value}")

        print(
            "Federated exchange:",
            report["federated_exchange_performed"],
        )
        print(
            "Incident decisions:",
            report["incident_decisions_performed"],
        )
        print("Saved:", destination)
        return

    if args.five_agent_investigation:
        report = run_five_agent_investigation(
            args.five_agent_investigation,
            site_id=args.site_id,
        )

        destination = save_json(
            report,
            args.output or (
                RESULTS / "five_agent_investigation.json"
            ),
        )

        print("=== MA-IDS FIVE-AGENT INVESTIGATION ===")

        for finding in report["findings"]:
            print(finding["agent"], "=>", finding["status"])

        print("Saved:", destination)
        return

    if args.investigate:
        report = investigate_telemetry(
            args.investigate,
            window_seconds=args.window_seconds,
        )

        destination = save_json(
            report,
            args.output or (
                RESULTS / "dynamic_investigation.json"
            ),
        )

        print("=== MA-IDS DYNAMIC INVESTIGATION ===")
        print("Time windows:", len(report["timeline"]))
        print("Saved:", destination)
        return

    if args.audit:
        rows = audit()

        destination = save_json(
            {
                "generated_at_utc": datetime.now(
                    timezone.utc
                ).isoformat(),
                "agents": rows,
            },
            args.output or RESULTS / "agent_registry.json",
        )

        for row in rows:
            print(
                row["agent_name"],
                "artifact=" + str(row["artifact_exists"]),
            )

        print("Saved:", destination)
        return

    if args.agent2_input:
        if args.max_rows < 1:
            raise ValueError("--max-rows must be positive")

        frame = pd.read_csv(
            args.agent2_input,
            nrows=args.max_rows,
        )

        detections = predict_agent2(frame)

        destination = args.output or (
            RESULTS / "agent2_detections.csv"
        )

        destination.parent.mkdir(
            parents=True,
            exist_ok=True,
        )
        detections.to_csv(destination, index=False)

        print("=== AGENT 2 REAL INFERENCE ===")
        print("Processed:", len(detections))
        print("Alerts:", int(detections["alert"].sum()))
        print("Saved:", destination)
        return

    parser.print_help()


if __name__ == "__main__":
    main()

# ============================================================
# Deployment-compatible exploratory baselines (Phases 1 and 2)
# ============================================================
# These are trained *from real Suricata / SSH / HTTP telemetry*, and are not
# interchangeable with the frozen UNSW DQN or CERT temporal-fusion checkpoint.
# The fitting period strictly precedes the scoring period. Labels are never
# read here. Results are out-of-distribution / experimental until validated.

def score_deployment_baseline(routing_dir, agent, *, cutoff, site_id, dataset_id,
                              min_training=100, max_training=8000,
                              max_scoring=12000, contamination=0.02,
                              mode="infer", model_dir=None, model_version=None):
    """Return (source-linked inference evidence, audit) for Agents 1 or 2.

    Training records are strictly before `cutoff`; scoring records are at/after
    cutoff, without looking at ground truth. Hash-based sampling makes memory
    bounded and avoids biased first-N-event selection. The input observations
    and labels remain disjoint by date. `max_scoring` samples are reported.
    """
    import heapq
    import re
    from datetime import datetime as _dt, timezone as _tz
    from collections import defaultdict as _dd
    from sklearn.ensemble import IsolationForest
    from sklearn.preprocessing import RobustScaler

    if agent not in ('traffic_monitor', 'behavior_analyst'):
        raise ValueError('Deployment baseline only supported for agents 1 and 2')
    if mode not in ('train', 'infer'):
        raise ValueError('Mode must be train or infer; normal IDS inference never trains')
    if model_dir is None:
        raise ValueError('model_dir is required for versioned deployment models')
    model_dir = Path(model_dir)
    if model_version is None or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,79}', str(model_version)):
        raise ValueError('Explicit safe model_version is required')
    artifact_path = model_dir / agent / str(model_version) / 'model.joblib'
    metadata_path = artifact_path.parent / 'metadata.json'

    if max_training < min_training or max_scoring < 1:
        raise ValueError('Invalid training or scoring limit')
    if not 0 < contamination < 0.5:
        raise ValueError('contamination must be strictly between 0 and 0.5')
    cutoff_dt = _dt.fromisoformat(str(cutoff).replace('Z', '+00:00'))
    if cutoff_dt.tzinfo is None:
        raise ValueError('Cutoff requires an explicit UTC timezone')
    cutoff_dt = cutoff_dt.astimezone(_tz.utc)

    def parse_ts(t):
        try:
            dt = _dt.fromisoformat(str(t).replace('Z', '+00:00'))
            return dt.astimezone(_tz.utc) if dt.tzinfo else None
        except (ValueError, TypeError):
            return None

    def take(heap, cap, item, key):
        # Negative hash priority; smallest hashes survive. Stable across runs.
        priority = int(hashlib.blake2b(str(key).encode(), digest_size=8).hexdigest(), 16)
        entry = (-priority, str(key), item)
        if len(heap) < cap:
            heapq.heappush(heap, entry)
        elif entry[0] > heap[0][0]:
            heapq.heapreplace(heap, entry)

    def chosen(heap):
        return [item for _, _, item in sorted(heap, key=lambda entry: (-entry[0], entry[1]))]

    def safe_num(x):
        try:
            y = float(x)
            return y if isfinite(y) and y >= 0 else None
        except (ValueError, TypeError):
            return None

    def network_features(row):
        if row.get('event_kind') != 'flow':
            return None
        p = row.get('payload') or {}
        f = p.get('flow') or {}
        protocol = str(p.get('proto', '')).upper()
        if protocol not in ('TCP', 'UDP', 'ICMP'):
            return None
        values = [safe_num(f.get(n)) for n in (
            'pkts_toserver', 'pkts_toclient', 'bytes_toserver', 'bytes_toclient')]
        if None in values:
            return None
        start, end = parse_ts(f.get('start')), parse_ts(f.get('end'))
        if not start or not end or end < start:
            return None
        dur = (end-start).total_seconds()
        dest_port = p.get('dest_port')
        if dest_port is None:
            return None  # do not fabricate unknown port category
        try:
            port = int(dest_port)
        except (TypeError, ValueError):
            return None
        if not 0 <= port <= 65535:
            return None
        sp, dp, sb, db = values
        # Real directional counts/bytes, derived ratios/duration, protocol & port.
        feats = [dur, sp, dp, sb, db, (sp+dp)/max(dur, 0.001),
                 (sb+db)/max(dur, 0.001), sb/max(db, 1.0)]
        feats = [float(np.log1p(v)) for v in feats]
        feats.extend([int(protocol == n) for n in ('TCP', 'UDP', 'ICMP')])
        feats.extend([int(port <= 1023), int(port in (22, 53, 80, 443, 445, 3389))])
        return feats

    path = Path(routing_dir) / 'candidates' / f'{agent}.jsonl'
    if not path.is_file():
        raise FileNotFoundError(path)
    train_heap, eval_heap = [], []
    counts = Counter()

    if agent == 'traffic_monitor':
        with path.open(encoding='utf-8') as stream:
            for line in stream:
                row = json.loads(line)
                counts['routed'] += 1
                feat = network_features(row)
                dt = parse_ts(row.get('timestamp_utc'))
                if feat is None or dt is None:
                    counts['ineligible'] += 1
                    continue
                if dt < cutoff_dt:
                    counts['training_eligible'] += 1
                    take(train_heap, max_training, (feat, row, dt), row['event_id'])
                else:
                    counts['scoring_eligible'] += 1
                    take(eval_heap, max_scoring, (feat, row, dt), row['event_id'])
        feature_names = ['log_duration_s', 'log_src_pkts', 'log_dst_pkts',
                         'log_src_bytes', 'log_dst_bytes', 'log_packet_rate',
                         'log_byte_rate', 'log_directional_byte_ratio',
                         'proto_tcp', 'proto_udp', 'proto_icmp',
                         'dest_port_well_known', 'dest_port_common_service']
    else:
        # Entity is the observed remote IP, *not* a guessed person or account.
        # Current-hour windows aggregate only rows of that hour. Window IDs
        # point to a real source event; history is ordered and causal.
        ssh = re.compile(r'\bsshd\[\d+\]:\s+(Accepted|Failed)\s+.*?\bfrom\s+(\d{1,3}(?:\.\d{1,3}){3})\s+port\s+\d+\b')
        buckets = _dd(lambda: {'http': 0, 'accepted': 0, 'failed': 0,
                               'vpn': 0, 'hosts': set(), 'ids': [],
                               'last': None, 'source': None, 'time': None})
        with path.open(encoding='utf-8') as stream:
            for line in stream:
                row = json.loads(line)
                counts['routed'] += 1
                kind = row.get('event_kind')
                if kind not in ('auth', 'http_access', 'vpn_auth'):
                    continue
                dt = parse_ts(row.get('timestamp_utc'))
                if not dt:
                    continue
                ip = None
                observed = None
                if kind == 'auth':
                    match = ssh.search(str((row.get('payload') or {}).get('raw', '')))
                    if not match:
                        continue
                    observed = 'accepted' if match.group(1) == 'Accepted' else 'failed'
                    ip = match.group(2)
                elif kind in ('http_access', 'vpn_auth'):
                    ip = row.get('src_ip')
                    observed = 'http' if kind == 'http_access' else 'vpn'
                if not ip:
                    continue
                # Valid source IP is a genuine identity key, not a DNS inference.
                try:
                    from ipaddress import ip_address
                    ip = str(ip_address(ip))
                except ValueError:
                    continue
                hour = dt.replace(minute=0, second=0, microsecond=0)
                key = (ip, hour)
                b = buckets[key]
                b[observed] += 1
                b['hosts'].add(row.get('observed_hostname') or
                               str(row.get('source_path', '')).split('/')[0])
                b['ids'].append(row['event_id'])
                if b['time'] is None or dt > b['time']:
                    b['time'], b['last'], b['source'] = dt, row['event_id'], row
        # Create causal history of prior windows per verified remote IP.
        ordered = sorted(buckets.items(), key=lambda kv: (kv[0][1], kv[0][0]))
        histories = _dd(list)
        from datetime import timedelta
        for (ip, hour), b in ordered:
            prev = [x for t, x in histories[ip] if hour-t < timedelta(hours=24)]
            vals = [b['http'], b['accepted'], b['failed'], b['vpn'], len(b['hosts']),
                    sum(x[0] for x in prev), sum(x[1] for x in prev),
                    sum(x[2] for x in prev), sum(x[3] for x in prev)]
            features = [float(np.log1p(x)) for x in vals]
            record = {'event_id': b['last'], 'source_event_ids': b['ids'],
                      'timestamp_utc': b['time'].isoformat(), 'entity_ip': ip,
                      'source_path': b['source'].get('source_path'),
                      'source_line': b['source'].get('source_line')}
            item = (features, record, b['time'])
            if hour < cutoff_dt:
                counts['training_eligible'] += 1
                take(train_heap, max_training, item, b['last'])
            else:
                counts['scoring_eligible'] += 1
                take(eval_heap, max_scoring, item, b['last'])
            histories[ip].append((hour, vals))
            histories[ip] = [(t,v) for t,v in histories[ip] if hour-t < timedelta(hours=24)]
        counts['attributed_hourly_windows'] = len(buckets)
        feature_names = ['http_hour', 'ssh_success_hour', 'ssh_failure_hour',
                         'vpn_hour', 'observed_hosts_hour', 'http_prior24',
                         'ssh_success_prior24', 'ssh_failure_prior24', 'vpn_prior24']

    training, evaluation = chosen(train_heap), chosen(eval_heap)
    if mode == 'train' and len(training) < min_training:
        return [], {'status': 'insufficient_prior_unlabeled_training_data',
                    'agent': agent, 'minimum_training_rows': min_training,
                    'training_rows': len(training), 'counts': dict(counts),
                    'model_predicted': False}
    if mode == 'infer' and not artifact_path.is_file():
        return [], {'status': 'deployment_artifact_missing', 'agent': agent,
                    'artifact': str(artifact_path), 'model_predicted': False,
                    'counts': dict(counts)}
    if not evaluation:
        return [], {'status': 'no_later_scoring_observations',
                    'agent': agent, 'scoring_rows': 0, 'counts': dict(counts),
                    'model_predicted': False}
    X_eval = np.asarray([x[0] for x in evaluation], dtype=np.float64)
    if not np.isfinite(X_eval).all():
        raise ValueError('Non-finite scoring features')
    schema_name = ('suricata_observed_13_v1' if agent == 'traffic_monitor'
                   else 'remote_ip_hourly_9_v1')
    if mode == 'train':
        if artifact_path.exists() or metadata_path.exists():
            raise FileExistsError('Model version already exists. Choose a new version; artifacts are immutable.')
        X_train = np.asarray([x[0] for x in training], dtype=np.float64)
        if not np.isfinite(X_train).all():
            raise ValueError('Non-finite training features')
        scaler = RobustScaler().fit(X_train)
        model = IsolationForest(n_estimators=96,
                                max_samples=min(256, len(training)),
                                contamination=contamination,
                                random_state=42, n_jobs=1)
        model.fit(scaler.transform(X_train))
        from joblib import dump
        artifact_path.parent.mkdir(parents=True, exist_ok=True)
        # A model version is immutable: an existing version cannot be overwritten.
        bundle = {'agent': agent, 'version': str(model_version),
                  'feature_schema': schema_name, 'feature_names': feature_names,
                  'cutoff_utc': cutoff_dt.isoformat(),
                  'scaler': scaler, 'model': model,
                  'training_count': len(training)}
        dump(bundle, artifact_path, compress=3)
        metadata_path.write_text(json.dumps({k: v for k, v in bundle.items()
                         if k not in ('scaler', 'model')}, indent=2) + '\n', encoding='utf-8')
    else:
        # Load only trusted, locally trained artifacts; joblib uses pickle.
        from joblib import load
        bundle = load(artifact_path)
        if (bundle.get('agent') != agent or
            bundle.get('version') != str(model_version) or
            bundle.get('feature_schema') != schema_name or
            bundle.get('feature_names') != feature_names):
            raise ValueError('Stored model feature/agent contract mismatch; refusing inference')
        scaler, model = bundle['scaler'], bundle['model']
        if int(getattr(scaler, 'n_features_in_', -1)) != len(feature_names):
            raise ValueError('Stored scaler dimension mismatch')
    margins = model.decision_function(scaler.transform(X_eval))
    decisions = model.predict(scaler.transform(X_eval)) == -1
    import hashlib as _hashlib
    artifact_sha256 = _hashlib.sha256(artifact_path.read_bytes()).hexdigest()
    audit = {'status': 'scored_exploratory_deployment_baseline', 'agent': agent,
             'mode': mode, 'artifact': str(artifact_path),
             'artifact_sha256': artifact_sha256,
             'version': str(model_version), 'feature_names': feature_names,
             'training_rows': int(bundle['training_count']),
             'scoring_rows': len(evaluation), 'cutoff_utc': cutoff_dt.isoformat(),
             'scoring_fraction_sampled': len(evaluation)/max(1, counts['scoring_eligible']),
             'training_from_unlabeled_mixed_traffic': True,
             'training_source_may_contain_attacks': True,
             'pretrained_checkpoint_reused': False,
             'independently_validated': False, 'model_type': 'IsolationForest',
             'feature_scope': 'observable_suricata_flows' if agent == 'traffic_monitor'
                              else 'observable_remote_ip_hourly_auth_http_vpn',
             'counts': dict(counts), 'model_predicted': True}
    model_tag = f'{agent}:{model_version}:{artifact_sha256[:16]}'
    results = []
    for (_, row, dt), margin, decision in zip(evaluation, margins, decisions):
        results.append({
            'site_id': site_id, 'dataset_id': dataset_id,
            'event_id': row['event_id'],
            'timestamp': row.get('timestamp_utc') or dt.isoformat(),
            'source_event_ids': row.get('source_event_ids', [row['event_id']]),
            'agent': agent, 'decision': int(decision),
            'score': float(-margin), 'score_kind': 'isolation_forest_negative_margin',
            'threshold': 0.0, 'model': model_tag,
            'model_family': 'versioned_deployment_baseline',
            'original_frozen_checkpoint_used': False,
            'ground_truth_used_in_inference': False,
            'verified_event_alignment': False,
            'feature_schema': 'suricata_observed_13_v1' if agent == 'traffic_monitor'
                              else 'remote_ip_hourly_9_v1',
            'independently_validated': False,
            'source_path': row.get('source_path'),
            'source_line': row.get('source_line')})
    return results, audit


# MA_IDS_FEDERATED_CHECKPOINT_REGISTRY_V1
from ma_ids.integration.federated_checkpoint_registry import (
    load_federated_checkpoint,
    validate_native_observation,
)



# MA_IDS_NATIVE_EVIDENCE_V1
def collect_native_federated_evidence(
    *,
    adfa_trace_paths=None,
    silrad_dataset_path=None,
    silrad_split="test",
):
    """Collect genuine native evidence without synthesizing features.

    This is evidence collection, not cross-agent incident correlation.
    No model prediction is made for an unavailable input.
    """
    import numpy as np
    from pathlib import Path

    from ma_ids.integration.native_specialist_scoring import (
        score_adfa_syscall_sequences,
        score_silrad_native_split,
    )

    findings = {}

    if adfa_trace_paths is None:
        findings["privilege_escalation"] = {
            "status": "not_scored",
            "reason": "No native ADFA-LD syscall traces supplied",
        }
    else:
        from scripts.train_privilege_sac_ngram import (
            read_trace, trace_windows, WINDOW,
        )

        traces = list(adfa_trace_paths)
        if not traces:
            raise ValueError("ADFA_TRACE_PATHS_EMPTY")

        sequences = []
        per_trace = []

        for item in traces:
            path = Path(item)
            if not path.is_file():
                raise FileNotFoundError(path)

            sequence = read_trace(path)
            if (
                len(sequence) < WINDOW
                or any(
                    not isinstance(x, (int, np.integer))
                    for x in sequence
                )
            ):
                raise ValueError(
                    f"INVALID_NATIVE_ADFA_TRACE: {path}"
                )

            windows = trace_windows(sequence)
            if not windows:
                raise ValueError(f"NO_NATIVE_ADFA_WINDOWS: {path}")

            per_trace.append((str(path), len(windows)))
            sequences.extend(windows)

        result = score_adfa_syscall_sequences(sequences)
        scores = result["scores"]

        trace_evidence = []
        offset = 0
        for path, count in per_trace:
            trace_scores = scores[offset:offset + count]
            max_score = float(np.max(trace_scores))
            trace_evidence.append({
                "source": path,
                "window_count": count,
                "max_window_score": max_score,
                "alert": bool(max_score >= result["threshold"]),
            })
            offset += count

        findings["privilege_escalation"] = {
            "status": "analyzed_native",
            "model": "federated_SAC",
            "task": "ADFA-LD host attack risk scoring",
            "window_count": len(sequences),
            "threshold": float(result["threshold"]),
            "trace_evidence": trace_evidence,
            "checkpoint_sha256": result["checkpoint_sha256"],
        }

    if silrad_dataset_path is None:
        findings["file_integrity"] = {
            "status": "not_scored",
            "reason": "No native SILRAD dataset supplied",
        }
    else:
        result = score_silrad_native_split(
            silrad_dataset_path, silrad_split
        )
        findings["file_integrity"] = {
            "status": "analyzed_native",
            "model": "federated_DQN",
            "task": "SILRAD file-focused detection",
            "split": silrad_split,
            "observation_count": int(len(result["scores"])),
            "predicted_alerts": int(
                np.count_nonzero(result["predictions"])
            ),
            "score_type": "q_alert_minus_q_normal",
            "threshold": float(result["threshold"]),
            "checkpoint_sha256": result["checkpoint_sha256"],
        }

    return {
        "evidence_type": "native_federated_model_inference",
        "incident_decision_performed": False,
        "ground_truth_used_for_predictions": False,
        "findings": findings,
    }



# MA_IDS_UNIFIED_NATIVE_REPORT_V1
_original_run_five_agent_investigation = run_five_agent_investigation


def run_five_agent_investigation(
    telemetry_directory,
    *,
    site_id="sim_site_0",
    inference_adapters=None,
    native_evidence=None,
):
    """Existing investigation plus separately identified native evidence.

    Native benchmark evidence must never be interpreted as
    correlated incidents in the live telemetry.
    """
    report = _original_run_five_agent_investigation(
        telemetry_directory,
        site_id=site_id,
        inference_adapters=inference_adapters,
    )

    if not isinstance(report, dict):
        raise ValueError("INVALID_INVESTIGATION_REPORT")

    report = dict(report)
    report["native_federated_evidence"] = {}
    report["cross_dataset_incident_correlation"] = False

    if native_evidence is None:
        return report

    if not isinstance(native_evidence, dict):
        raise ValueError("INVALID_NATIVE_EVIDENCE")

    if (
        native_evidence.get("evidence_type")
        != "native_federated_model_inference"
        or native_evidence.get("incident_decision_performed") is not False
        or native_evidence.get("ground_truth_used_for_predictions") is not False
    ):
        raise ValueError("UNVERIFIED_NATIVE_EVIDENCE_CONTRACT")

    findings = native_evidence.get("findings")
    if not isinstance(findings, dict):
        raise ValueError("INVALID_NATIVE_FINDINGS")

    allowed = {"privilege_escalation", "file_integrity"}

    if set(findings) - allowed:
        raise ValueError("UNKNOWN_NATIVE_SPECIALIST")

    for agent, finding in findings.items():
        if (
            not isinstance(finding, dict)
            or finding.get("status")
            not in {"analyzed_native", "not_scored"}
        ):
            raise ValueError("INVALID_NATIVE_FINDING")

    report["native_federated_evidence"] = {
        agent: dict(finding)
        for agent, finding in findings.items()
    }

    # Never insert native dataset evidence into live analyzed_agents,
    # findings, alerts or incident decisions.
    return report



# MA_IDS_FIVE_AGENT_VERIFICATION_V1
def verify_five_agent_native_integration(
    *,
    adfa_trace_paths,
    silrad_dataset_path,
    output_path=None,
):
    """Verify five registered checkpoints and native Agent 3/4 inference.

    Agents without a verified native observation pipeline remain not_scored.
    No cross-dataset incident correlation is attempted.
    """
    import gc
    import json
    from datetime import datetime, timezone
    from pathlib import Path

    from ma_ids.integration.federated_checkpoint_registry import (
        load_federated_checkpoint,
    )

    agents = (
        "traffic_monitor",
        "behavior_analyst",
        "privilege_escalation",
        "file_integrity",
        "lateral_movement",
    )

    report = {
        "schema_version": 1,
        "verification_type": "native_federated_integration",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "cross_dataset_incident_correlation": False,
        "incident_decision_performed": False,
        "ground_truth_used_for_predictions": False,
        "checkpoint_verification": {},
        "findings": {},
    }

    # Verify each checkpoint independently and release its model.
    for agent in agents:
        loaded = load_federated_checkpoint(agent)
        report["checkpoint_verification"][agent] = {
            "status": "verified",
            "algorithm": loaded["algorithm"],
            "input_dimensions": loaded["input_dimensions"],
            "sha256": loaded["sha256"],
        }
        del loaded
        gc.collect()

    # Existing native evidence collector uses frozen preprocessing,
    # checkpoint hashes and saved validation thresholds.
    native = collect_native_federated_evidence(
        adfa_trace_paths=adfa_trace_paths,
        silrad_dataset_path=silrad_dataset_path,
        silrad_split="test",
    )

    if (
        native.get("incident_decision_performed") is not False
        or native.get("ground_truth_used_for_predictions") is not False
    ):
        raise ValueError("UNSAFE_NATIVE_EVIDENCE")

    native_findings = native["findings"]

    for agent in agents:
        if agent in native_findings:
            report["findings"][agent] = native_findings[agent]
        else:
            report["findings"][agent] = {
                "status": "not_scored",
                "reason": (
                    "Native federated observation construction "
                    "and preprocessing not yet validated"
                ),
                "checkpoint_verified": True,
            }

    assert set(report["findings"]) == set(agents)

    for agent in ("traffic_monitor", "behavior_analyst",
                  "lateral_movement"):
        if report["findings"][agent]["status"] != "not_scored":
            raise ValueError("UNVERIFIED_AGENT_MARKED_SCORED")

    for agent in ("privilege_escalation", "file_integrity"):
        if report["findings"][agent]["status"] != "analyzed_native":
            raise ValueError("NATIVE_INFERENCE_NOT_COMPLETED")

    if output_path is not None:
        destination = Path(output_path)
        destination.parent.mkdir(parents=True, exist_ok=True)

        # Prevent accidental overwrite of previous evidence.
        with destination.open("x", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
            f.write("\n")

    return report
