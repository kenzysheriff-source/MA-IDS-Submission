
"""MA-IDS: policy-controlled coordination of native detector evidence.

Input predictions must already have been produced by the real specialist
detectors and linked to the same event by an upstream trusted adapter.

This module performs no model training and no synthetic inference.
"""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from math import isfinite

from ma_ids.federated.coordinator import FederatedCoordinator
from ma_ids.federated.knowledge_policy_matrix import (
    APPROVED_EDGES,
    build_five_agent_rules,
)
from ma_ids.federated.paper_coordination_round import (
    PaperCoordinationRound,
    UploadEnvelope,
)
from ma_ids.federated.site_registry import (
    AgentDeployment,
    FederatedSite,
    SiteRegistry,
)
from ma_ids.integration.evidence import AgentEvidence
from ma_ids.integration.incident_coordinator import (
    IncidentCoordinator,
    IncidentDefinition,
    IncidentMember,
)


SPECIALISTS = (
    "traffic_monitor",
    "behavior_analyst",
    "privilege_escalation",
    "file_integrity",
    "lateral_movement",
)


@dataclass(frozen=True)
class NativePrediction:
    site_id: str
    dataset_id: str
    event_id: str
    agent: str
    timestamp: str
    decision: int
    score: float | None
    score_kind: str | None
    verified_event_alignment: bool = False


def utc_hour(timestamp: str) -> str:
    """Normalize a real UTC timestamp to the policy's hourly bucket."""
    dt = datetime.fromisoformat(
        timestamp.replace("Z", "+00:00")
    )

    if dt.tzinfo is None:
        raise ValueError("Timestamp must include a timezone")

    dt = dt.astimezone(timezone.utc)
    return dt.replace(
        minute=0,
        second=0,
        microsecond=0,
    ).strftime("%Y-%m-%dT%H:%M:%SZ")


def correlation_token(
    site_id: str,
    dataset_id: str,
    event_id: str,
) -> str:
    """Create an opaque token for one verified event identity."""
    identity = "\x00".join((site_id, dataset_id, event_id))
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()


def validate_prediction(row: NativePrediction) -> None:
    if not isinstance(row, NativePrediction):
        raise TypeError("NativePrediction required")

    if not all((
        row.site_id,
        row.dataset_id,
        row.event_id,
        row.agent,
        row.timestamp,
    )):
        raise ValueError("Missing native prediction identity")

    if row.agent not in SPECIALISTS:
        raise ValueError("Unknown specialist")

    if type(row.decision) is not int or row.decision not in (0, 1):
        raise ValueError("Invalid native decision")

    utc_hour(row.timestamp)

    if row.score is not None:
        if (
            isinstance(row.score, bool)
            or not isinstance(row.score, (int, float))
            or not isfinite(row.score)
        ):
            raise ValueError("Invalid native score")

        if not row.score_kind:
            raise ValueError("Score kind must be documented")

    if type(row.verified_event_alignment) is not bool:
        raise ValueError("Invalid alignment verification flag")


def normalized_risk(row: NativePrediction) -> float | None:
    """Accept only explicitly normalized risk, not raw Q/SAC scores.

    A normalized score is not automatically a calibrated probability.
    """
    if row.score is None:
        return None

    if row.score_kind not in {
        "normalized_risk",
        "calibrated_probability",
        "ranking_percentile",
    }:
        return None

    score = float(row.score)

    if not 0 <= score <= 1:
        raise ValueError("Normalized score outside [0, 1]")

    return score


def build_registry(site_id: str) -> SiteRegistry:
    registry = SiteRegistry()

    registry.register(
        FederatedSite(
            site_id=site_id,
            deployments=tuple(
                AgentDeployment(specialist=name)
                for name in SPECIALISTS
            ),
        )
    )

    return registry


def run_scored_coordination(
    predictions: list[NativePrediction],
    *,
    site_id: str,
    rule: str = "majority",
) -> dict:
    """Coordinate real, verified, event-aligned specialist findings.

    Only exact same-dataset, same-event predictions are grouped.
    Knowledge sharing is restricted to the approved policy edges.
    Missing specialists remain missing in incident decisions.
    """
    if not site_id:
        raise ValueError("Site ID required")

    rows = tuple(predictions)

    seen = set()
    groups = {}

    for row in rows:
        validate_prediction(row)

        if row.site_id != site_id:
            raise ValueError("Cross-site predictions are not allowed")

        key = (row.dataset_id, row.event_id, row.agent)

        if key in seen:
            raise ValueError(f"Duplicate specialist evidence: {key}")

        seen.add(key)

        groups.setdefault(
            (row.dataset_id, row.event_id), []
        ).append(row)

    registry = build_registry(site_id)

    coordinator = FederatedCoordinator(
        settings=None,
        execution_mode="simulation",
    )

    coordinator.configure_knowledge_sharing(
        registry=registry,
        rules=build_five_agent_rules(site_id),
    )

    uploads = []
    incident_definitions = []
    evidence = []

    for (dataset_id, event_id), members in sorted(groups.items()):
        hours = {utc_hour(row.timestamp) for row in members}

        if len(hours) != 1:
            raise ValueError(
                "Same event has conflicting UTC time buckets"
            )

        token = correlation_token(
            site_id, dataset_id, event_id
        )

        available_agents = {row.agent for row in members}

        for row in members:
            evidence.append(
                AgentEvidence(
                    dataset_id=row.dataset_id,
                    event_id=row.event_id,
                    agent=row.agent,
                    decision=row.decision,
                    score=row.score,
                    score_kind=row.score_kind,
                )
            )

        incident_definitions.append(
            IncidentDefinition(
                site_id=site_id,
                incident_id=token,
                members=tuple(
                    IncidentMember(
                        dataset_id=row.dataset_id,
                        event_id=row.event_id,
                        agent=row.agent,
                    )
                    for row in members
                ),
                provenance="exact_same_dataset_event",
            )
        )

        # An identical event ID is not sufficient unless an upstream
        # adapter actually verified the provenance.
        if not all(
            row.verified_event_alignment for row in members
        ):
            continue

        for row in members:
            if row.decision != 1:
                continue

            risk = normalized_risk(row)

            if risk is None:
                continue

            for source, recipient, signal in APPROVED_EDGES:
                if source != row.agent:
                    continue

                if recipient not in available_agents:
                    continue

                payload = {
                    "site_id": site_id,
                    "source_agent": source,
                    "recipient_agent": recipient,
                    "signal_type": signal,
                    "risk_band": (
                        "critical" if risk >= 0.9
                        else "high" if risk >= 0.7
                        else "medium" if risk >= 0.4
                        else "low"
                    ),
                    "risk_score": risk,
                    "time_bucket": next(iter(hours)),
                    "correlation_token": token,
                    "purpose": "cross_agent_context",
                }

                uploads.append(
                    UploadEnvelope(
                        payload=payload,
                        authenticated_site=site_id,
                        authenticated_agent=source,
                    )
                )

    # Real authorization, routing, context fusion and delivery.
    round_result = PaperCoordinationRound(
        coordinator
    ).run(uploads)

    # Real incident coordination using only supplied evidence.
    incident_coordinator = IncidentCoordinator(
        required_agents=SPECIALISTS,
        rule=rule,
    )

    decisions = incident_coordinator.decide(
        incident_definitions,
        evidence,
    )

    plans = incident_coordinator.plan_investigations(
        decisions,
        # Only observed specialists are confirmed runnable for this incident.
        # Absent modalities are not automatically available to call.
        available_agents=tuple(name for name in SPECIALISTS if any(
            row.agent == name for row in rows)),
    )

    return {
        "site_id": site_id,
        "native_predictions": len(rows),
        "unique_events": len(groups),
        "knowledge_uploads": round_result.upload_count,
        "context_deliveries": round_result.context_count,
        "federated_exchange_performed": (
            round_result.upload_count > 0
        ),
        "deliveries": [
            asdict(item) for item in round_result.deliveries
        ],
        "incident_decisions_performed": bool(decisions),
        "incident_decisions": [
            asdict(item) for item in decisions
        ],
        "investigation_plans": plans,
        "recipient_model_reassessment_performed": False,
        "model_training_performed": False,
    }
