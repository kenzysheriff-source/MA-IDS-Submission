
"""Privacy-minimized fusion and specialist-specific context delivery.

Consumes ContextMessage objects that have already passed through
the FederatedCoordinator's authenticated policy routing.

This module does NOT provide differential privacy, authentication,
secure aggregation, or trainable encoder updates.
"""

from dataclasses import dataclass
from datetime import datetime
from math import isfinite

SPECIALISTS = (
    "traffic_monitor",
    "behavior_analyst",
    "privilege_escalation",
    "file_integrity",
    "lateral_movement",
)

ALGORITHMS = {
    "traffic_monitor": "DQN",
    "behavior_analyst": "PPO",
    "privilege_escalation": "SAC",
    "file_integrity": "DQN",
    "lateral_movement": "GAT",
}


@dataclass(frozen=True)
class SharedThreatContext:
    site_id: str
    recipient_agent: str
    correlation_token: str
    time_bucket: str
    features: tuple[float, ...]
    contributing_sources: tuple[str, ...]


@dataclass(frozen=True)
class SpecialistDelivery:
    recipient_agent: str
    algorithm: str
    delivery_type: str
    context: SharedThreatContext


def _valid_time_bucket(value: str) -> bool:
    try:
        parsed = datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ")
        return parsed.minute == 0 and parsed.second == 0
    except (TypeError, ValueError):
        return False


class SharedContextFusion:
    """Fuses context from already-authorized coordinator messages."""

    def __init__(self, registry=None):
        self.registry = registry

    def fuse(
        self,
        *,
        site_id: str,
        recipient_agent: str,
        correlation_token: str,
        time_bucket: str,
        messages,
    ) -> SharedThreatContext:
        if not site_id or not correlation_token:
            raise ValueError("Missing context identity")

        if recipient_agent not in SPECIALISTS:
            raise ValueError("Unknown recipient agent")

        if not _valid_time_bucket(time_bucket):
            raise ValueError("Invalid UTC hourly time bucket")

        # Reject cross-site or unrelated inputs, rather than silently
        # mixing them into a common threat narrative.
        source_scores = {}

        for msg in messages:
            required = (
                "site_id", "recipient_agent", "source_agent",
                "context_type", "correlation_token",
                "time_bucket", "risk_score",
                "verified_ground_truth",
            )

            if any(not hasattr(msg, key) for key in required):
                raise ValueError("Invalid context schema")

            if (
                msg.site_id != site_id
                or msg.recipient_agent != recipient_agent
                or msg.correlation_token != correlation_token
                or msg.time_bucket != time_bucket
            ):
                raise ValueError("CONTEXT_SCOPE_MISMATCH")

            if msg.source_agent not in SPECIALISTS:
                raise ValueError("Unknown context source")

            if msg.source_agent == recipient_agent:
                raise ValueError("Self-context is not cross-agent evidence")

            if msg.verified_ground_truth is not False:
                raise ValueError("Context is not verified ground truth")

            # Validate the actual source/recipient/signal policy.
            # Do not make this module another independent policy
            # authority: use the existing project policy matrix.
            from ma_ids.federated.knowledge_policy_matrix import (
                APPROVED_EDGES,
            )

            if (
                msg.source_agent,
                recipient_agent,
                msg.context_type,
            ) not in APPROVED_EDGES:
                raise ValueError("UNAUTHORIZED_CONTEXT_ROUTE")

            if msg.source_agent in source_scores:
                raise ValueError("DUPLICATE_SOURCE_CONTEXT")

            if msg.risk_score is None:
                raise ValueError("Numeric risk score required for fusion")

            if isinstance(msg.risk_score, (bool, str, bytes)):
                raise ValueError("Invalid risk score")

            score = float(msg.risk_score)

            if not isfinite(score) or not 0 <= score <= 1:
                raise ValueError("Risk score outside [0, 1]")

            source_scores[msg.source_agent] = score

        risk_features = tuple(
            source_scores.get(agent, 0.0)
            for agent in SPECIALISTS
        )

        normalized_count = len(source_scores) / len(SPECIALISTS)

        return SharedThreatContext(
            site_id=site_id,
            recipient_agent=recipient_agent,
            correlation_token=correlation_token,
            time_bucket=time_bucket,
            features=risk_features + (normalized_count,),
            contributing_sources=tuple(
                agent for agent in SPECIALISTS
                if agent in source_scores
            ),
        )

    def reformulate(
        self,
        context: SharedThreatContext,
    ) -> SpecialistDelivery:
        algorithm = ALGORITHMS[context.recipient_agent]

        delivery_types = {
            "DQN": "state_context_features",
            "PPO": "rollout_boundary_context",
            "SAC": "state_risk_prior",
            "GAT": "graph_node_context",
        }

        return SpecialistDelivery(
            recipient_agent=context.recipient_agent,
            algorithm=algorithm,
            delivery_type=delivery_types[algorithm],
            context=context,
        )
