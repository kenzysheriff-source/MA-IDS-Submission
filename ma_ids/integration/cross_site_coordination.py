"""Opt-in one-specialist-per-segment, cross-site *metadata* coordination.

This module does not transport messages, authenticate network peers, share raw
telemetry, retrain agents, or claim incident-level detection improvement.
Callers must establish sender identity using a trusted authenticated transport.

The existing same-site KnowledgeCoordinator is deliberately left unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Mapping

from ma_ids.federated.knowledge_coordinator import (
    KnowledgeCoordinator,
    KnowledgePolicyError,
)


@dataclass(frozen=True)
class CrossSiteSharingRule:
    source_site_id: str
    destination_site_id: str
    source_agent: str
    recipient_agent: str
    signal_type: str
    purpose: str = "cross_agent_context"


@dataclass(frozen=True)
class RoutedContext:
    source_site_id: str
    destination_site_id: str
    source_agent: str
    recipient_agent: str
    signal_type: str
    risk_band: str
    time_bucket: str
    correlation_token: str
    risk_score: float | None
    verified_ground_truth: bool = False


def validate_single_specialist_sites(registry) -> None:
    """Require precisely one enabled specialist per registered site.

    This is an opt-in deployment-profile check; legacy simulation registries
    may hold multiple specialists and are not modified.
    """
    sites = registry.list_sites()
    if not sites:
        raise KnowledgePolicyError("empty_site_registry")
    for site in sites:
        enabled = [d.specialist for d in site.deployments if d.enabled]
        if len(enabled) != 1:
            raise KnowledgePolicyError(
                f"site_requires_exactly_one_enabled_specialist:{site.site_id}"
            )


class CrossSiteKnowledgeCoordinator:
    """Fail-closed authorization of a metadata-only cross-site message.

    Parsing reuses the existing schema (and its no-raw-telemetry restrictions).
    An explicit allow rule, sender binding, receiver deployment and two
    distinct registered sites are required. Transport is an external concern.
    """

    def __init__(self, registry, rules: tuple[CrossSiteSharingRule, ...]):
        validate_single_specialist_sites(registry)
        self.registry = registry
        self.rules = frozenset(rules)

    def _registered_specialist(self, site_id: str, agent: str) -> bool:
        try:
            site = self.registry.get(site_id)
        except (LookupError, KeyError, ValueError):
            return False
        return any(d.specialist == agent and d.enabled for d in site.deployments)

    def route(
        self,
        payload: Mapping,
        *,
        authenticated_site: str,
        authenticated_agent: str,
        destination_site: str,
    ) -> RoutedContext:
        signal = KnowledgeCoordinator.parse(payload)
        if signal.site_id != authenticated_site or signal.source_agent != authenticated_agent:
            raise KnowledgePolicyError("sender_identity_mismatch")
        if destination_site == authenticated_site:
            raise KnowledgePolicyError("cross_site_route_requires_distinct_sites")
        if not self._registered_specialist(authenticated_site, authenticated_agent):
            raise KnowledgePolicyError("unregistered_sender")
        if not self._registered_specialist(destination_site, signal.recipient_agent):
            raise KnowledgePolicyError("unregistered_receiver")
        rule = CrossSiteSharingRule(
            authenticated_site, destination_site,
            authenticated_agent, signal.recipient_agent,
            signal.signal_type, signal.purpose,
        )
        if rule not in self.rules:
            raise KnowledgePolicyError("cross_site_rule_not_allowed")
        return RoutedContext(
            source_site_id=authenticated_site,
            destination_site_id=destination_site,
            source_agent=authenticated_agent,
            recipient_agent=signal.recipient_agent,
            signal_type=signal.signal_type,
            risk_band=signal.risk_band,
            time_bucket=signal.time_bucket,
            correlation_token=signal.correlation_token,
            risk_score=signal.risk_score,
        )


@dataclass(frozen=True)
class CrossSiteCorrelationRule:
    """Explicit permission to correlate alerts from these two site/agent identities."""
    left_site: str
    left_agent: str
    right_site: str
    right_agent: str


@dataclass(frozen=True)
class SpecialistAlert:
    site_id: str
    agent: str
    event_id: str
    timestamp: str
    correlation_token: str
    decision: int


@dataclass(frozen=True)
class PrioritizedAlert:
    source: SpecialistAlert
    priority: str
    corroborating_agents: tuple[str, ...]
    corroborating_sites: tuple[str, ...]


def prioritize_cross_site_alerts(
    alerts: list[SpecialistAlert],
    *,
    registry,
    allowed_pairs: tuple[CrossSiteCorrelationRule, ...],
    max_seconds: int = 300,
) -> list[PrioritizedAlert]:
    """Preserve every original positive alert; add corroboration as metadata.

    A match requires the same opaque token, a distinct specialist AND site,
    an explicit authorization edge, and an absolute timestamp separation
    within max_seconds. This is not detection ground truth and never suppresses an alert.
    """
    validate_single_specialist_sites(registry)
    allowed = frozenset(allowed_pairs)
    if not isinstance(max_seconds, int) or isinstance(max_seconds, bool) or max_seconds < 0:
        raise ValueError("invalid_correlation_window")

    seen = set()
    parsed = []
    for item in alerts:
        if not isinstance(item, SpecialistAlert):
            raise TypeError("SpecialistAlert required")
        if not item.site_id or not item.agent or not item.event_id:
            raise ValueError("missing_alert_identity")
        if item.decision not in (0, 1) or type(item.decision) is not int:
            raise ValueError("invalid_decision")
        if not CrossSiteKnowledgeCoordinator(registry, ())._registered_specialist(item.site_id, item.agent):
            raise KnowledgePolicyError("alert_source_not_registered")
        # Reuse the strict opaque-token and time-bucket validation policy.
        # Full event timestamps are allowed here, but timestamps must be UTC.
        token = item.correlation_token
        if not isinstance(token, str) or not (16 <= len(token) <= 128):
            raise ValueError("invalid_correlation_token")
        if not all(ch.isalnum() or ch in "-_" for ch in token) or "." in token or "@" in token:
            raise ValueError("invalid_correlation_token")
        dt = datetime.fromisoformat(item.timestamp.replace("Z", "+00:00"))
        if dt.tzinfo is None or dt.utcoffset() != timezone.utc.utcoffset(dt):
            raise ValueError("timestamp_must_be_UTC")
        identity = (item.site_id, item.agent, item.event_id)
        if identity in seen:
            raise ValueError("duplicate_alert")
        seen.add(identity)
        parsed.append((item, dt))

    output = []
    for item, dt in parsed:
        if item.decision == 0:
            continue
        corroborators = [
            other for other, other_dt in parsed
            if other.decision == 1
            and other is not item
            and other.correlation_token == item.correlation_token
            and other.site_id != item.site_id
            and other.agent != item.agent
            and (
                CrossSiteCorrelationRule(item.site_id, item.agent, other.site_id, other.agent) in allowed
                or CrossSiteCorrelationRule(other.site_id, other.agent, item.site_id, item.agent) in allowed
            )
            and abs((other_dt - dt).total_seconds()) <= max_seconds
        ]
        output.append(PrioritizedAlert(
            source=item,
            priority="corroborated" if corroborators else "original",
            corroborating_agents=tuple(sorted({a.agent for a in corroborators})),
            corroborating_sites=tuple(sorted({a.site_id for a in corroborators})),
        ))
    return output
