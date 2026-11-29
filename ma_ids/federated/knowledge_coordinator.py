"""Fail-closed, minimized specialist context exchange. No raw telemetry is accepted.

This module performs routing, NOT federated parameter aggregation or online RL learning.
The caller must authenticate the sender, bind sender/receiver to a trusted site registry,
and implement secure transport outside this module.
"""
from __future__ import annotations

from dataclasses import dataclass, fields
from datetime import datetime, timezone
from math import isfinite
from typing import Mapping, Optional

SPECIALISTS = frozenset({
    'traffic_monitor', 'behavior_analyst', 'privilege_escalation',
    'file_integrity', 'lateral_movement',
})
SIGNAL_TYPES = frozenset({
    'behavior_anomaly', 'network_anomaly', 'host_attack_indicator',
    'file_change_anomaly', 'lateral_movement_indicator',
})
RISK_BANDS = frozenset({'low', 'medium', 'high', 'critical'})
PURPOSE = 'cross_agent_context'

class KnowledgePolicyError(ValueError):
    """Signal or routing policy rejected the exchange."""

@dataclass(frozen=True)
class KnowledgeSignal:
    site_id: str
    source_agent: str
    recipient_agent: str
    signal_type: str
    risk_band: str
    time_bucket: str
    correlation_token: str
    purpose: str = PURPOSE
    # No probability semantics unless producer has independently calibrated it.
    risk_score: Optional[float] = None

@dataclass(frozen=True)
class ContextMessage:
    site_id: str
    recipient_agent: str
    source_agent: str
    context_type: str
    severity: str
    time_bucket: str
    correlation_token: str
    risk_score: Optional[float]
    verified_ground_truth: bool = False

@dataclass(frozen=True)
class SharingRule:
    site_id: str
    source_agent: str
    recipient_agent: str
    signal_type: str
    purpose: str = PURPOSE

class KnowledgeCoordinator:
    """Schema-bound, deny-by-default router for same-site sharing only.

    Registry is the live project's SiteRegistry and MUST expose get(site_id).
    The returned site MUST expose deployments, with specialist/enabled fields.
    Caller authentication and token generation are outside the module.
    """
    def __init__(self, registry, rules: tuple[SharingRule, ...]):
        self.registry = registry
        self.rules = frozenset(rules)

    @staticmethod
    def _validate_text(value, field, limit=128):
        if not isinstance(value, str) or not value or len(value) > limit:
            raise KnowledgePolicyError(f'invalid_{field}')
        if any(ord(c) < 32 or ord(c) == 127 for c in value):
            raise KnowledgePolicyError(f'invalid_{field}')

    @classmethod
    def parse(cls, payload: Mapping) -> KnowledgeSignal:
        if not isinstance(payload, Mapping):
            raise KnowledgePolicyError('invalid_payload')
        allowed = {f.name for f in fields(KnowledgeSignal)}
        if set(payload) - allowed:
            raise KnowledgePolicyError('unexpected_fields')
        try:
            signal = KnowledgeSignal(**payload)
        except (TypeError, ValueError) as exc:
            raise KnowledgePolicyError('invalid_signal_fields') from exc
        for field in ('site_id', 'source_agent', 'recipient_agent', 'signal_type',
                      'risk_band', 'time_bucket', 'correlation_token', 'purpose'):
            cls._validate_text(getattr(signal, field), field)
        if signal.source_agent not in SPECIALISTS or signal.recipient_agent not in SPECIALISTS:
            raise KnowledgePolicyError('unknown_specialist')
        if signal.source_agent == signal.recipient_agent:
            raise KnowledgePolicyError('same_agent_not_cross_agent')
        if signal.signal_type not in SIGNAL_TYPES or signal.risk_band not in RISK_BANDS:
            raise KnowledgePolicyError('unknown_signal_type_or_risk_band')
        if signal.purpose != PURPOSE:
            raise KnowledgePolicyError('invalid_purpose')
        # An opaque token is mandatory; do not allow raw email/IP/name-looking tokens.
        token = signal.correlation_token
        if not (16 <= len(token) <= 128) or not all(c.isalnum() or c in '-_' for c in token) or '@' in token or '.' in token:
            raise KnowledgePolicyError('invalid_correlation_token')
        try:
            parsed = datetime.fromisoformat(signal.time_bucket.replace('Z', '+00:00'))
            if parsed.tzinfo is None or parsed.utcoffset() != timezone.utc.utcoffset(parsed):
                raise ValueError('UTC bucket required')
            if parsed.minute != 0 or parsed.second != 0 or parsed.microsecond != 0:
                raise ValueError('hour bucket required')
        except (ValueError, TypeError) as exc:
            raise KnowledgePolicyError('invalid_time_bucket') from exc
        if signal.risk_score is not None:
            if isinstance(signal.risk_score, bool) or not isinstance(signal.risk_score, (int, float)) or not isfinite(signal.risk_score) or not 0 <= signal.risk_score <= 1:
                raise KnowledgePolicyError('invalid_risk_score')
        return signal

    def _deployed(self, site_id: str, specialist: str) -> bool:
        try:
            site = self.registry.get(site_id)
        except (LookupError, KeyError, ValueError):
            return False
        if site is None:
            return False
        return any(d.specialist == specialist and d.enabled for d in site.deployments)

    def route(self, payload: Mapping, *, authenticated_site: str,
              authenticated_agent: str) -> ContextMessage:
        """Trusted transport identity MUST be supplied by caller, never taken from payload."""
        signal = self.parse(payload)
        if signal.site_id != authenticated_site or signal.source_agent != authenticated_agent:
            raise KnowledgePolicyError('sender_identity_mismatch')
        if not self._deployed(signal.site_id, signal.source_agent) or not self._deployed(signal.site_id, signal.recipient_agent):
            raise KnowledgePolicyError('site_or_specialist_not_authorized')
        rule = SharingRule(signal.site_id, signal.source_agent,
                           signal.recipient_agent, signal.signal_type, signal.purpose)
        if rule not in self.rules:
            raise KnowledgePolicyError('sharing_rule_not_allowed')
        # Explicit construction prevents accidental forwarding of extra source fields.
        return ContextMessage(
            site_id=signal.site_id,
            recipient_agent=signal.recipient_agent,
            source_agent=signal.source_agent,
            context_type=signal.signal_type,
            severity=signal.risk_band,
            time_bucket=signal.time_bucket,
            correlation_token=signal.correlation_token,
            risk_score=signal.risk_score,
        )
