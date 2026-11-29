"""Explicit same-site knowledge-sharing policy for the five MA-IDS specialists.

Proposed research policy: each edge must be reviewed for actual deployments,
linked evidence and purpose before production use. No cross-site rules are made.
No model weights or raw telemetry are shared by this component.
"""
from __future__ import annotations

from ma_ids.federated.knowledge_coordinator import SharingRule

# (producer, recipient, approved signal category)
# A policy edge is permission, not automatic delivery or model training.
APPROVED_EDGES: tuple[tuple[str, str, str], ...] = (
    ("behavior_analyst", "traffic_monitor", "behavior_anomaly"),
    ("traffic_monitor", "lateral_movement", "network_anomaly"),
    ("privilege_escalation", "behavior_analyst", "host_attack_indicator"),
    ("privilege_escalation", "file_integrity", "host_attack_indicator"),
    ("file_integrity", "privilege_escalation", "file_change_anomaly"),
    ("lateral_movement", "traffic_monitor", "lateral_movement_indicator"),
)


def build_five_agent_rules(site_id: str) -> tuple[SharingRule, ...]:
    """Make explicit allowlist entries for ONE trusted site.

    The caller must supply a site ID from an authenticated provisioning flow,
    never from a received signal. Unregistered or disabled deployments remain
    rejected by KnowledgeCoordinator.route().
    """
    if not isinstance(site_id, str) or not site_id or len(site_id) > 128:
        raise ValueError("invalid_site_id")
    if any(ord(c) < 32 or ord(c) == 127 for c in site_id):
        raise ValueError("invalid_site_id")
    return tuple(
        SharingRule(
            site_id=site_id,
            source_agent=source,
            recipient_agent=recipient,
            signal_type=signal,
        )
        for source, recipient, signal in APPROVED_EDGES
    )
