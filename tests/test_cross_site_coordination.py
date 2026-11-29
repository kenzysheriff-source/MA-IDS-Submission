"""Contract tests for the opt-in cross-segment deployment profile.

No datasets, checkpoints or online infrastructure are needed.
Run: python -m unittest tests.test_cross_site_coordination -v
"""
import unittest

from ma_ids.federated.site_registry import SiteRegistry, FederatedSite, AgentDeployment
from ma_ids.federated.knowledge_coordinator import KnowledgePolicyError
from ma_ids.integration.cross_site_coordination import (
    CrossSiteKnowledgeCoordinator, CrossSiteSharingRule, CrossSiteCorrelationRule, SpecialistAlert,
    prioritize_cross_site_alerts, validate_single_specialist_sites,
)


TOKEN = "opaque_token_0123456789abcdef"


def registry():
    r = SiteRegistry()
    r.register(FederatedSite("network", (AgentDeployment("traffic_monitor"),)))
    r.register(FederatedSite("identity", (AgentDeployment("lateral_movement"),)))
    return r


def signal(**overrides):
    result = dict(
        site_id="network",
        source_agent="traffic_monitor",
        recipient_agent="lateral_movement",
        signal_type="network_anomaly",
        risk_band="high",
        time_bucket="2026-11-22T10:00:00Z",
        correlation_token=TOKEN,
        purpose="cross_agent_context",
    )
    result.update(overrides)
    return result


class TestCrossSiteKnowledge(unittest.TestCase):
    def setUp(self):
        self.registry = registry()
        self.rule = CrossSiteSharingRule(
            "network", "identity", "traffic_monitor",
            "lateral_movement", "network_anomaly"
        )

    def test_authorized_cross_site_metadata(self):
        coordinator = CrossSiteKnowledgeCoordinator(self.registry, (self.rule,))
        routed = coordinator.route(
            signal(), authenticated_site="network",
            authenticated_agent="traffic_monitor", destination_site="identity"
        )
        self.assertEqual(routed.destination_site_id, "identity")
        self.assertFalse(routed.verified_ground_truth)
        self.assertFalse(hasattr(routed, "raw_telemetry"))

    def test_default_deny(self):
        coordinator = CrossSiteKnowledgeCoordinator(self.registry, ())
        with self.assertRaises(KnowledgePolicyError):
            coordinator.route(
                signal(), authenticated_site="network",
                authenticated_agent="traffic_monitor", destination_site="identity"
            )

    def test_sender_spoof_rejected(self):
        coordinator = CrossSiteKnowledgeCoordinator(self.registry, (self.rule,))
        with self.assertRaisesRegex(KnowledgePolicyError, "sender_identity_mismatch"):
            coordinator.route(
                signal(), authenticated_site="identity",
                authenticated_agent="lateral_movement", destination_site="identity"
            )

    def test_raw_telemetry_field_rejected(self):
        coordinator = CrossSiteKnowledgeCoordinator(self.registry, (self.rule,))
        with self.assertRaises(KnowledgePolicyError):
            coordinator.route(
                signal(raw_packet_bytes="sensitive"), authenticated_site="network",
                authenticated_agent="traffic_monitor", destination_site="identity"
            )

    def test_no_fallback_to_same_site(self):
        coordinator = CrossSiteKnowledgeCoordinator(self.registry, (self.rule,))
        with self.assertRaises(KnowledgePolicyError):
            coordinator.route(
                signal(), authenticated_site="network",
                authenticated_agent="traffic_monitor", destination_site="network"
            )

    def test_single_specialist_requirement(self):
        self.registry.register(FederatedSite("empty", ()))
        with self.assertRaises(KnowledgePolicyError):
            validate_single_specialist_sites(self.registry)


class TestAlertPreservation(unittest.TestCase):
    def setUp(self):
        self.registry = registry()
        self.allowed_pairs = (CrossSiteCorrelationRule(
            "network", "traffic_monitor", "identity", "lateral_movement"
        ),)

    def test_correlated_alerts_are_retained(self):
        alerts = [
            SpecialistAlert("network", "traffic_monitor", "evt1", "2026-11-22T10:00:00Z", TOKEN, 1),
            SpecialistAlert("identity", "lateral_movement", "evt2", "2026-11-22T10:03:00Z", TOKEN, 1),
        ]
        output = prioritize_cross_site_alerts(alerts, registry=self.registry, allowed_pairs=self.allowed_pairs)
        self.assertEqual(len(output), 2)
        self.assertTrue(all(x.priority == "corroborated" for x in output))

    def test_unauthorized_pair_never_correlates(self):
        alerts = [
            SpecialistAlert("network", "traffic_monitor", "evt1", "2026-11-22T10:00:00Z", TOKEN, 1),
            SpecialistAlert("identity", "lateral_movement", "evt2", "2026-11-22T10:03:00Z", TOKEN, 1),
        ]
        output = prioritize_cross_site_alerts(alerts, registry=self.registry, allowed_pairs=())
        self.assertEqual(len(output), 2)
        self.assertTrue(all(x.priority == "original" for x in output))

    def test_unrelated_token_never_correlates(self):
        alerts = [
            SpecialistAlert("network", "traffic_monitor", "evt1", "2026-11-22T10:00:00Z", TOKEN, 1),
            SpecialistAlert("identity", "lateral_movement", "evt2", "2026-11-22T10:03:00Z", "other_token_0123456789", 1),
        ]
        output = prioritize_cross_site_alerts(alerts, registry=self.registry, allowed_pairs=self.allowed_pairs)
        self.assertEqual([x.priority for x in output], ["original", "original"])

    def test_time_window_enforced(self):
        alerts = [
            SpecialistAlert("network", "traffic_monitor", "evt1", "2026-11-22T10:00:00Z", TOKEN, 1),
            SpecialistAlert("identity", "lateral_movement", "evt2", "2026-11-22T10:10:00Z", TOKEN, 1),
        ]
        output = prioritize_cross_site_alerts(alerts, registry=self.registry, allowed_pairs=self.allowed_pairs)
        self.assertTrue(all(x.priority == "original" for x in output))

    def test_single_agent_alert_is_not_suppressed(self):
        alerts = [SpecialistAlert("network", "traffic_monitor", "evt1", "2026-11-22T10:00:00Z", TOKEN, 1)]
        output = prioritize_cross_site_alerts(alerts, registry=self.registry, allowed_pairs=self.allowed_pairs)
        self.assertEqual(len(output), 1)
        self.assertEqual(output[0].priority, "original")

    def test_no_false_alert_created_from_negative(self):
        alerts = [SpecialistAlert("network", "traffic_monitor", "evt1", "2026-11-22T10:00:00Z", TOKEN, 0)]
        self.assertEqual(prioritize_cross_site_alerts(alerts, registry=self.registry, allowed_pairs=self.allowed_pairs), [])

    def test_duplicate_rejected(self):
        x = SpecialistAlert("network", "traffic_monitor", "evt1", "2026-11-22T10:00:00Z", TOKEN, 1)
        with self.assertRaisesRegex(ValueError, "duplicate_alert"):
            prioritize_cross_site_alerts([x, x], registry=self.registry, allowed_pairs=self.allowed_pairs)


if __name__ == "__main__":
    unittest.main()
