#!/usr/bin/env python3
"""MA-IDS five-segment, one-specialist-per-segment integration test.

Run from repository root:
  python scripts/run_maids_cross_site_integration_v1.py --demo --output results/cross_site_integration
  python scripts/run_maids_cross_site_integration_v1.py --events native.jsonl --policy trusted.json --output results/cross_site_native

--demo uses explicitly fictional metadata and tests coordination software only.
--events accepts already-existing source decisions; it does not load RL models,
retrain models, establish real-event correlation, or calculate detection F1.
No network transport or caller authentication is implemented here.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from ma_ids.federated.site_registry import AgentDeployment, FederatedSite, SiteRegistry
from ma_ids.federated.knowledge_coordinator import KnowledgePolicyError
from ma_ids.integration.cross_site_coordination import (
    CrossSiteCorrelationRule, CrossSiteKnowledgeCoordinator, CrossSiteSharingRule,
    SpecialistAlert, prioritize_cross_site_alerts, validate_single_specialist_sites,
)

DEPLOYMENTS = {
    "segment_network": "traffic_monitor",
    "segment_users": "behavior_analyst",
    "segment_endpoint": "privilege_escalation",
    "segment_files": "file_integrity",
    "segment_identity": "lateral_movement",
}
SIGNAL_TYPE = {
    "traffic_monitor": "network_anomaly",
    "behavior_analyst": "behavior_anomaly",
    "privilege_escalation": "host_attack_indicator",
    "file_integrity": "file_change_anomaly",
    "lateral_movement": "lateral_movement_indicator",
}
FIELDS = {"site_id", "agent", "event_id", "timestamp", "correlation_token", "decision"}
POLICY_FIELDS = {"source_site", "source_agent", "destination_site", "destination_agent"}


def utc_time(raw: str) -> datetime:
    dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    if dt.tzinfo is None or dt.utcoffset() != timezone.utc.utcoffset(dt):
        raise ValueError("timestamp_must_be_UTC")
    return dt


def build_registry() -> SiteRegistry:
    reg = SiteRegistry()
    for site_id, agent in DEPLOYMENTS.items():
        reg.register(FederatedSite(site_id, (AgentDeployment(agent),)))
    validate_single_specialist_sites(reg)
    return reg


def demo_events() -> list[dict]:
    return [
        dict(site_id="segment_network", agent="traffic_monitor", event_id="demo-net-1",
             timestamp="2026-11-22T10:00:00Z", correlation_token="demo_entity_A_0123456789", decision=1),
        dict(site_id="segment_identity", agent="lateral_movement", event_id="demo-id-1",
             timestamp="2026-11-22T10:03:00Z", correlation_token="demo_entity_A_0123456789", decision=1),
        dict(site_id="segment_users", agent="behavior_analyst", event_id="demo-user-1",
             timestamp="2026-11-22T10:02:00Z", correlation_token="demo_entity_B_0123456789", decision=1),
        dict(site_id="segment_endpoint", agent="privilege_escalation", event_id="demo-end-1",
             timestamp="2026-11-22T10:04:00Z", correlation_token="demo_entity_B_0123456789", decision=1),
        dict(site_id="segment_files", agent="file_integrity", event_id="demo-file-1",
             timestamp="2026-11-22T10:05:00Z", correlation_token="demo_entity_C_0123456789", decision=1),
        dict(site_id="segment_files", agent="file_integrity", event_id="demo-file-2",
             timestamp="2026-11-22T10:06:00Z", correlation_token="demo_entity_C_0123456789", decision=0),
    ]


def demo_policy() -> list[dict]:
    return [
        dict(source_site="segment_network", source_agent="traffic_monitor",
             destination_site="segment_identity", destination_agent="lateral_movement"),
        dict(source_site="segment_users", source_agent="behavior_analyst",
             destination_site="segment_endpoint", destination_agent="privilege_escalation"),
    ]


def load_events(path: Path) -> list[dict]:
    events = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict) or set(row) != FIELDS:
            raise ValueError(f"{path}:{n}: invalid event schema; fields must be {sorted(FIELDS)}")
        events.append(row)
    return events


def load_policy(path: Path) -> list[dict]:
    policy = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(policy, list) or not policy:
        raise ValueError("policy must be a nonempty list")
    for edge in policy:
        if not isinstance(edge, dict) or set(edge) != POLICY_FIELDS:
            raise ValueError(f"invalid policy fields; expected {sorted(POLICY_FIELDS)}")
    return policy


def prepare(events: list[dict], policy: list[dict], reg: SiteRegistry):
    route_rules, allowed_pairs = [], []
    for edge in policy:
        a, x = edge["source_site"], edge["source_agent"]
        b, y = edge["destination_site"], edge["destination_agent"]
        if a == b or DEPLOYMENTS.get(a) != x or DEPLOYMENTS.get(b) != y:
            raise ValueError(f"policy edge does not match five-segment deployment: {edge}")
        route_rules.append(CrossSiteSharingRule(a, b, x, y, SIGNAL_TYPE[x]))
        allowed_pairs.append(CrossSiteCorrelationRule(a, x, b, y))
    coord = CrossSiteKnowledgeCoordinator(reg, tuple(route_rules))
    seen, alerts = set(), []
    for event in events:
        alert = SpecialistAlert(**event)
        if DEPLOYMENTS.get(alert.site_id) != alert.agent:
            raise ValueError(f"unregistered event source {alert.site_id}/{alert.agent}")
        utc_time(alert.timestamp)
        key = (alert.site_id, alert.agent, alert.event_id)
        if key in seen:
            raise ValueError(f"duplicate source event: {key}")
        seen.add(key)
        alerts.append(alert)
    return coord, alerts, tuple(allowed_pairs)


def authorization_checks(coord, policy) -> dict[str, bool]:
    edge = policy[0]
    a, x = edge["source_site"], edge["source_agent"]
    b, y = edge["destination_site"], edge["destination_agent"]
    payload = dict(site_id=a, source_agent=x, recipient_agent=y,
                   signal_type=SIGNAL_TYPE[x], risk_band="high",
                   time_bucket="2026-11-22T10:00:00Z",
                   correlation_token="contract_token_0123456789abcdef",
                   purpose="cross_agent_context")
    result = coord.route(payload, authenticated_site=a, authenticated_agent=x, destination_site=b)
    checks = {
        "authorized_route": result.destination_site_id == b,
        "no_raw_data_forwarded": not hasattr(result, "raw_telemetry"),
    }

    def rejected(name, callback):
        try:
            callback()
        except (KnowledgePolicyError, ValueError, TypeError):
            checks[name] = True
        else:
            checks[name] = False

    rejected("sender_spoofing", lambda: coord.route(
        payload, authenticated_site=b, authenticated_agent=y, destination_site=b))
    rejected("raw_telemetry_field", lambda: coord.route(
        dict(payload, raw_packet_bytes="sensitive"),
        authenticated_site=a, authenticated_agent=x, destination_site=b))
    rejected("same_site_route", lambda: coord.route(
        payload, authenticated_site=a, authenticated_agent=x, destination_site=a))
    rejected("unauthorized_destination", lambda: coord.route(
        dict(payload, recipient_agent="file_integrity"),
        authenticated_site=a, authenticated_agent=x, destination_site="segment_files"))
    return checks


def run_integration(events: list[dict], policy: list[dict], max_seconds: int, demo: bool) -> dict:
    reg = build_registry()
    coord, alerts, pairs = prepare(events, policy, reg)
    checks = authorization_checks(coord, policy)
    routed = []

    for alert in alerts:
        if alert.decision != 1:
            continue
        for edge in policy:
            if (alert.site_id, alert.agent) != (edge["source_site"], edge["source_agent"]):
                continue
            bucket = utc_time(alert.timestamp).replace(minute=0, second=0, microsecond=0)
            payload = dict(
                site_id=alert.site_id, source_agent=alert.agent,
                recipient_agent=edge["destination_agent"],
                signal_type=SIGNAL_TYPE[alert.agent], risk_band="high",
                time_bucket=bucket.isoformat().replace("+00:00", "Z"),
                correlation_token=alert.correlation_token,
                purpose="cross_agent_context",
            )
            routed.append(asdict(coord.route(
                payload, authenticated_site=alert.site_id,
                authenticated_agent=alert.agent, destination_site=edge["destination_site"])))

    off = [
        dict(**asdict(a), priority="original", corroborating_agents=[], corroborating_sites=[])
        for a in alerts if a.decision == 1
    ]
    on = [
        dict(**asdict(p.source), priority=p.priority,
             corroborating_agents=list(p.corroborating_agents),
             corroborating_sites=list(p.corroborating_sites))
        for p in prioritize_cross_site_alerts(
            alerts, registry=reg, allowed_pairs=pairs, max_seconds=max_seconds)
    ]
    ids = lambda rows: {(r["site_id"], r["agent"], r["event_id"]) for r in rows}
    checks["five_single_specialist_sites"] = len(reg.list_sites()) == len(DEPLOYMENTS) == 5
    checks["all_original_alerts_preserved"] = ids(off) == ids(on) and len(off) == len(on)
    checks["no_detection_decision_changed"] = all(x["decision"] == 1 for x in on)
    return dict(
        test_kind="five_segment_in_process_coordination_integration",
        evidence_class="synthetic_software_flow" if demo else "provided_event_metadata_unverified_lineage",
        deployment=DEPLOYMENTS, sharing_policy=policy, checks=checks,
        passed=all(checks.values()),
        collaboration_off=dict(positive_alert_count=len(off), corroborated_count=0),
        collaboration_on=dict(positive_alert_count=len(on),
                              corroborated_count=sum(x["priority"] == "corroborated" for x in on),
                              routed_context_count=len(routed)),
        alerts_off=off, alerts_on=on, routed_context=routed,
        excluded_claims=["model_accuracy", "F1", "recall", "verified_incident_alignment",
                         "real_network_delivery", "real_sender_authentication", "privacy_budget"],
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--demo", action="store_true")
    src.add_argument("--events", type=Path, help="Existing source event decisions in JSONL format")
    parser.add_argument("--policy", type=Path, help="Explicit authorized sharing edges in JSON")
    parser.add_argument("--output", type=Path, default=Path("results/cross_site_integration"))
    parser.add_argument("--max-seconds", type=int, default=300)
    args = parser.parse_args()
    if args.demo:
        if args.policy is not None:
            parser.error("--demo uses a fixed illustrative policy")
        events, policy = demo_events(), demo_policy()
    else:
        if args.policy is None:
            parser.error("--events requires --policy")
        events, policy = load_events(args.events), load_policy(args.policy)
    try:
        report = run_integration(events, policy, args.max_seconds, args.demo)
    except Exception as exc:
        print(f"FAIL: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2

    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "cross_site_integration_report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    for key in ("alerts_off", "alerts_on", "routed_context"):
        with (args.output / f"{key}.jsonl").open("w", encoding="utf-8") as f:
            for row in report[key]:
                f.write(json.dumps(row, sort_keys=True) + "\n")
    manifest = dict(
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        source_kind="synthetic_demo" if args.demo else "provided_event_metadata",
        event_file_sha256=None if args.demo else hashlib.sha256(args.events.read_bytes()).hexdigest(),
        policy_file_sha256=None if args.demo else hashlib.sha256(args.policy.read_bytes()).hexdigest(),
        note="Software coordination only; does not execute agent checkpoints or establish incident truth",
    )
    (args.output / "input_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print("PASS" if report["passed"] else "FAIL", "five-segment coordination integration")
    print("Checks:", report["checks"])
    print("OFF:", report["collaboration_off"])
    print("ON:", report["collaboration_on"])
    print("Evidence:", args.output / "cross_site_integration_report.json")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
