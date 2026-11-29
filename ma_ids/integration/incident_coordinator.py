"""Auditable incident-level coordination for MA-IDS.

This layer correlates explicitly associated events.
It does not discover incident relationships automatically.

The existing PredictionCoordinator remains responsible for
exact-event fusion.

No model training, raw telemetry sharing, or automated response.
"""

from dataclasses import dataclass
from typing import Literal

from ma_ids.integration.evidence import AgentEvidence

Rule = Literal["or", "and", "majority"]


@dataclass(frozen=True)
class IncidentMember:
    dataset_id: str
    event_id: str
    agent: str


@dataclass(frozen=True)
class IncidentDefinition:
    site_id: str
    incident_id: str
    members: tuple[IncidentMember, ...]
    provenance: str


@dataclass(frozen=True)
class IncidentDecision:
    site_id: str
    incident_id: str
    status: str
    rule: str
    decision: int | None
    required_agents: tuple[str, ...]
    present_agents: tuple[str, ...]
    missing_agents: tuple[str, ...]
    contributing_events: tuple[IncidentMember, ...]
    positive_agents: tuple[str, ...]


class IncidentCoordinator:
    def __init__(
        self,
        required_agents,
        rule: Rule = "majority",
    ):
        self.required_agents = tuple(required_agents)
        self.rule = rule

        if not self.required_agents:
            raise ValueError("At least one agent is required")

        if len(set(self.required_agents)) != len(self.required_agents):
            raise ValueError("Duplicate required agents")

        if any(
            not isinstance(agent, str) or not agent
            for agent in self.required_agents
        ):
            raise ValueError("Invalid agent name")

        if rule not in ("or", "and", "majority"):
            raise ValueError("Unsupported decision rule")


    def plan_investigations(
        self,
        decisions,
        *,
        max_requests=2,
        available_agents=None,
    ):
        """Plan bounded follow-up investigation from incident decisions.

        This is a decision/planning layer, not a network executor.
        Every planned request must subsequently pass through the
        FederatedCoordinator's authorized knowledge-sharing API.
        """
        if type(max_requests) is not int or max_requests < 0:
            raise ValueError("Invalid investigation request limit")

        if available_agents is None:
            available = set(self.required_agents)
        else:
            available = set(available_agents)

        if not available.issubset(set(self.required_agents)):
            raise ValueError("Unknown available specialist")

        results = []
        seen_incidents = set()

        for item in decisions:
            key = (item.site_id, item.incident_id)

            if key in seen_incidents:
                raise ValueError("Duplicate investigation incident")

            seen_incidents.add(key)

            if tuple(item.required_agents) != self.required_agents:
                raise ValueError("Investigation agent configuration mismatch")

            missing = tuple(item.missing_agents)
            present = tuple(item.present_agents)
            positive = tuple(item.positive_agents)

            if len(set(missing + present)) != len(missing + present):
                raise ValueError("Duplicate investigation agent identity")

            if set(missing + present) != set(self.required_agents):
                raise ValueError("Incomplete agent partition")

            if not set(positive).issubset(set(present)):
                raise ValueError("Invalid positive evidence")

            eligible = [
                agent
                for agent in missing
                if agent in available
            ]

            requests = tuple(eligible[:max_requests])
            unresolved = tuple(
                agent for agent in missing
                if agent not in requests
            )

            if item.status == "incomplete":
                if requests:
                    action = "investigate"
                    reason = "Additional specialist evidence required"
                elif positive:
                    action = "analyst_review"
                    reason = "Positive evidence but incomplete investigation"
                else:
                    action = "monitor"
                    reason = "Insufficient evidence to determine incident"

            elif item.status in ("complete", "decided"):
                if missing:
                    raise ValueError("Complete incident contains missing agents")

                if item.decision == 1:
                    action = "escalate"
                    reason = "Configured incident decision rule triggered"
                elif item.decision == 0:
                    action = "monitor"
                    reason = "Configured incident decision rule not triggered"
                else:
                    raise ValueError("Complete incident lacks a decision")

                requests = ()
                unresolved = ()

            elif item.status == "tie":
                action = "analyst_review"
                reason = "Incident votes are tied"
                requests = ()
                unresolved = ()

            else:
                raise ValueError("Unknown incident status")

            results.append({
                "site_id": item.site_id,
                "incident_id": item.incident_id,
                "action": action,
                "reason": reason,
                "requested_agents": requests,
                "unresolved_agents": unresolved,
                "positive_agents": positive,
                "incident_decision": item.decision,
                "requires_authorization": bool(requests),
            })

        return results

    def decide(
        self,
        incidents: list[IncidentDefinition],
        evidence: list[AgentEvidence],
    ) -> list[IncidentDecision]:

        evidence_map = {}

        for item in evidence:
            key = (
                item.dataset_id,
                item.event_id,
                item.agent,
            )

            if key in evidence_map:
                raise ValueError(
                    f"Duplicate evidence: {key}"
                )

            evidence_map[key] = item

        results = []
        seen_incidents = set()
        assigned_events = set()

        for incident in incidents:
            if not incident.site_id or not incident.incident_id:
                raise ValueError("Missing site or incident identity")

            incident_key = (
                incident.site_id,
                incident.incident_id,
            )

            if incident_key in seen_incidents:
                raise ValueError(
                    f"Duplicate incident: {incident_key}"
                )

            seen_incidents.add(incident_key)

            if not incident.members:
                raise ValueError("Incident has no declared events")

            # Dataset-independent incident alignment requires
            # explicitly verified common-event provenance.
            datasets = {
                member.dataset_id
                for member in incident.members
            }

            if len(datasets) > 1 and incident.provenance != "verified_shared_scenario":
                raise ValueError(
                    "Cross-dataset correlation requires "
                    "verified_shared_scenario provenance"
                )

            per_agent = {}
            matched = []
            local_members = set()

            for member in incident.members:
                if not all((
                    member.dataset_id,
                    member.event_id,
                    member.agent,
                )):
                    raise ValueError("Invalid incident membership")

                if member.agent not in self.required_agents:
                    raise ValueError(
                        f"Unexpected agent: {member.agent}"
                    )

                key = (
                    member.dataset_id,
                    member.event_id,
                    member.agent,
                )

                if key in local_members:
                    raise ValueError(
                        f"Duplicate incident member: {key}"
                    )

                local_members.add(key)

                scoped_key = (incident.site_id, *key)

                if scoped_key in assigned_events:
                    raise ValueError(
                        f"Event assigned to multiple incidents: {scoped_key}"
                    )

                assigned_events.add(scoped_key)

                item = evidence_map.get(key)

                if item is None:
                    continue

                matched.append(member)

                per_agent.setdefault(
                    member.agent, []
                ).append(item.decision)

            present = tuple(
                agent
                for agent in self.required_agents
                if agent in per_agent
            )

            missing = tuple(
                agent
                for agent in self.required_agents
                if agent not in per_agent
            )

            # An agent can observe multiple events in an incident.
            # Its incident-level vote is positive if any of its
            # observed events are positive.
            agent_votes = {
                agent: int(any(per_agent[agent]))
                for agent in present
            }

            positive = tuple(
                agent
                for agent in present
                if agent_votes[agent] == 1
            )

            if missing:
                status = "incomplete"
                decision = None

            else:
                votes = sum(agent_votes.values())
                count = len(self.required_agents)

                if self.rule == "or":
                    decision = int(votes > 0)

                elif self.rule == "and":
                    decision = int(votes == count)

                else:
                    if count % 2 == 0 and votes == count // 2:
                        status = "tie"
                        decision = None
                    else:
                        decision = int(votes > count / 2)

                if decision is not None:
                    status = "decided"

            results.append(
                IncidentDecision(
                    site_id=incident.site_id,
                    incident_id=incident.incident_id,
                    status=status,
                    rule=self.rule,
                    decision=decision,
                    required_agents=self.required_agents,
                    present_agents=present,
                    missing_agents=missing,
                    contributing_events=tuple(matched),
                    positive_agents=positive,
                )
            )

        return results


    def build_enriched_alerts(
        self, incidents, decisions, ioc_records, enricher, *, base_severity="medium"
    ):
        """Produce passive alerts for *decided-positive* incidents only.

        IOC data is joined strictly by (site, dataset, event, agent) and by
        the IncidentDefinition memberships already checked in decide().
        No voting rules or original prediction scores are changed.
        """
        from src.enrichment.multi_ioc import enrich_for_coordinator

        definitions = {(x.site_id, x.incident_id): x for x in incidents}
        if len(definitions) != len(incidents):
            raise ValueError("Duplicate incident definitions")
        result = []
        seen = set()
        for decision in decisions:
            key = (decision.site_id, decision.incident_id)
            if key in seen or key not in definitions:
                raise ValueError("Missing or duplicate decision definition")
            seen.add(key)
            definition = definitions[key]
            if set(decision.contributing_events) - set(definition.members):
                raise ValueError("Decision contains undeclared incident members")
            if len({m.dataset_id for m in definition.members}) > 1 and definition.provenance != "verified_shared_scenario":
                raise ValueError("Unverified cross-dataset incident")
            # Incomplete and tied decisions cannot become confirmed alerts
            # solely because an IOC has a positive reputation.
            if decision.status != "decided" or decision.decision != 1:
                continue
            members = {(m.dataset_id, m.event_id, m.agent) for m in decision.contributing_events}
            selected = []
            for record in ioc_records:
                if record.get("site_id") != decision.site_id:
                    continue
                record_key = (record.get("dataset_id"), record.get("event_id"), record.get("agent"))
                if record_key in members:
                    selected.append({"agent": record["agent"], "iocs": record.get("iocs", [])})
            incident = {
                "site_id": decision.site_id,
                "incident_id": decision.incident_id,
                "severity": base_severity,
                "incident_link_verified": True,
            }
            enriched = enrich_for_coordinator(incident, selected, enricher)
            result.append({
                "alert_id": f"{decision.site_id}:{decision.incident_id}",
                "incident_id": decision.incident_id,
                "site_id": decision.site_id,
                "decision": decision.decision,
                "rule": decision.rule,
                "positive_agents": list(decision.positive_agents),
                "contributing_events": [
                    {"dataset_id": m.dataset_id, "event_id": m.event_id, "agent": m.agent}
                    for m in decision.contributing_events
                ],
                "ioc_enrichment": enriched["ioc_enrichment"],
                "severity_advice": enriched["ioc_severity_advice"],
                "passive_only": True,
            })
        return result
