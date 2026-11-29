"""Availability-aware, provenance-preserving incident collaboration.

This is a policy layer over the existing strict IncidentCoordinator.
Absent/incompatible original RL agents ABSTAIN: absence never becomes
a negative vote. No incident links are discovered or invented here.
The rule uses only model decisions linked by a supplied IncidentDefinition.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Literal
from ma_ids.integration.evidence import AgentEvidence
from ma_ids.integration.incident_coordinator import (
    IncidentCoordinator, IncidentDefinition, IncidentDecision,
)

AGENTS=("traffic_monitor","behavior_analyst","privilege_escalation",
        "file_integrity","lateral_movement")
Policy=Literal["any","majority","all"]

@dataclass(frozen=True)
class AvailableIncident:
    site_id: str
    incident_id: str
    status: str
    decision: int | None
    policy: str
    coverage: float
    available_agents: tuple[str,...]
    abstaining_agents: tuple[str,...]
    positive_agents: tuple[str,...]
    negative_agents: tuple[str,...]
    single_specialist: bool
    vote_count: int
    notes: str

def collaborate(
    definitions: list[IncidentDefinition],
    evidence: list[AgentEvidence],
    *, required_agents=AGENTS, policy:Policy="majority",
) -> list[AvailableIncident]:
    agents=tuple(required_agents)
    if not agents or len(set(agents))!=len(agents) or any(
        not isinstance(a,str) or not a for a in agents):
        raise ValueError("Required agents must be unique nonempty names")
    if policy not in ("any","majority","all"):
        raise ValueError("Unsupported availability-aware rule")
    # Reuse the existing coordinator's exact membership, duplicate and
    # cross-dataset provenance protections. No relaxed incident linkage.
    strict=IncidentCoordinator(agents,rule="majority")
    validated=strict.decide(definitions,evidence)
    by_key={(e.dataset_id,e.event_id,e.agent):e for e in evidence}
    result=[]
    for inc,base in zip(definitions,validated):
        present=base.present_agents
        missing=base.missing_agents
        positive=set(base.positive_agents)
        negative=tuple(a for a in present if a not in positive)
        n=len(present)
        p=len(positive)
        if n==0:
            status="insufficient_evidence"
            decision=None
        elif n==1:
            status="standalone_specialist"
            decision=int(p==1)
        elif policy=="any":
            status="collaborative"
            decision=int(p>0)
        elif policy=="all":
            status="collaborative"
            decision=int(p==n)
        elif n%2==0 and p*2==n:
            status="tie_review"
            decision=None
        else:
            status="collaborative"
            decision=int(p*2>n)
        result.append(AvailableIncident(
            site_id=inc.site_id,incident_id=inc.incident_id,
            status=status,decision=decision,policy=policy,
            coverage=n/len(agents),available_agents=present,
            abstaining_agents=missing,positive_agents=base.positive_agents,
            negative_agents=negative,single_specialist=n==1,
            vote_count=n,notes=(
                "No specialist evidence; no incident decision." if n==0 else
                "One actual specialist; not collaboration." if n==1 else
                "Evidence fusion of verified, available specialist observations; "
                "not proof of live agent communication."
            )
        ))
    return result

def compare_off_on(
    definitions: list[IncidentDefinition],
    evidence: list[AgentEvidence],
    *, required_agents=AGENTS,
    policy:Policy="majority",
) -> dict:
    """Same eligible evidence in OFF and ON; no test truth assumed.

    OFF = independent per-specialist votes (not an incident-level prediction).
    ON = availability-aware incident-level vote. Cross-granularity F1
    comparisons are expressly prohibited until independently labeled
    incidents and a predeclared OFF incident decision rule are provided.
    """
    decisions=collaborate(definitions,evidence,required_agents=required_agents,policy=policy)
    agents=tuple(required_agents)
    # Original evidence is not changed. ON never fills a missing vote with 0.
    by_key={(e.dataset_id,e.event_id,e.agent):e for e in evidence}
    independent=[]
    for incident in definitions:
        votes={}
        for member in incident.members:
            row=by_key.get((member.dataset_id,member.event_id,member.agent))
            if row is not None:
                votes.setdefault(member.agent,[]).append(row.decision)
        independent.append({
            "site_id":incident.site_id,
            "incident_id":incident.incident_id,
            "individual_specialist_votes":{
                a:int(any(votes[a])) for a in agents if a in votes},
            "abstaining_agents":[a for a in agents if a not in votes],
        })
    return {
        "schema":"maids_availability_aware_collaboration_v1",
        "status":"COORDINATOR_POLICY_TEST_NOT_MEASURED_DETECTION_ACCURACY",
        "required_agents":list(agents),
        "mode_off":{"definition":"Independent checkpoint detections retained without incident-level fusion",
                    "incidents":independent},
        "mode_on":{"definition":"Availability-aware fusion of only verified present specialist decisions",
                   "policy":policy,
                   "incidents":[{
                     "site_id":d.site_id,"incident_id":d.incident_id,
                     "status":d.status,"decision":d.decision,"coverage":d.coverage,
                     "available_agents":list(d.available_agents),
                     "abstaining_agents":list(d.abstaining_agents),
                     "positive_agents":list(d.positive_agents),
                     "negative_agents":list(d.negative_agents),
                     "single_specialist":d.single_specialist
                   } for d in decisions]},
        "coverage":{
            "incidents":len(decisions),
            "collaborative_incidents":sum(d.vote_count>=2 for d in decisions),
            "single_specialist_incidents":sum(d.vote_count==1 for d in decisions),
            "insufficient_evidence_incidents":sum(d.vote_count==0 for d in decisions),
            "mean_agent_coverage":sum(d.coverage for d in decisions)/len(decisions) if decisions else None,
            "ties":sum(d.status=="tie_review" for d in decisions)
        },
        "ground_truth_evaluated":False,
        "no_performance_claim":"No matched incident-level OFF/ON detection metrics without independently verified truth.",
        "caveats":[
            "Coordinator logic only; does not load, train or simulate native RL inference.",
            "Missing native evidence means abstention, never a negative vote.",
            "No fabricated source links; provenance verified by existing IncidentCoordinator.",
            "One available agent is explicitly standalone, not multi-agent confirmation.",
            "Tie is undecided and requires review.",
            "Same set of source-linked predictions; OFF and ON operate at different granularity.",
            "No claim of real-time communication, federated training, privacy enhancement or TTD."
        ],
    }
