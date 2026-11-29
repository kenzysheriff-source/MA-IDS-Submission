"""Availability-aware incident coordination without treating missing data as normal.

This is an explicit *optional* software-level degraded-mode policy. The existing
IncidentCoordinator.decide() strict five-agent decisions remain unchanged.
Incident membership and source provenance are validated by that coordinator.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Literal
from ma_ids.integration.incident_coordinator import (
    IncidentCoordinator,IncidentDefinition,IncidentDecision)
from ma_ids.integration.evidence import AgentEvidence

AGENTS=("traffic_monitor","behavior_analyst","privilege_escalation",
        "file_integrity","lateral_movement")
AgentState=Literal["AVAILABLE","UNAVAILABLE_NO_DATA",
                   "UNAVAILABLE_INCOMPATIBLE_INPUT","FAILED_INFERENCE",
                   "DROPPED_COMMUNICATION"]

@dataclass(frozen=True)
class DegradedDecision:
    site_id:str
    incident_id:str
    status:str
    decision:int|None
    rule:str
    required_agents:tuple[str,...]
    active_agents:tuple[str,...]
    unavailable_agents:tuple[str,...]
    missing_active_agents:tuple[str,...]
    positive_agents:tuple[str,...]
    contributing_event_ids:tuple[str,...]
    confidence_scope:str

class AvailabilityCoordinator:
    def __init__(self,required_agents=AGENTS,rule="majority",min_active_agents=2):
        self.strict=IncidentCoordinator(required_agents,rule=rule)
        if type(min_active_agents)!=int or not 1<=min_active_agents<=len(self.strict.required_agents):
            raise ValueError("Invalid minimum active specialist quorum")
        self.min_active_agents=min_active_agents

    def decide(self,incidents:list[IncidentDefinition],
               evidence:list[AgentEvidence],
               availability:dict[str,AgentState])->list[DegradedDecision]:
        required=self.strict.required_agents
        if set(availability)!=set(required):
            raise ValueError("Availability states must cover every original agent exactly")
        if any(s not in ("AVAILABLE","UNAVAILABLE_NO_DATA",
                         "UNAVAILABLE_INCOMPATIBLE_INPUT","FAILED_INFERENCE",
                         "DROPPED_COMMUNICATION") for s in availability.values()):
            raise ValueError("Unknown agent availability state")
        available=tuple(a for a in required if availability[a]=="AVAILABLE")
        unavailable=tuple(a for a in required if availability[a]!="AVAILABLE")
        # Reject evidence from an unavailable agent, which could otherwise hide
        # an invalid temporal status change or mix recovered/offline predictions.
        if any(e.agent in unavailable for e in evidence):
            raise ValueError("Evidence received from declared unavailable specialist")
        strict_decisions=self.strict.decide(incidents,evidence)
        rows=[]
        for d in strict_decisions:
            missing_active=tuple(a for a in available if a in d.missing_agents)
            contributing=tuple(m.event_id for m in d.contributing_events)
            positive=tuple(a for a in available if a in d.positive_agents)
            if len(available)<self.min_active_agents:
                status,decision="INSUFFICIENT_QUORUM",None
            elif missing_active:
                status,decision="INCOMPLETE_ACTIVE_EVIDENCE",None
            else:
                count=len(available);votes=len(positive)
                if self.strict.rule=="or":
                    decision=int(votes>0)
                elif self.strict.rule=="and":
                    decision=int(votes==count)
                else:
                    decision=None if count%2==0 and 2*votes==count else int(2*votes>count)
                status="TIE_ACTIVE_VOTES" if decision is None else (
                    "DEGRADED_DECIDED" if unavailable else "FULLY_DECIDED")
            rows.append(DegradedDecision(
                site_id=d.site_id,incident_id=d.incident_id,status=status,
                decision=decision,rule=d.rule,required_agents=required,
                active_agents=available,unavailable_agents=unavailable,
                missing_active_agents=missing_active,positive_agents=positive,
                contributing_event_ids=contributing,
                confidence_scope="SOFTWARE_ONLY_AVAILABILITY_POLICY; NOT ATTACK_DETECTION_VALIDATION"))
        return rows
