"""Auditable, event-aligned prediction coordination for MA-IDS.

This is decision-level integration, NOT federated model training. Only evidence
with identical (dataset_id, event_id) is considered for fusion. Missing evidence
never becomes a normal vote; incomplete events have no final decision.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Literal

from ma_ids.integration.evidence import AgentEvidence, FusedDecision, fuse_aligned

Rule = Literal["and", "or", "majority"]


@dataclass(frozen=True)
class DecisionAudit:
    dataset_id: str
    event_id: str
    status: Literal["fused", "incomplete"]
    rule: Rule
    required_agents: tuple[str, ...]
    present_agents: tuple[str, ...]
    missing_agents: tuple[str, ...]
    decision: int | None
    evidence: tuple[AgentEvidence, ...]


class PredictionCoordinator:
    """Coordinate independent agent decisions with strict event alignment.

    For DQN + PPO use 'and' or 'or'; 'majority' with two conflicting votes
    raises rather than resolving a tie arbitrarily. Three-agent majority will
    be available when a compatible, event-aligned GAT detector exists.
    """

    def __init__(self, required_agents: Iterable[str] = ("traffic_monitor", "behavior_analyst"),
                 rule: Rule = "and"):
        agents = tuple(required_agents)
        if not agents or len(agents) != len(set(agents)) or any(not a for a in agents):
            raise ValueError("required_agents must be nonempty, distinct names")
        if rule not in ("and", "or", "majority"):
            raise ValueError("rule must be 'and', 'or', or 'majority'")
        self.required_agents = agents
        self.rule = rule

    def decide(self, evidence: Iterable[AgentEvidence]) -> list[DecisionAudit]:
        grouped: dict[tuple[str, str], dict[str, AgentEvidence]] = {}
        for item in evidence:
            if item.agent not in self.required_agents:
                raise ValueError(f"Agent not configured: {item.agent}")
            key = (item.dataset_id, item.event_id)
            bucket = grouped.setdefault(key, {})
            if item.agent in bucket:
                raise ValueError(f"Duplicate evidence: {key!r}, agent={item.agent}")
            bucket[item.agent] = item

        results: list[DecisionAudit] = []
        for (dataset_id, event_id), bucket in sorted(grouped.items()):
            present = tuple(a for a in self.required_agents if a in bucket)
            missing = tuple(a for a in self.required_agents if a not in bucket)
            ordered_evidence = tuple(bucket[a] for a in present)
            if missing:
                results.append(DecisionAudit(dataset_id, event_id, "incomplete", self.rule,
                                             self.required_agents, present, missing, None,
                                             ordered_evidence))
                continue
            fused: list[FusedDecision] = fuse_aligned(ordered_evidence,
                                                     self.required_agents, self.rule)
            if len(fused) != 1:
                raise RuntimeError("Expected exactly one aligned fusion decision")
            results.append(DecisionAudit(dataset_id, event_id, "fused", self.rule,
                                         self.required_agents, present, (), fused[0].decision,
                                         ordered_evidence))
        return results
