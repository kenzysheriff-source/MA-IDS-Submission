"""MA-IDS evidence alignment and transparent decision baselines.

This component NEVER aligns by row position and NEVER equates records from
independent datasets. It does not train models or report detection accuracy.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Iterable, Literal
import math

Decision = Literal[0, 1]
Rule = Literal["and", "or", "majority"]


@dataclass(frozen=True)
class AgentEvidence:
    dataset_id: str
    event_id: str
    agent: str
    decision: Decision
    score: float | None = None
    score_kind: str | None = None

    def __post_init__(self) -> None:
        if not self.dataset_id or not self.event_id or not self.agent:
            raise ValueError("dataset_id, event_id, and agent must be nonempty")
        if self.decision not in (0, 1):
            raise ValueError("decision must be 0 (normal) or 1 (alert)")
        if self.score is not None and not math.isfinite(self.score):
            raise ValueError("score must be finite")
        if self.score is not None and not self.score_kind:
            raise ValueError("score_kind is required whenever a score is supplied")


@dataclass(frozen=True)
class FusedDecision:
    dataset_id: str
    event_id: str
    decision: Decision
    rule: Rule
    agents: tuple[str, ...]


def fuse_aligned(
    evidence: Iterable[AgentEvidence],
    required_agents: Iterable[str],
    rule: Rule = "majority",
) -> list[FusedDecision]:
    """Fuse only exact matches on (dataset_id, event_id).

    Only events with evidence from ALL required agents are returned. This strict
    baseline is intentional; missing evidence is never interpreted as normal.
    """
    agents = tuple(required_agents)
    if not agents or len(set(agents)) != len(agents):
        raise ValueError("required_agents must be nonempty and unique")
    if rule not in ("and", "or", "majority"):
        raise ValueError("unsupported fusion rule")

    grouped: dict[tuple[str, str], dict[str, AgentEvidence]] = {}
    for item in evidence:
        if item.agent not in agents:
            raise ValueError(f"unexpected agent: {item.agent}")
        key = (item.dataset_id, item.event_id)
        group = grouped.setdefault(key, {})
        if item.agent in group:
            raise ValueError(f"duplicate evidence for {key!r} and {item.agent}")
        group[item.agent] = item

    output: list[FusedDecision] = []
    for (dataset_id, event_id), group in sorted(grouped.items()):
        if set(group) != set(agents):
            continue
        decisions = [group[a].decision for a in agents]
        votes = sum(decisions)
        if rule == "and":
            decision = int(votes == len(agents))
        elif rule == "or":
            decision = int(votes > 0)
        else:
            if len(agents) % 2 == 0 and votes == len(agents) // 2:
                raise ValueError("majority voting tie: use odd number of agents or a different rule")
            decision = int(votes > len(agents) / 2)
        output.append(FusedDecision(dataset_id, event_id, decision, rule, agents))
    return output
