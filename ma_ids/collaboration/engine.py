"""Model-independent MA-IDS collaboration layer.

Operational results are only accepted from original model adapters supplied by the
caller. This module DOES NOT run models or claim measured efficacy.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone, timedelta
from typing import Iterable, Mapping, Optional
from collections import defaultdict
from math import sqrt
from statistics import mean

AGENTS = frozenset({
    "traffic_monitor", "behavior_analyst", "file_integrity",
    "privilege_escalation", "lateral_movement",
})
ALLOWED_KINDS = frozenset({
    "network_flow", "session", "file_change", "process", "authentication", "host_relationship",
})
KEY_FIELDS = ("source_ip", "destination_ip", "host_id", "user_id", "file_hash")
def _utc(t: datetime) -> datetime:
    if t.tzinfo is None: raise ValueError("timestamp must have a timezone")
    return t.astimezone(timezone.utc)

@dataclass(frozen=True)
class SecurityEvent:
    event_id: str
    timestamp: datetime
    kind: str
    features: Mapping[str, float]
    indicators: Mapping[str, str] = field(default_factory=dict)
    ground_truth_campaign_id: Optional[str] = None
    def __post_init__(self):
        if not self.event_id or self.kind not in ALLOWED_KINDS: raise ValueError("invalid event")
        _utc(self.timestamp)
        if not isinstance(self.features, Mapping): raise ValueError("features must be mapping")
        if set(self.indicators) - set(KEY_FIELDS): raise ValueError("unknown indicator field")
        if any(not isinstance(x,str) or not x.strip() for x in self.indicators.values()):
            raise ValueError("indicator values must be nonempty strings")

@dataclass(frozen=True)
class AgentCapability:
    name: str
    event_kinds: frozenset[str]
    required_features: frozenset[str]
    enabled: bool = True
    def __post_init__(self):
        if self.name not in AGENTS or not self.event_kinds <= ALLOWED_KINDS:
            raise ValueError("invalid capability")

@dataclass(frozen=True)
class RoutingDecision:
    event_id: str
    selected: tuple[str, ...]
    unavailable: Mapping[str, tuple[str, ...]]

def route_event(event: SecurityEvent, capabilities: Iterable[AgentCapability]) -> RoutingDecision:
    """Only agents with matching event types and ALL checkpoint-native features qualify."""
    selected, unavailable = [], {}
    seen = set()
    for cap in capabilities:
        if cap.name in seen: raise ValueError("duplicate capability")
        seen.add(cap.name)
        if not cap.enabled or event.kind not in cap.event_kinds: continue
        missing = tuple(sorted(cap.required_features - event.features.keys()))
        if missing: unavailable[cap.name] = missing
        else: selected.append(cap.name)
    return RoutingDecision(event.event_id, tuple(selected), unavailable)

@dataclass(frozen=True)
class AgentResult:
    """Supplied by an adapter that runs a real frozen checkpoint on native inputs."""
    finding_id: str
    event_id: str
    agent: str
    timestamp: datetime
    suspicious: bool
    indicators: Mapping[str, str]
    model_id: str
    source: str
    score: Optional[float] = None
    def __post_init__(self):
        if self.agent not in AGENTS: raise ValueError("invalid agent")
        if not self.finding_id or not self.event_id or not self.model_id:
            raise ValueError("IDs and model provenance are required")
        if self.source not in {"actual_checkpoint", "fixture"}:
            raise ValueError("unknown provenance")
        _utc(self.timestamp)
        if set(self.indicators) - set(KEY_FIELDS): raise ValueError("unknown indicators")

@dataclass(frozen=True)
class CorrelationReport:
    finding_id: str
    related_finding_ids: tuple[str, ...]
    corroborating_agents: tuple[str, ...]
    shared_indicators: tuple[str, ...]
    status: str
    provenance: str

def correlate(results: Iterable[AgentResult], *, window_seconds: int = 300,
              collaboration: bool = True) -> list[CorrelationReport]:
    """Only distinct agents and matching nonempty typed indicators corroborate.

    Source and destination IPs cross-match as 'ip'; host/user/hash remain
    distinct. Time proximity alone is insufficient, and same-agent findings
    cannot count as independent evidence.
    """
    if window_seconds < 0: raise ValueError("window must be nonnegative")
    rows = list(results)
    if len({r.finding_id for r in rows}) != len(rows):
        raise ValueError("finding IDs must be unique")
    def normalized(r):
        out=set()
        for k,v in r.indicators.items():
            if not isinstance(v,str) or not v.strip(): continue
            tag = "ip" if k in {"source_ip","destination_ip"} else k
            out.add((tag,v.strip().lower() if tag != "file_hash" else v.strip().lower()))
        return out
    out=[]
    for a in rows:
        matches=[]
        if collaboration and a.suspicious:
            for b in rows:
                if b.finding_id == a.finding_id or b.agent == a.agent or not b.suspicious:
                    continue
                if a.source != b.source: continue
                if abs((_utc(a.timestamp)-_utc(b.timestamp)).total_seconds()) > window_seconds:
                    continue
                intersection = normalized(a) & normalized(b)
                if intersection: matches.append((b,intersection))
        related=tuple(sorted({b.finding_id for b,_ in matches}))
        agents=tuple(sorted({b.agent for b,_ in matches}))
        shared=tuple(sorted({f"{kind}:{value}" for _,ints in matches for kind,value in ints}))
        status = "not_suspicious" if not a.suspicious else (
            "corroborated" if related else "uncorroborated")
        out.append(CorrelationReport(a.finding_id,related,agents,shared,status,a.source))
    return out

def evaluate_ablation(
    findings: Iterable[AgentResult],
    truth: Mapping[str, bool],
    *, window_seconds: int = 300
) -> dict:
    """Conservative paired event-ID ablation; not a cross-event attribution test."""
    rows=list(findings)
    if not rows: raise ValueError("empty evidence")
    if {r.source for r in rows} != {"actual_checkpoint"}:
        raise ValueError("ablation requires real checkpoint-native results")
    ids={r.event_id for r in rows}
    if ids != set(truth): raise ValueError("exact ground-truth event IDs required")
    reports=correlate(rows,window_seconds=window_seconds)
    statuses={r.finding_id:r.status for r in reports}
    flags={}
    for eid in sorted(ids):
        group=[r for r in rows if r.event_id==eid]
        flags[eid] = (
            any(r.suspicious for r in group),
            any(statuses[r.finding_id]=="corroborated" for r in group)
        )
    def metrics(pos):
        tp=sum(bool(truth[eid]) and flags[eid][pos] for eid in flags)
        fp=sum(not bool(truth[eid]) and flags[eid][pos] for eid in flags)
        fn=sum(bool(truth[eid]) and not flags[eid][pos] for eid in flags)
        tn=sum(not bool(truth[eid]) and not flags[eid][pos] for eid in flags)
        return dict(tp=tp,fp=fp,fn=fn,tn=tn,
                    recall=tp/(tp+fn) if tp+fn else None,
                    fpr=fp/(fp+tn) if fp+tn else None,
                    precision=tp/(tp+fp) if tp+fp else None)
    return {"isolated":metrics(0),"corroboration_required":metrics(1),
            "paired_event_count":len(ids),
            "limitation":"Requires independent, incident-linked evidence; this event-ID grouping "
                         "cannot test cross-event attack-chain detection. No latency significance inferred."}
