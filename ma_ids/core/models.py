"""
Base data models shared by every detection agent (Stage 3 of the master
spec, pulled forward into Stage 1 because the dataset layer's
non-IID partitioning and label harmonisation must already target the
shape these models expect).

These are typed contracts (Pydantic v2), not implementation — the RL
training loop, GAT graph builder, and threat-hunting correlation engine all
consume/produce these same types so components stay integrable instead of
becoming five unrelated demos (Section 28).
"""
from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any, Optional

from pydantic import BaseModel, Field

from ma_ids.core.enums import AgentName, AgentStatus, ResultProvenance, Severity


def _now() -> datetime:
    return datetime.now(timezone.utc)


class AgentObservation(BaseModel):
    """A single (S) state vector handed to an agent's policy.

    `features` is intentionally a dict rather than a fixed-width vector:
    each dataset adapter harmonises to a documented per-agent feature
    schema (see datasets/preprocessing.py), and the agent's `encode()`
    step is what turns this into the tensor the network actually consumes.
    Keeping the dict here preserves provenance (which named feature is
    which) all the way to the point of training, which is what lets us
    honestly report "feature unavailable" rather than fabricate telemetry
    (Section 5).
    """
    agent: AgentName
    features: dict[str, float]
    dataset: Optional[str] = None
    record_id: Optional[str] = None
    timestamp: datetime = Field(default_factory=_now)


class AgentAction(BaseModel):
    """An (A) action emitted by an agent's policy for one observation."""
    agent: AgentName
    action: str
    action_index: int
    confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    timestamp: datetime = Field(default_factory=_now)


class AgentState(BaseModel):
    """Bookkeeping for an agent's training/serving lifecycle.

    Distinct from `AgentObservation` (the RL state (S)) — this is the
    *agent's own* runtime status, exposed to the Agents/Agent-Learning UI
    pages (Sections 21, 36-37).
    """
    agent: AgentName
    status: AgentStatus = AgentStatus.IDLE
    algorithm: str
    model_version: str = "untrained"
    current_episode: int = 0
    training_samples_seen: int = 0
    last_updated: datetime = Field(default_factory=_now)


class AgentMetrics(BaseModel):
    """Learning + detection metrics for one evaluation point.

    `provenance` must be set honestly (Section 27): a metric computed on a
    unit-test fixture is `unit_test_result`, not `actual_result`.
    """
    agent: AgentName
    provenance: ResultProvenance
    episode: Optional[int] = None
    evaluation_round: Optional[int] = None
    reward: Optional[float] = None
    rolling_reward: Optional[float] = None
    loss: Optional[float] = None
    precision: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    recall: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    f1: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    false_positive_rate: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    accuracy: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    pr_auc: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    balanced_accuracy: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    mcc: Optional[float] = Field(default=None, ge=-1.0, le=1.0)
    model_version: str = "untrained"
    timestamp: datetime = Field(default_factory=_now)


class AgentFinding(BaseModel):
    """A structured detection finding (Section 13 / Section 24).

    This is the currency of agent collaboration: agents exchange
    `AgentFinding` objects (structured evidence), not raw telemetry, and
    the correlation layer (Stage 8) consumes `related_findings` to build
    combined threat assessments.
    """
    finding_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    timestamp: datetime = Field(default_factory=_now)
    agent: AgentName
    severity: Severity
    confidence: float = Field(ge=0.0, le=1.0)
    source: Optional[str] = None
    destination: Optional[str] = None
    technique: Optional[str] = None   # MITRE ATT&CK technique ID, only when evidence supports it
    tactic: Optional[str] = None
    reason: str
    evidence: list[dict[str, Any]] = Field(default_factory=list)
    related_findings: list[str] = Field(default_factory=list)
    dataset: Optional[str] = None
    experiment_id: Optional[str] = None
    provenance: ResultProvenance = ResultProvenance.ACTUAL_RESULT
