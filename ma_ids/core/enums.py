"""Shared enumerations used across agents, datasets, and the API layer.

Centralizing these avoids magic strings scattered through the codebase
(Section 3 — No Magic Numbers/Strings) and gives Pydantic models a closed,
validated vocabulary.
"""
from __future__ import annotations

from enum import Enum


class AgentName(str, Enum):
    TRAFFIC_MONITOR = "traffic_monitor"
    FILE_INTEGRITY = "file_integrity"
    BEHAVIOR_ANALYST = "behavior_analyst"
    PRIVILEGE_ESCALATION = "privilege_escalation"
    LATERAL_MOVEMENT = "lateral_movement"
    # NOTE: the Federated Coordinator is an aggregation component, not a
    # sixth detection agent, and intentionally has no entry here.


class RLAlgorithm(str, Enum):
    DQN = "DQN"
    PPO = "PPO"
    SAC = "SAC"
    GAT_A3C = "GAT_A3C"


class DatasetName(str, Enum):
    """The three formal research benchmark datasets. There is no fourth."""
    NSL_KDD = "nsl_kdd"
    CICIDS2018 = "cicids2018"
    UNSW_NB15 = "unsw_nb15"


class DataSplit(str, Enum):
    TRAIN = "train"
    VALIDATION = "validation"
    TEST = "test"


class Severity(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class AgentStatus(str, Enum):
    IDLE = "idle"
    TRAINING = "training"
    EVALUATING = "evaluating"
    READY = "ready"
    FAILED = "failed"


class ResultProvenance(str, Enum):
    """Distinguishes real evidence from placeholders (Section 27 / Part Y).

    Every metric/result reported anywhere in MA-IDS (UI, API, logs, reports)
    must be tagged with one of these so a reader can never mistake a
    placeholder or mock value for an actual experimental finding.
    """
    ACTUAL_RESULT = "actual_result"
    EXPECTED_RESULT = "expected_result"
    UNIT_TEST_RESULT = "unit_test_result"
    MOCK_DEMO_RESULT = "mock_demo_result"
    PLACEHOLDER = "placeholder"
