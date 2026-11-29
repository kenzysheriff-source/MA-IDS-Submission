"""
Agent/dataset feature-compatibility matrix (Section 5).

This module does NOT decide "implement anyway" by fabricating features. It
answers, for every (dataset, agent) pair, whether the dataset's actual
schema can plausibly support the *kind* of telemetry that agent's design
assumes, and if not, records the limitation using the exact reporting
structure the methodology requires. Stage 3/4 (agent implementation) must
consult this before wiring an agent to a dataset it is not compatible with.

The "required telemetry category" per agent is a conceptual classification
(network-flow vs. file-integrity vs. host/process vs. authentication-graph)
rather than an exact column-name list, because the three benchmark datasets
use entirely different column naming; concrete required feature *names* are
resolved per-dataset from each adapter's `numerical_columns`/
`categorical_columns` output, not hardcoded here.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from ma_ids.core.enums import AgentName
from ma_ids.datasets.base import DatasetSchema


class TelemetryCategory(str, Enum):
    NETWORK_FLOW = "network_flow_statistics"
    FILE_INTEGRITY = "file_state_and_modification_events"
    HOST_PROCESS = "host_or_kernel_process_telemetry"
    AUTH_GRAPH = "authentication_or_host_relationship_events"


# What each agent's design (Part D) assumes it needs, at the category level.
AGENT_REQUIRED_TELEMETRY: dict[AgentName, TelemetryCategory] = {
    AgentName.TRAFFIC_MONITOR: TelemetryCategory.NETWORK_FLOW,
    AgentName.FILE_INTEGRITY: TelemetryCategory.FILE_INTEGRITY,
    AgentName.BEHAVIOR_ANALYST: TelemetryCategory.NETWORK_FLOW,
    AgentName.PRIVILEGE_ESCALATION: TelemetryCategory.HOST_PROCESS,
    AgentName.LATERAL_MOVEMENT: TelemetryCategory.AUTH_GRAPH,
}

# What each of the three benchmark datasets actually provides, at the same
# category granularity. This is a factual statement about well-documented
# public dataset content (none of the three ship file-hash, kernel/syscall,
# or authentication-log telemetry), not something inferred per-schema.
DATASET_PROVIDES_TELEMETRY: dict[str, set[TelemetryCategory]] = {
    "nsl_kdd": {TelemetryCategory.NETWORK_FLOW},
    "cicids2018": {TelemetryCategory.NETWORK_FLOW},
    "unsw_nb15": {TelemetryCategory.NETWORK_FLOW},
}


@dataclass
class CompatibilityReport:
    dataset: str
    agent: AgentName
    required_information: str
    available_information: str
    compatible: bool
    research_implication: str
    implementation_decision_required: str

    def render(self) -> str:
        return (
            f"Dataset: {self.dataset}\n"
            f"Agent: {self.agent.value}\n"
            f"Required information: {self.required_information}\n"
            f"Available information: {self.available_information}\n"
            f"Compatibility: {'COMPATIBLE' if self.compatible else 'NOT COMPATIBLE'}\n"
            f"Research implication: {self.research_implication}\n"
            f"Implementation decision required: {self.implementation_decision_required}\n"
        )


def assess(dataset_name: str, schema: DatasetSchema) -> list[CompatibilityReport]:
    provided = DATASET_PROVIDES_TELEMETRY.get(dataset_name, set())
    reports: list[CompatibilityReport] = []

    for agent, required in AGENT_REQUIRED_TELEMETRY.items():
        compatible = required in provided
        if compatible:
            available = (
                f"{len(schema.numerical_columns)} numerical + "
                f"{len(schema.categorical_columns)} categorical flow fields"
            )
            implication = (
                "Agent can be trained/evaluated directly against this "
                "dataset's native features."
            )
            decision = "None — proceed with training using the harmonised flow features."
        else:
            available = (
                f"Only {required.value.replace('_', ' ')} is required but this "
                f"dataset provides flow-level network statistics only "
                f"({len(schema.numerical_columns)} numerical + "
                f"{len(schema.categorical_columns)} categorical fields, all network-flow)."
            )
            implication = (
                "This agent cannot be validly trained end-to-end against "
                f"{dataset_name} for its full intended behaviour; any result "
                "reported here would misrepresent the agent's real-world "
                "capability."
            )
            decision = (
                "Either (a) restrict this agent's benchmark evaluation to a "
                "network-flow-derived behavioural proxy and document that "
                "scoping explicitly, or (b) exclude this agent from "
                f"{dataset_name}-based experiments and note that its full "
                "design requires a host/file/auth telemetry source not "
                "present in this benchmark dataset (see threat_hunting/ "
                "path for where such telemetry would come from operationally)."
            )
        reports.append(CompatibilityReport(
            dataset=dataset_name,
            agent=agent,
            required_information=required.value,
            available_information=available,
            compatible=compatible,
            research_implication=implication,
            implementation_decision_required=decision,
        ))
    return reports
