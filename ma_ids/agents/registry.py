"""Maps agent names to implementations (only implemented agents listed)."""
from ma_ids.agents.behavior_analyst import BehaviorAnalystAgent
from ma_ids.agents.file_integrity_dqn import FileIntegrityAgent
from ma_ids.agents.lateral_movement import LateralMovementAgent
from ma_ids.agents.privilege_escalation import PrivilegeEscalationAgent
from ma_ids.agents.traffic_monitor import TrafficMonitorAgent

AGENTS = {
    "traffic_monitor": TrafficMonitorAgent,
    "file_integrity": FileIntegrityAgent,
    "behavior_analyst": BehaviorAnalystAgent,
    "privilege_escalation": PrivilegeEscalationAgent,
    "lateral_movement": LateralMovementAgent,
}
