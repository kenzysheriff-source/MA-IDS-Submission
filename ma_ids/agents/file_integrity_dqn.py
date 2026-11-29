"""File Integrity agent - DQN over per-window file and registry change features.

Thesis Table 3.1 assigns DQN to the File Integrity Monitor. The learning code
is the Traffic Monitor's DQN; only the hyperparameter block
(`agents.file_integrity`) and the agent identity differ, so the federated
layer never averages it with the Traffic Monitor.
"""
from __future__ import annotations

from ma_ids.agents.traffic_monitor import TrafficMonitorAgent
from ma_ids.core.enums import AgentName


class FileIntegrityAgent(TrafficMonitorAgent):
    name = AgentName.FILE_INTEGRITY
    algorithm = "DQN"
