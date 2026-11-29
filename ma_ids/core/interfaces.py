"""
Common cross-cutting interfaces (Stage 1).

These are intentionally minimal at this stage: BaseAgent itself (Stage 3),
DatasetAdapter (Stage 2, in datasets/base.py) and ThreatHuntingSource
(Stage 9, in threat_hunting/source.py) each get their own dedicated ABC
close to their concrete implementations, per the target project structure.
What belongs here is the handful of behaviours shared *across* those
modules so later stages don't duplicate lifecycle boilerplate.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class Configurable(ABC):
    """Anything constructed from a validated config section, never literals."""

    @property
    @abstractmethod
    def config(self) -> Any:
        ...


class Checkpointable(ABC):
    """Anything that must support save/load for reproducibility (Part V)."""

    @abstractmethod
    def save_checkpoint(self, path: str) -> None:
        ...

    @abstractmethod
    def load_checkpoint(self, path: str) -> None:
        ...
