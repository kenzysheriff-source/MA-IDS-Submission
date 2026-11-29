"""Conservative client-level Gaussian privacy calibration.

Adjacency:
    Replace the entire private dataset of one fixed, public site.

Assumptions:
    - Each released client update has global L2 norm <= clip_norm.
    - Noise is added locally before the update is released.
    - Each site releases at most one update per configured round.
    - Public metadata and site participation do not depend on private data.
    - Independent Gaussian randomness is used across releases.

Uses the standard sufficient Gaussian bound for epsilon in (0, 1):
    sigma >= sensitivity * sqrt(2 log(1.25/delta)) / epsilon

Uses basic adaptive composition across rounds.

This is NOT a DP-SGD or record-level privacy accountant.
"""

from dataclasses import dataclass
from math import log, sqrt, isfinite


@dataclass(frozen=True)
class ClientPrivacyBudget:
    epsilon_total: float
    delta_total: float
    rounds: int
    clip_norm: float

    def __post_init__(self):
        if not 0 < self.epsilon_total < 1:
            raise ValueError("Require 0 < epsilon_total < 1")
        if not 0 < self.delta_total < 1:
            raise ValueError("Require 0 < delta_total < 1")
        if self.rounds < 1:
            raise ValueError("rounds must be positive")
        if not isfinite(self.clip_norm) or self.clip_norm <= 0:
            raise ValueError("clip_norm must be positive and finite")

    @property
    def epsilon_per_round(self):
        return self.epsilon_total / self.rounds

    @property
    def delta_per_round(self):
        return self.delta_total / self.rounds

    @property
    def sensitivity(self):
        return 2.0 * self.clip_norm

    @property
    def noise_std(self):
        eps = self.epsilon_per_round
        delta = self.delta_per_round

        return (
            self.sensitivity
            * sqrt(2.0 * log(1.25 / delta))
            / eps
        )

    def report(self):
        return {
            "privacy_unit": "fixed_registered_site",
            "adjacency": "replace_one_site_private_dataset",
            "epsilon_upper_bound": self.epsilon_total,
            "delta_upper_bound": self.delta_total,
            "rounds": self.rounds,
            "epsilon_per_round": self.epsilon_per_round,
            "delta_per_round": self.delta_per_round,
            "clip_norm": self.clip_norm,
            "l2_sensitivity_bound": self.sensitivity,
            "gaussian_noise_std": self.noise_std,
            "accounting": "basic_composition",
            "record_level_dp_sgd": False,
            "integrated_with_training": False,
        }
