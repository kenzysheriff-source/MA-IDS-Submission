"""Experimental federated-update protection primitives.

These functions implement clipping and Gaussian perturbation.

IMPORTANT:
    They do not independently establish differential privacy.
    A valid privacy guarantee requires an explicit adjacency definition,
    threat model, release mechanism, sensitivity analysis, and accountant.
"""

from __future__ import annotations

from typing import Sequence
import secrets

import numpy as np


def update_l2_norm(update: Sequence[np.ndarray]) -> float:
    """Calculate global L2 norm across all parameter arrays."""
    total = 0.0

    for parameter in update:
        array = np.asarray(parameter, dtype=np.float64)

        if not np.all(np.isfinite(array)):
            raise ValueError("Update contains non-finite values")

        total += float(np.sum(array * array))

    return float(np.sqrt(total))


def clip_update(
    update: Sequence[np.ndarray],
    max_norm: float,
) -> list[np.ndarray]:
    """Clip an entire parameter update to a maximum L2 norm."""
    if not np.isfinite(max_norm) or max_norm <= 0:
        raise ValueError("max_norm must be finite and positive")

    norm = update_l2_norm(update)
    scale = min(1.0, max_norm / max(norm, 1e-12))

    return [
        np.asarray(parameter, dtype=np.float64) * scale
        for parameter in update
    ]


def add_gaussian_noise(
    update: Sequence[np.ndarray],
    noise_std: float,
    rng: np.random.Generator | None = None,
) -> list[np.ndarray]:
    """Perturb update arrays using Gaussian noise.

    When rng is omitted, initialize a generator from OS entropy.

    Supplying a deterministic generator is useful for testing only.
    """
    if not np.isfinite(noise_std) or noise_std < 0:
        raise ValueError("noise_std must be non-negative")

    if rng is None:
        rng = np.random.default_rng(
            secrets.randbits(128)
        )

    return [
        np.asarray(parameter, dtype=np.float64)
        + rng.normal(
            loc=0.0,
            scale=noise_std,
            size=np.asarray(parameter).shape,
        )
        for parameter in update
    ]


def compute_update(
    local_params: Sequence[np.ndarray],
    global_params: Sequence[np.ndarray],
) -> list[np.ndarray]:
    """Return local parameter differences relative to global weights."""
    if len(local_params) != len(global_params):
        raise ValueError("Parameter-list length mismatch")

    differences = []

    for local, global_value in zip(local_params, global_params):
        a = np.asarray(local, dtype=np.float64)
        b = np.asarray(global_value, dtype=np.float64)

        if a.shape != b.shape:
            raise ValueError("Parameter shape mismatch")

        differences.append(a - b)

    return differences
