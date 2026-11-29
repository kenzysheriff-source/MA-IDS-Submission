
"""Experimental federated aggregation for MA-IDS shared encoders.

Local research simulation only. No differential privacy, secure
aggregation, remote transport, or resistance to model poisoning.
"""

from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Callable, Sequence
import math

import numpy as np

from ma_ids.federated.shared_context_encoder import (
    SharedContextEncoder,
)


@dataclass(frozen=True)
class EncoderClient:
    site_id: str
    encoder: SharedContextEncoder
    training_samples: int


@dataclass(frozen=True)
class EncoderRoundReport:
    participant_sites: tuple[str, ...]
    total_training_samples: int
    architecture: tuple
    aggregation: str


class EncoderFederationError(ValueError):
    pass


class EncoderFederation:
    """Synchronous, explicitly authorized encoder FedAvg.

    Caller supplies a site authorization function connected to
    the existing Federated Coordinator's site registry.
    """

    def __init__(
        self,
        *,
        is_authorized_site: Callable[[str], bool],
        min_clients: int = 2,
    ):
        if not callable(is_authorized_site):
            raise TypeError("Authorization callback required")
        if type(min_clients) is not int or min_clients < 2:
            raise ValueError("min_clients must be >= 2")

        self.is_authorized_site = is_authorized_site
        self.min_clients = min_clients

    @staticmethod
    def _snapshot(client: EncoderClient):
        if not isinstance(client, EncoderClient):
            raise EncoderFederationError("INVALID_CLIENT")

        if (
            not isinstance(client.site_id, str)
            or not client.site_id.strip()
            or client.encoder.site_id != client.site_id
        ):
            raise EncoderFederationError("SITE_IDENTITY_MISMATCH")

        if (
            type(client.training_samples) is not int
            or client.training_samples <= 0
        ):
            raise EncoderFederationError("INVALID_SAMPLE_COUNT")

        if not isinstance(client.encoder, SharedContextEncoder):
            raise EncoderFederationError("INVALID_ENCODER")

        if not client.encoder.trained:
            raise EncoderFederationError("UNTRAINED_ENCODER")

        params = client.encoder.export_parameters()

        for key in ("W", "b", "head"):
            arr = np.asarray(params[key], dtype=np.float64)
            if not np.all(np.isfinite(arr)):
                raise EncoderFederationError(
                    "NONFINITE_MODEL_PARAMETERS"
                )

        if not math.isfinite(float(params["head_bias"])):
            raise EncoderFederationError(
                "NONFINITE_MODEL_PARAMETERS"
            )

        return params

    def aggregate(
        self,
        clients: Sequence[EncoderClient],
        *,
        global_encoder: SharedContextEncoder,
    ) -> EncoderRoundReport:
        """Validate every client before modifying global parameters."""
        clients = tuple(clients)

        if len(clients) < self.min_clients:
            raise EncoderFederationError("INSUFFICIENT_CLIENTS")

        if not isinstance(global_encoder, SharedContextEncoder):
            raise EncoderFederationError("INVALID_GLOBAL_ENCODER")

        seen = set()
        snapshots = []

        for client in clients:
            params = self._snapshot(client)

            if client.site_id in seen:
                raise EncoderFederationError("DUPLICATE_SITE")

            seen.add(client.site_id)

            if not self.is_authorized_site(client.site_id):
                raise EncoderFederationError("UNAUTHORIZED_SITE")

            if tuple(params["architecture"]) != (
                global_encoder.architecture
            ):
                raise EncoderFederationError(
                    "INCOMPATIBLE_ENCODER_ARCHITECTURE"
                )

            snapshots.append(params)

        total = sum(c.training_samples for c in clients)

        if total <= 0:
            raise EncoderFederationError("INVALID_SAMPLE_COUNT")

        weights = [
            c.training_samples / total for c in clients
        ]

        combined = {
            "architecture": global_encoder.architecture,
        }

        for key in ("W", "b", "head"):
            combined[key] = np.zeros_like(
                snapshots[0][key], dtype=np.float64
            )

            for weight, params in zip(weights, snapshots):
                combined[key] += weight * params[key]

        combined["head_bias"] = sum(
            weight * float(params["head_bias"])
            for weight, params in zip(weights, snapshots)
        )

        # Validate the complete aggregate through the encoder's
        # existing atomic parameter loader.
        global_encoder.load_parameters(combined)

        return EncoderRoundReport(
            participant_sites=tuple(
                client.site_id for client in clients
            ),
            total_training_samples=total,
            architecture=global_encoder.architecture,
            aggregation="sample_weighted_fedavg",
        )
