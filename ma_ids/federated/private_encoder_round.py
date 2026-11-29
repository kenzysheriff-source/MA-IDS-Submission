
"""Experimental client-level DP release for shared encoder updates.

Threat model:
- Fixed participant count and public participation schedule.
- Replace-one-client adjacency.
- L2-clipped client updates.
- Gaussian noise applied to the released aggregate.
- Trusted coordinator sees individual updates.

NOT secure aggregation. NOT local DP. NOT production ready.
"""

from dataclasses import dataclass
from math import sqrt, log, isfinite
from secrets import SystemRandom

import numpy as np


PARAMETER_KEYS = ("W", "b", "head", "head_bias")


@dataclass(frozen=True)
class PrivacyReport:
    clients: int
    clipping_norm: float
    noise_multiplier: float
    epsilon: float
    delta: float
    releases: int
    adjacency: str = "replace_one_client"


class PrivateEncoderAggregator:
    def __init__(
        self,
        *,
        clip_norm: float = 1.0,
        noise_multiplier: float = 5.0,
        delta: float = 1e-5,
        min_clients: int = 2,
        max_epsilon: float = 10.0,
    ):
        if not isfinite(clip_norm) or clip_norm <= 0:
            raise ValueError("Invalid clipping norm")

        if not isfinite(noise_multiplier) or noise_multiplier <= 0:
            raise ValueError("Invalid noise multiplier")

        if not 0 < delta < 1:
            raise ValueError("Invalid delta")

        if type(min_clients) is not int or min_clients < 2:
            raise ValueError("Invalid minimum clients")

        if not isfinite(max_epsilon) or max_epsilon <= 0:
            raise ValueError("Invalid privacy budget")

        self.clip_norm = float(clip_norm)
        self.noise_multiplier = float(noise_multiplier)
        self.delta = float(delta)
        self.min_clients = min_clients
        self.max_epsilon = float(max_epsilon)
        self.releases = 0
        self._random = SystemRandom()

    @staticmethod
    def _flatten(parameters, architecture):
        if tuple(parameters["architecture"]) != tuple(architecture):
            raise ValueError("INCOMPATIBLE_ARCHITECTURE")

        shapes = {
            "W": (architecture[1], architecture[2]),
            "b": (architecture[2],),
            "head": (architecture[2],),
            "head_bias": (),
        }

        parts = []

        for key in PARAMETER_KEYS:
            data = np.asarray(parameters[key], dtype=float)

            if data.shape != shapes[key]:
                raise ValueError("PARAMETER_SHAPE_MISMATCH")

            if not np.all(np.isfinite(data)):
                raise ValueError("NONFINITE_PARAMETERS")

            parts.append(data.reshape(-1))

        return np.concatenate(parts)

    @staticmethod
    def _unflatten(vector, architecture):
        input_dim, hidden_dim = architecture[1:3]
        offset = 0
        result = {"architecture": architecture}

        for key, shape in (
            ("W", (input_dim, hidden_dim)),
            ("b", (hidden_dim,)),
            ("head", (hidden_dim,)),
            ("head_bias", ()),
        ):
            count = int(np.prod(shape)) if shape else 1
            segment = vector[offset:offset + count]
            value = segment.reshape(shape).copy()

            result[key] = (
                float(value) if not shape else value
            )
            offset += count

        return result

    def _epsilon(self, releases):
        # zCDP composition of repeated Gaussian mechanisms.
        # Each release: Gaussian std = q * L2 sensitivity.
        rho = releases / (2.0 * self.noise_multiplier ** 2)

        return rho + 2.0 * sqrt(rho * log(1.0 / self.delta))

    def release(
        self,
        *,
        global_encoder,
        client_encoders,
        authorized_sites,
    ):
        clients = tuple(client_encoders)
        allowed = set(authorized_sites)

        if len(clients) < self.min_clients:
            raise ValueError("INSUFFICIENT_CLIENTS")

        if len(allowed) < self.min_clients:
            raise ValueError("INSUFFICIENT_AUTHORIZED_SITES")

        if self._epsilon(self.releases + 1) > self.max_epsilon:
            raise ValueError("PRIVACY_BUDGET_EXHAUSTED")

        architecture = global_encoder.architecture
        reference = {
            "architecture": architecture,
            "W": global_encoder.W.copy(),
            "b": global_encoder.b.copy(),
            "head": global_encoder.head.copy(),
            "head_bias": global_encoder.head_bias,
        }

        reference_vector = self._flatten(
            reference, architecture
        )

        seen = set()
        bounded_updates = []

        for encoder in clients:
            if encoder.site_id in seen:
                raise ValueError("DUPLICATE_SITE")

            if encoder.site_id not in allowed:
                raise ValueError("UNAUTHORIZED_SITE")

            if not encoder.trained:
                raise ValueError("UNTRAINED_ENCODER")

            seen.add(encoder.site_id)

            vector = self._flatten(
                encoder.export_parameters(),
                architecture,
            )

            update = vector - reference_vector
            norm = float(np.linalg.norm(update))

            if not isfinite(norm):
                raise ValueError("NONFINITE_UPDATE")

            if norm > self.clip_norm:
                update *= self.clip_norm / norm

            bounded_updates.append(update)

        # Equal-weight fixed-client release.
        aggregate_update = np.mean(
            np.stack(bounded_updates), axis=0
        )

        # Replace-one sensitivity of mean of L2-bounded updates.
        sensitivity = (
            2.0 * self.clip_norm / len(clients)
        )

        sigma = self.noise_multiplier * sensitivity

        noise = np.fromiter(
            (
                self._random.gauss(0.0, sigma)
                for _ in range(len(aggregate_update))
            ),
            dtype=float,
            count=len(aggregate_update),
        )

        private_vector = (
            reference_vector + aggregate_update + noise
        )

        if not np.all(np.isfinite(private_vector)):
            raise ValueError("NONFINITE_PRIVATE_AGGREGATE")

        private_parameters = self._unflatten(
            private_vector, architecture
        )

        # Atomic parameter validation and installation.
        global_encoder.load_parameters(private_parameters)

        self.releases += 1

        return PrivacyReport(
            clients=len(clients),
            clipping_norm=self.clip_norm,
            noise_multiplier=self.noise_multiplier,
            epsilon=self._epsilon(self.releases),
            delta=self.delta,
            releases=self.releases,
        )
