"""MA-IDS adapter for Flower's SecAgg+ client protocol.

The surrounding Flower ClientApp must install secaggplus_mod.
This adapter alone does NOT provide secure aggregation or DP.
"""

from __future__ import annotations

import numpy as np
from flwr.client import NumPyClient

from ma_ids.federated.client import FederatedClient


class MAIDSFlowerClient(NumPyClient):
    def __init__(
        self,
        client: FederatedClient,
        local_steps: int,
        *,
        authorized: bool = False,
    ):
        if not authorized:
            raise PermissionError(
                "SITE_AUTHORIZATION_REQUIRED"
            )

        if not isinstance(client, FederatedClient):
            raise TypeError("Expected a FederatedClient")

        if int(local_steps) <= 0:
            raise ValueError("local_steps must be positive")

        self.client = client
        self.local_steps = int(local_steps)

    def get_parameters(self, config):
        params = self.client.agent.get_parameters()
        return [
            np.asarray(p).copy()
            for p in params
        ]

    def fit(self, parameters, config):
        expected = self.client.agent.get_parameters()

        if len(parameters) != len(expected):
            raise ValueError(
                "FEDERATED_PARAMETER_COUNT_MISMATCH"
            )

        checked = []

        for i, (incoming, reference) in enumerate(
            zip(parameters, expected)
        ):
            value = np.asarray(incoming)
            reference = np.asarray(reference)

            if value.shape != reference.shape:
                raise ValueError(
                    f"FEDERATED_SHAPE_MISMATCH: {i}"
                )

            if not np.issubdtype(value.dtype, np.floating):
                raise TypeError(
                    f"FEDERATED_INVALID_DTYPE: {i}"
                )

            if not np.isfinite(value).all():
                raise ValueError(
                    f"FEDERATED_NONFINITE_PARAMETER: {i}"
                )

            checked.append(
                value.astype(reference.dtype, copy=True)
            )

        update = self.client.train_round(
            checked,
            self.local_steps,
        )

        if update.n_samples <= 0:
            raise ValueError(
                "FEDERATED_INVALID_SAMPLE_COUNT"
            )

        if update.steps <= 0:
            raise ValueError(
                "FEDERATED_NO_TRAINING_PERFORMED"
            )

        new_params = [
            np.asarray(p).copy()
            for p in update.params
        ]

        if len(new_params) != len(expected):
            raise ValueError(
                "FEDERATED_OUTPUT_COUNT_MISMATCH"
            )

        for i, (value, reference) in enumerate(
            zip(new_params, expected)
        ):
            if value.shape != np.asarray(reference).shape:
                raise ValueError(
                    f"FEDERATED_OUTPUT_SHAPE_MISMATCH: {i}"
                )

            if not np.isfinite(value).all():
                raise ValueError(
                    f"FEDERATED_OUTPUT_NONFINITE: {i}"
                )

        return (
            new_params,
            int(update.n_samples),
            {"local_training_steps": int(update.steps)},
        )

    def evaluate(self, parameters, config):
        raise RuntimeError(
            "CENTRAL_VALIDATION_DISABLED: "
            "evaluation data must remain site-local "
            "or use an explicitly approved evaluation protocol"
        )
