
"""MA-IDS native specialist context bridge.

Converts policy-authorized, fused and encoded context into
specialist-specific inputs without altering model checkpoints.

The caller must obtain SpecialistDelivery via the authenticated
FederatedCoordinator route and paper coordination round.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import numpy as np

from ma_ids.federated.shared_context import ALGORITHMS


@dataclass(frozen=True)
class NativeContext:
    site_id: str
    recipient_agent: str
    correlation_token: str
    time_bucket: str
    algorithm: str
    delivery_type: str
    embedding: tuple[float, ...]
    contributing_sources: tuple[str, ...]


class NativeContextBridge:
    def __init__(self, *, site_id: str, encoder):
        if not site_id:
            raise ValueError("Site ID required")
        if not encoder.trained:
            raise ValueError("Trained shared encoder required")
        self.site_id = site_id
        self.encoder = encoder

    @staticmethod
    def _check_bucket(value):
        try:
            date = datetime.strptime(
                value, "%Y-%m-%dT%H:%M:%SZ"
            ).replace(tzinfo=timezone.utc)
        except (ValueError, TypeError):
            raise ValueError("INVALID_TIME_BUCKET")

        if date.minute or date.second:
            raise ValueError("INVALID_TIME_BUCKET")

    def prepare(self, delivery, *, recipient_agent):
        context = delivery.context

        if context.site_id != self.site_id:
            raise ValueError("CROSS_SITE_DELIVERY_BLOCKED")

        if (
            context.recipient_agent != recipient_agent
            or delivery.recipient_agent != recipient_agent
        ):
            raise ValueError("RECIPIENT_MISMATCH")

        expected_algorithm = ALGORITHMS.get(recipient_agent)
        if expected_algorithm is None:
            raise ValueError("UNKNOWN_SPECIALIST")

        if delivery.algorithm != expected_algorithm:
            raise ValueError("ALGORITHM_MISMATCH")

        expected_types = {
            "DQN": "state_context_features",
            "PPO": "rollout_boundary_context",
            "SAC": "state_risk_prior",
            "GAT": "graph_node_context",
        }

        if delivery.delivery_type != expected_types[expected_algorithm]:
            raise ValueError("DELIVERY_TYPE_MISMATCH")

        self._check_bucket(context.time_bucket)

        if not context.correlation_token:
            raise ValueError("CORRELATION_TOKEN_REQUIRED")

        if not context.contributing_sources:
            raise ValueError("NO_SUPPORTING_EVIDENCE")

        if (
            len(set(context.contributing_sources))
            != len(context.contributing_sources)
        ):
            raise ValueError("DUPLICATE_SOURCE")

        features = np.asarray(context.features, dtype=float)

        if (
            features.shape != (6,)
            or not np.all(np.isfinite(features))
            or np.any(features < 0)
            or np.any(features > 1)
        ):
            raise ValueError("INVALID_FUSED_CONTEXT")

        embedding = np.asarray(
            self.encoder.encode(tuple(features)),
            dtype=float,
        )

        if (
            embedding.shape != (self.encoder.hidden_dim,)
            or not np.all(np.isfinite(embedding))
        ):
            raise ValueError("INVALID_ENCODER_OUTPUT")

        return NativeContext(
            site_id=context.site_id,
            recipient_agent=recipient_agent,
            correlation_token=context.correlation_token,
            time_bucket=context.time_bucket,
            algorithm=expected_algorithm,
            delivery_type=delivery.delivery_type,
            embedding=tuple(float(v) for v in embedding),
            contributing_sources=tuple(
                context.contributing_sources
            ),
        )

    @staticmethod
    def augment_vector(
        native_context: NativeContext,
        *,
        recipient_agent: str,
        observation,
    ):
        """Prepare candidate DQN/PPO/SAC observation augmentation.

        Only call at the model's controlled observation-building
        boundary. Models must be explicitly initialized/trained
        with the resulting increased dimensionality.
        """
        if native_context.recipient_agent != recipient_agent:
            raise ValueError("RECIPIENT_MISMATCH")

        if native_context.algorithm not in ("DQN", "PPO", "SAC"):
            raise ValueError("VECTOR_DELIVERY_NOT_SUPPORTED")

        original = np.asarray(observation, dtype=float)

        if (
            original.ndim != 1
            or not np.all(np.isfinite(original))
        ):
            raise ValueError("INVALID_OBSERVATION")

        context_vector = np.asarray(
            native_context.embedding,
            dtype=float,
        )

        return np.concatenate(
            (original, context_vector)
        )

    @staticmethod
    def augment_graph_nodes(
        native_context: NativeContext,
        *,
        node_features,
        matched_node_indices,
    ):
        """Prepare GAT node features using externally verified matches.

        Matching graph nodes must be established independently;
        correlation tokens are not graph node identities.
        """
        if native_context.algorithm != "GAT":
            raise ValueError("GRAPH_DELIVERY_NOT_SUPPORTED")

        X = np.asarray(node_features, dtype=float)

        if X.ndim != 2 or not np.all(np.isfinite(X)):
            raise ValueError("INVALID_GRAPH_FEATURES")

        indices = tuple(matched_node_indices)

        if not indices:
            raise ValueError("VERIFIED_GRAPH_NODE_MATCH_REQUIRED")

        if len(set(indices)) != len(indices):
            raise ValueError("DUPLICATE_GRAPH_NODES")

        if any(
            type(i) is not int or i < 0 or i >= X.shape[0]
            for i in indices
        ):
            raise ValueError("INVALID_GRAPH_NODE")

        # Unmatched nodes receive zero extra context features.
        # Whether this is a suitable missing-context encoding
        # must be validated during training.
        expanded = np.zeros(
            (X.shape[0], len(native_context.embedding)),
            dtype=float,
        )

        for index in indices:
            expanded[index] = native_context.embedding

        return np.concatenate((X, expanded), axis=1)
