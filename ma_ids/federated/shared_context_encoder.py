
"""Trainable shared threat-context encoder for MA-IDS.

Milestone 6C:
- Fixed six-feature input contract from SharedContextFusion.
- Trainable, deterministic neural context representation.
- Explicit site isolation and verified-label requirements.
- Compatible parameter export/import for later federation.

NOT implemented here: DP, secure aggregation, FedAvg,
authenticated upload, or native specialist model training.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np


FEATURE_VERSION = "ma_ids_context_v1"
INPUT_DIM = 6

FORBIDDEN_LABEL_SOURCES = frozenset({
    "model_prediction",
    "agent_prediction",
    "pseudo_label",
    "self_reported_model_output",
})


@dataclass(frozen=True)
class EncoderExample:
    site_id: str
    correlation_token: str
    time_bucket: str
    features: tuple[float, ...]
    label: int
    verification_source: str


class SharedContextEncoder:
    """Local trainable encoder with a supervised risk head."""

    def __init__(
        self,
        *,
        site_id: str,
        hidden_dim: int = 8,
        seed: int = 42,
    ):
        if not isinstance(site_id, str) or not site_id.strip():
            raise ValueError("Site identifier is required")

        if type(hidden_dim) is not int or hidden_dim < 2:
            raise ValueError("Invalid hidden dimension")

        self.site_id = site_id
        self.hidden_dim = hidden_dim
        self.version = FEATURE_VERSION

        rng = np.random.default_rng(seed)

        self.W = rng.normal(
            0, 0.1, (INPUT_DIM, hidden_dim)
        )
        self.b = np.zeros(hidden_dim, dtype=float)

        self.head = rng.normal(0, 0.1, hidden_dim)
        self.head_bias = 0.0
        self.trained = False

    @property
    def architecture(self):
        return (
            self.version,
            INPUT_DIM,
            self.hidden_dim,
        )

    @staticmethod
    def _validate_features(features):
        values = np.asarray(features)

        if values.shape != (INPUT_DIM,):
            raise ValueError("FEATURE_SCHEMA_MISMATCH")

        if values.dtype.kind not in "iuf":
            raise ValueError("NON_NUMERIC_FEATURES")

        values = values.astype(float)

        if (
            not np.all(np.isfinite(values))
            or np.any(values < 0)
            or np.any(values > 1)
        ):
            raise ValueError("INVALID_CONTEXT_FEATURES")

        return values

    def _validate_examples(self, examples):
        examples = tuple(examples)

        if not examples:
            raise ValueError("Examples cannot be empty")

        keys = set()
        rows = []
        labels = []

        for ex in examples:
            if not isinstance(ex, EncoderExample):
                raise TypeError("EncoderExample required")

            if ex.site_id != self.site_id:
                raise ValueError("CROSS_SITE_TRAINING_BLOCKED")

            if not ex.correlation_token or not ex.time_bucket:
                raise ValueError("MISSING_CONTEXT_IDENTITY")

            if type(ex.label) is not int or ex.label not in (0, 1):
                raise ValueError("VERIFIED_BINARY_LABEL_REQUIRED")

            if (
                not isinstance(ex.verification_source, str)
                or not ex.verification_source.strip()
                or ex.verification_source.strip().lower()
                in FORBIDDEN_LABEL_SOURCES
            ):
                raise ValueError("UNVERIFIED_LABEL_SOURCE")

            key = (
                ex.site_id,
                ex.correlation_token,
                ex.time_bucket,
            )

            if key in keys:
                raise ValueError("DUPLICATE_TRAINING_EXAMPLE")

            keys.add(key)
            rows.append(self._validate_features(ex.features))
            labels.append(ex.label)

        return (
            np.vstack(rows),
            np.asarray(labels, dtype=float),
            keys,
        )

    @staticmethod
    def _sigmoid(z):
        z = np.clip(z, -40.0, 40.0)
        return 1.0 / (1.0 + np.exp(-z))

    def encode(self, features):
        """Return the learned context embedding."""
        X = self._validate_features(features)
        return np.tanh(X @ self.W + self.b)

    def predict_risk(self, features):
        """Return supervised head risk estimate."""
        z = self.encode(features)
        return float(self._sigmoid(z @ self.head + self.head_bias))

    def fit(
        self,
        training_examples,
        validation_examples,
        *,
        epochs=300,
        learning_rate=0.1,
    ):
        if type(epochs) is not int or epochs < 1:
            raise ValueError("Invalid epochs")

        if (
            not isinstance(learning_rate, (int, float))
            or isinstance(learning_rate, bool)
            or not math.isfinite(learning_rate)
            or learning_rate <= 0
        ):
            raise ValueError("Invalid learning rate")

        X, y, train_keys = self._validate_examples(
            training_examples
        )

        X_val, y_val, validation_keys = self._validate_examples(
            validation_examples
        )

        if train_keys & validation_keys:
            raise ValueError("TRAIN_VALIDATION_LEAKAGE")

        if len(np.unique(y)) != 2:
            raise ValueError("Training requires both classes")

        n = len(X)

        for _ in range(epochs):
            hidden = np.tanh(X @ self.W + self.b)
            risk = self._sigmoid(
                hidden @ self.head + self.head_bias
            )

            # Binary cross-entropy gradients.
            error = (risk - y) / n

            grad_head = hidden.T @ error
            grad_head_bias = float(np.sum(error))

            grad_hidden = (
                error[:, None] * self.head[None, :]
            ) * (1.0 - hidden ** 2)

            grad_W = X.T @ grad_hidden
            grad_b = np.sum(grad_hidden, axis=0)

            # Apply all gradients from the same forward pass.
            self.W -= learning_rate * grad_W
            self.b -= learning_rate * grad_b
            self.head -= learning_rate * grad_head
            self.head_bias -= learning_rate * grad_head_bias

        self.trained = True

        hidden_val = np.tanh(X_val @ self.W + self.b)
        predictions = self._sigmoid(
            hidden_val @ self.head + self.head_bias
        )

        eps = 1e-12

        loss = -np.mean(
            y_val * np.log(np.clip(predictions, eps, 1))
            + (1 - y_val)
            * np.log(np.clip(1 - predictions, eps, 1))
        )

        return {
            "site_id": self.site_id,
            "architecture": self.architecture,
            "training_samples": len(X),
            "validation_samples": len(X_val),
            "validation_log_loss": float(loss),
            "trained": True,
        }

    def export_parameters(self):
        """Local parameter snapshot. Not a privacy-safe upload."""
        if not self.trained:
            raise RuntimeError("Encoder must be trained first")

        return {
            "architecture": self.architecture,
            "W": self.W.copy(),
            "b": self.b.copy(),
            "head": self.head.copy(),
            "head_bias": float(self.head_bias),
        }

    def load_parameters(self, parameters):
        """Install compatible, finite encoder parameters."""
        if tuple(parameters["architecture"]) != self.architecture:
            raise ValueError("INCOMPATIBLE_ENCODER_ARCHITECTURE")

        specs = {
            "W": (INPUT_DIM, self.hidden_dim),
            "b": (self.hidden_dim,),
            "head": (self.hidden_dim,),
        }

        validated = {}

        for key, expected_shape in specs.items():
            value = np.asarray(parameters[key], dtype=float)

            if (
                value.shape != expected_shape
                or not np.all(np.isfinite(value))
            ):
                raise ValueError("INVALID_ENCODER_PARAMETERS")

            validated[key] = value.copy()

        head_bias = float(parameters["head_bias"])

        if not math.isfinite(head_bias):
            raise ValueError("INVALID_ENCODER_PARAMETERS")

        # Commit only after complete validation.
        self.W = validated["W"]
        self.b = validated["b"]
        self.head = validated["head"]
        self.head_bias = head_bias
        self.trained = True
