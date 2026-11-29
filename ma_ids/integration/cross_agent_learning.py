
"""Recipient-specific learning from privacy-approved cross-agent context.

Research prototype:
- Keeps specialist models frozen.
- Trains one adapter per recipient and site.
- Accepts only known specialist-to-specialist routes.
- Requires independently verified training labels.
- Never treats source-agent predictions as ground truth.
- Does not perform network communication or federated aggregation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable
import math

import numpy as np


APPROVED_ROUTES = {
    ("traffic_monitor", "lateral_movement"): "network_anomaly",
    ("behavior_analyst", "traffic_monitor"): "behavior_anomaly",
    ("privilege_escalation", "behavior_analyst"): "host_attack_indicator",
    ("privilege_escalation", "file_integrity"): "host_attack_indicator",
    ("file_integrity", "privilege_escalation"): "file_change_anomaly",
    ("lateral_movement", "traffic_monitor"): "lateral_movement_indicator",
}

SPECIALISTS = (
    "traffic_monitor",
    "behavior_analyst",
    "privilege_escalation",
    "file_integrity",
    "lateral_movement",
)


@dataclass(frozen=True)
class LearningObservation:
    site_id: str
    recipient_agent: str
    correlation_token: str
    time_bucket: str
    baseline_score: float
    contexts: tuple = field(default_factory=tuple)

    # Labels are deliberately not part of inference observations.


@dataclass(frozen=True)
class VerifiedTrainingExample:
    observation: LearningObservation
    true_label: int
    verification_source: str


def _score(value) -> float:
    if isinstance(value, (bool, str, bytes)):
        raise ValueError("Scores must be numeric")

    value = float(value)

    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError("Scores must be finite and within [0, 1]")

    return value


class CrossAgentLearningAdapter:
    """Locally trained, recipient-specific logistic learning adapter."""

    def __init__(
        self,
        *,
        site_id: str,
        recipient_agent: str,
        learning_rate: float = 0.1,
        epochs: int = 400,
        regularization: float = 0.01,
    ):
        if not site_id:
            raise ValueError("site_id is required")

        if recipient_agent not in SPECIALISTS:
            raise ValueError("Unknown specialist")

        if learning_rate <= 0 or epochs <= 0 or regularization < 0:
            raise ValueError("Invalid training hyperparameters")

        self.site_id = site_id
        self.recipient_agent = recipient_agent
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.regularization = regularization

        self.allowed_sources = tuple(
            source
            for source in SPECIALISTS
            if (source, recipient_agent) in APPROVED_ROUTES
        )

        self.weights = None
        self.bias = 0.0
        self.threshold = 0.5

    def _features(self, obs: LearningObservation) -> np.ndarray:
        if not isinstance(obs, LearningObservation):
            raise TypeError("Expected LearningObservation")

        if obs.site_id != self.site_id:
            raise ValueError("CROSS_SITE_LEARNING_BLOCKED")

        if obs.recipient_agent != self.recipient_agent:
            raise ValueError("RECIPIENT_MISMATCH")

        if not obs.correlation_token or not obs.time_bucket:
            raise ValueError("Missing correlation identity")

        features = [_score(obs.baseline_score)]
        by_source = {}

        for context in obs.contexts:
            required = (
                "site_id",
                "recipient_agent",
                "source_agent",
                "context_type",
                "correlation_token",
                "time_bucket",
                "risk_score",
                "verified_ground_truth",
            )

            if any(not hasattr(context, k) for k in required):
                raise ValueError("INVALID_CONTEXT_SCHEMA")

            if (
                context.site_id != obs.site_id
                or context.recipient_agent != obs.recipient_agent
                or context.correlation_token != obs.correlation_token
                or context.time_bucket != obs.time_bucket
            ):
                raise ValueError("CONTEXT_IDENTITY_MISMATCH")

            route = (
                context.source_agent,
                obs.recipient_agent,
            )

            if APPROVED_ROUTES.get(route) != context.context_type:
                raise ValueError("UNAUTHORIZED_CONTEXT_ROUTE")

            if context.verified_ground_truth is not False:
                raise ValueError("PREDICTION_IS_NOT_GROUND_TRUTH")

            if context.source_agent in by_source:
                raise ValueError("DUPLICATE_SOURCE_CONTEXT")

            by_source[context.source_agent] = _score(
                context.risk_score
            )

        # Fixed-length features:
        # original specialist score, then risk and presence per source.
        for source in self.allowed_sources:
            present = source in by_source
            features.extend([
                by_source[source] if present else 0.0,
                1.0 if present else 0.0,
            ])

        return np.asarray(features, dtype=np.float64)

    @staticmethod
    def _sigmoid(z):
        z = np.clip(z, -40.0, 40.0)
        return 1.0 / (1.0 + np.exp(-z))

    def _matrix(self, observations: Iterable[LearningObservation]):
        observations = list(observations)

        if not observations:
            raise ValueError("At least one observation is required")

        return np.vstack([
            self._features(obs) for obs in observations
        ])

    def fit(
        self,
        training_examples: Iterable[VerifiedTrainingExample],
        validation_examples: Iterable[VerifiedTrainingExample],
    ):
        """Train on verified local examples; calibrate on disjoint validation."""

        train = list(training_examples)
        validation = list(validation_examples)

        if not train or not validation:
            raise ValueError("Train and validation sets must be nonempty")

        for ex in train + validation:
            if not isinstance(ex, VerifiedTrainingExample):
                raise TypeError("VerifiedTrainingExample required")

            if type(ex.true_label) is not int or ex.true_label not in (0, 1):
                raise ValueError("Verified binary label required")

            if not ex.verification_source.strip():
                raise ValueError("Missing independent verification source")

            if ex.verification_source in (
                "model_prediction",
                "agent_prediction",
                "pseudo_label",
            ):
                raise ValueError("UNVERIFIED_LABEL_SOURCE")

        train_keys = {
            (x.observation.site_id, x.observation.correlation_token)
            for x in train
        }
        validation_keys = {
            (x.observation.site_id, x.observation.correlation_token)
            for x in validation
        }

        if len(train_keys) != len(train) or len(validation_keys) != len(validation):
            raise ValueError("Duplicate observation within split")

        if train_keys & validation_keys:
            raise ValueError("TRAIN_VALIDATION_LEAKAGE")

        y = np.asarray([x.true_label for x in train], dtype=np.float64)

        if len(np.unique(y)) < 2:
            raise ValueError("Training requires both classes")

        X = self._matrix(x.observation for x in train)
        X_val = self._matrix(x.observation for x in validation)

        y_val = np.asarray(
            [x.true_label for x in validation],
            dtype=np.int64,
        )

        # Deterministic full-batch logistic learning.
        weights = np.zeros(X.shape[1], dtype=np.float64)
        bias = 0.0

        for _ in range(self.epochs):
            prediction = self._sigmoid(X @ weights + bias)
            error = prediction - y

            gradient = (
                X.T @ error / len(y)
                + self.regularization * weights
            )

            weights -= self.learning_rate * gradient
            bias -= self.learning_rate * float(np.mean(error))

        scores = self._sigmoid(X_val @ weights + bias)

        # Validation-only decision threshold.
        # F1 selection here is an initial research baseline,
        # not a guarantee of fewer false positives.
        candidates = sorted(
            set([0.0, 0.5, 1.0] + scores.tolist())
        )

        best = (-1.0, float("-inf"))
        selected = 0.5

        for threshold in candidates:
            predicted = (scores >= threshold).astype(int)

            tp = int(np.sum((predicted == 1) & (y_val == 1)))
            fp = int(np.sum((predicted == 1) & (y_val == 0)))
            fn = int(np.sum((predicted == 0) & (y_val == 1)))

            f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0

            # Tie-breaker favors higher thresholds.
            key = (f1, threshold)

            if key > best:
                best = key
                selected = threshold

        self.weights = weights
        self.bias = bias
        self.threshold = float(selected)

        return {
            "training_samples": len(train),
            "validation_samples": len(validation),
            "feature_count": X.shape[1],
            "selected_threshold": self.threshold,
            "validation_f1": best[0],
            "recipient_agent": self.recipient_agent,
            "site_id": self.site_id,
        }

    def predict_scores(
        self,
        observations: Iterable[LearningObservation],
    ) -> np.ndarray:
        if self.weights is None:
            raise RuntimeError("Adapter has not been trained")

        X = self._matrix(observations)
        return self._sigmoid(X @ self.weights + self.bias)

    def predict(
        self,
        observations: Iterable[LearningObservation],
    ) -> np.ndarray:
        return (
            self.predict_scores(observations) >= self.threshold
        ).astype(int)
