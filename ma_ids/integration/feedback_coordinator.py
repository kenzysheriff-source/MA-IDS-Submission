"""Verified event-level feedback for MA-IDS specialist agents.

Feedback requires independently verified, event-specific ground truth.
Agent disagreements and incident-level labels are not ground truth.

This module assigns rewards and produces feedback records.
It does not train or modify models.
"""

from dataclasses import dataclass
from typing import Literal

Outcome = Literal["TP", "TN", "FP", "FN"]


@dataclass(frozen=True)
class VerifiedOutcome:
    site_id: str
    dataset_id: str
    event_id: str
    agent: str
    true_label: int
    verification_source: str


@dataclass(frozen=True)
class AgentFeedback:
    site_id: str
    dataset_id: str
    event_id: str
    agent: str
    predicted_label: int
    true_label: int
    outcome: Outcome
    reward: float
    verification_source: str


@dataclass(frozen=True)
class RewardPolicy:
    true_positive: float = 2.0
    true_negative: float = 1.0
    false_positive: float = -2.0
    false_negative: float = -5.0

    def reward_for(self, outcome: Outcome) -> float:
        return {
            "TP": self.true_positive,
            "TN": self.true_negative,
            "FP": self.false_positive,
            "FN": self.false_negative,
        }[outcome]


class FeedbackCoordinator:
    def __init__(self, policy=None):
        self.policy = policy or RewardPolicy()

    def evaluate(self, predictions, verified_outcomes):
        """Match original predictions to independently verified outcomes.

        Both collections contain dictionaries with explicit site identity.
        Unverified predictions produce no feedback.
        """
        outcomes = {}

        for row in verified_outcomes:
            label = row.true_label
            if type(label) is not int or label not in (0, 1):
                raise ValueError("Ground truth must be binary")

            if not row.verification_source:
                raise ValueError("Missing verification source")

            key = (
                row.site_id,
                row.dataset_id,
                row.event_id,
                row.agent,
            )

            if key in outcomes:
                raise ValueError(f"Duplicate ground truth: {key}")

            outcomes[key] = row

        feedback = []
        seen_predictions = set()

        for prediction in predictions:
            key = (
                prediction["site_id"],
                prediction["dataset_id"],
                prediction["event_id"],
                prediction["agent"],
            )

            if key in seen_predictions:
                raise ValueError(f"Duplicate prediction: {key}")

            seen_predictions.add(key)

            decision = prediction["decision"]

            if type(decision) is not int or decision not in (0, 1):
                raise ValueError("Prediction must be binary")

            verified = outcomes.get(key)

            if verified is None:
                continue

            truth = verified.true_label

            if decision == 1 and truth == 1:
                outcome = "TP"
            elif decision == 0 and truth == 0:
                outcome = "TN"
            elif decision == 1 and truth == 0:
                outcome = "FP"
            else:
                outcome = "FN"

            feedback.append(
                AgentFeedback(
                    site_id=key[0],
                    dataset_id=key[1],
                    event_id=key[2],
                    agent=key[3],
                    predicted_label=decision,
                    true_label=truth,
                    outcome=outcome,
                    reward=self.policy.reward_for(outcome),
                    verification_source=verified.verification_source,
                )
            )

        return feedback
