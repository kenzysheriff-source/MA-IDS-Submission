"""Milestone 4: conservative in-process recipient-side context consumption.

Inputs must be derived from a trusted routing gateway (ContextMessage) and a
trusted local observation source (LocalPrediction). This module does not
perform sender authentication, networking, model training, or ground-truth
verification. Correlation tokens must have trusted provenance.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from math import isfinite
from typing import Iterable

from ma_ids.federated.knowledge_coordinator import ContextMessage, SPECIALISTS


class ContextConsumptionError(ValueError):
    """Unsafe/ambiguous context or prediction input."""


def _hour(value: str) -> datetime:
    if not isinstance(value, str):
        raise ContextConsumptionError('invalid_time_bucket')
    try:
        dt = datetime.fromisoformat(value.replace('Z', '+00:00'))
    except ValueError as exc:
        raise ContextConsumptionError('invalid_time_bucket') from exc
    if dt.tzinfo is None or dt.utcoffset() != timezone.utc.utcoffset(dt):
        raise ContextConsumptionError('utc_time_bucket_required')
    if dt.minute or dt.second or dt.microsecond:
        raise ContextConsumptionError('hourly_time_bucket_required')
    return dt


def _score(value: float, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value) or not 0 <= value <= 1:
        raise ContextConsumptionError(f'invalid_{field}')
    return float(value)


@dataclass(frozen=True)
class LocalPrediction:
    site_id: str
    recipient_agent: str
    event_id: str
    correlation_token: str
    time_bucket: str
    baseline_score: float
    true_label: int | None = None  # Only independent verified labels, if available


@dataclass(frozen=True)
class ContextDecision:
    site_id: str
    recipient_agent: str
    event_id: str
    baseline_score: float
    context_score: float
    baseline_alert: bool
    context_alert: bool
    matched_sources: tuple[str, ...]
    match_status: str


@dataclass(frozen=True)
class ConsumptionPolicy:
    threshold: float = 0.5
    context_weight: float = 0.25
    max_age_hours: int = 1
    # Only trusted, explicitly approved recipient/source/type tuples.
    allowed_edges: frozenset[tuple[str, str, str]] = frozenset()

    def __post_init__(self):
        _score(self.threshold, 'threshold')
        _score(self.context_weight, 'context_weight')
        if isinstance(self.max_age_hours, bool) or not isinstance(self.max_age_hours, int) or self.max_age_hours < 0:
            raise ContextConsumptionError('invalid_max_age_hours')
        if not isinstance(self.allowed_edges, frozenset):
            raise ContextConsumptionError('allowed_edges_must_be_frozenset')


class RecipientContextAdapter:
    """Exact-match, deny-by-default context-to-local-prediction adapter.

    Consumer-side safeguards complement (do not replace) producer-side routing.
    Uses a conservative monotonic max-based score fusion for experimentation;
    this rule cannot reduce an individual baseline score or false positives.
    """

    def __init__(self, policy: ConsumptionPolicy):
        self.policy = policy

    def decide(self, prediction: LocalPrediction, contexts: Iterable[ContextMessage]) -> ContextDecision:
        if not isinstance(prediction, LocalPrediction):
            raise ContextConsumptionError('invalid_local_prediction')
        if prediction.recipient_agent not in SPECIALISTS or not prediction.site_id or not prediction.event_id:
            raise ContextConsumptionError('invalid_prediction_identity')
        if not isinstance(prediction.correlation_token, str) or len(prediction.correlation_token) < 16:
            raise ContextConsumptionError('invalid_correlation_token')
        base = _score(prediction.baseline_score, 'baseline_score')
        if prediction.true_label is not None and (type(prediction.true_label) is not int or prediction.true_label not in (0, 1)):
            raise ContextConsumptionError('invalid_true_label')
        pred_dt = _hour(prediction.time_bucket)
        accepted: dict[tuple[str, str], ContextMessage] = {}
        for ctx in contexts:
            if not isinstance(ctx, ContextMessage):
                raise ContextConsumptionError('untrusted_context_type')
            if ctx.verified_ground_truth is not False:
                raise ContextConsumptionError('context_cannot_assert_ground_truth')
            # Contexts for other observations are not applicable, not leaked into this decision.
            if (ctx.site_id, ctx.recipient_agent, ctx.correlation_token) != (
                prediction.site_id, prediction.recipient_agent, prediction.correlation_token
            ):
                continue
            edge = (ctx.source_agent, ctx.recipient_agent, ctx.context_type)
            if edge not in self.policy.allowed_edges:
                raise ContextConsumptionError('unapproved_context_edge')
            age_hours = (pred_dt - _hour(ctx.time_bucket)).total_seconds() / 3600
            if age_hours < 0 or age_hours > self.policy.max_age_hours:
                continue
            if ctx.risk_score is None:
                continue
            _score(ctx.risk_score, 'context_risk_score')
            key = (ctx.source_agent, ctx.context_type)
            if key in accepted:
                if ctx != accepted[key]:
                    raise ContextConsumptionError('conflicting_duplicate_context')
                continue  # idempotent duplicate
            accepted[key] = ctx
        risk = max((float(c.risk_score) for c in accepted.values()), default=None)
        # Prototype context changes inference scoring only; no recipient model weights change.
        enhanced = base if risk is None else max(base, (1 - self.policy.context_weight) * base + self.policy.context_weight * risk)
        return ContextDecision(
            site_id=prediction.site_id,
            recipient_agent=prediction.recipient_agent,
            event_id=prediction.event_id,
            baseline_score=base,
            context_score=enhanced,
            baseline_alert=base >= self.policy.threshold,
            context_alert=enhanced >= self.policy.threshold,
            matched_sources=tuple(sorted({c.source_agent for c in accepted.values()})),
            match_status='matched' if accepted else 'no_matching_context',
        )


def evaluate_binary(decisions: Iterable[ContextDecision], labels: dict[str, int], *, use_context: bool) -> dict[str, float | int]:
    """Evaluate on independently verified labels only; strict one-decision-per-ID.

    The caller MUST ensure labels are independent verified outcomes, not model
    predictions or positive-unlabeled pseudo-negative labels.
    """
    rows = list(decisions)
    if not rows or len({d.event_id for d in rows}) != len(rows):
        raise ContextConsumptionError('empty_or_duplicate_evaluation_rows')
    if set(labels) != {d.event_id for d in rows}:
        raise ContextConsumptionError('labels_do_not_match_observations')
    tp = tn = fp = fn = 0
    for d in rows:
        y = labels[d.event_id]
        if type(y) is not int or y not in (0, 1):
            raise ContextConsumptionError('unverified_or_invalid_label')
        pred = d.context_alert if use_context else d.baseline_alert
        tp += int(pred and y == 1)
        tn += int(not pred and y == 0)
        fp += int(pred and y == 0)
        fn += int(not pred and y == 1)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {
        'n': len(rows), 'tp': tp, 'tn': tn, 'fp': fp, 'fn': fn,
        'precision': precision, 'recall': recall,
        'f1': 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        'fpr': fp / (fp + tn) if fp + tn else 0.0,
    }
