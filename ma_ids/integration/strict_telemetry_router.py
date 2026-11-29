"""Strict telemetry routing for frozen MA-IDS specialists.

Receives only source-observed, source-identified telemetry. A registered
contract binds each agent to an exact frozen checkpoint and training-time
encoder. No missing-feature filling, aliases, label-driven engineering,
numeric padding, or substitute inference is permitted.

This is an in-process routing/orchestration layer. The separate incident
coordinator still requires independently established incident membership.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256
from typing import Callable, Mapping, Sequence
from collections import defaultdict
import json
import math

from ma_ids.integration.evidence import AgentEvidence
from ma_ids.integration.incident_coordinator import IncidentDefinition
from ma_ids.integration.availability_aware_collaboration import (
    AGENTS, collaborate,
)


def digest_json(value: object) -> str:
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                             allow_nan=False).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class SourceEvent:
    dataset_id: str
    event_id: str
    site_id: str
    telemetry_type: str
    observed_fields: Mapping[str, object]
    timestamp_utc: str | None = None
    source_file_sha256: str | None = None

    def __post_init__(self):
        for attr in ("dataset_id", "event_id", "site_id", "telemetry_type"):
            if not isinstance(getattr(self, attr), str) or not getattr(self, attr):
                raise ValueError("Missing event provenance: " + attr)
        if not isinstance(self.observed_fields, Mapping):
            raise ValueError("Source event requires an observed field mapping")
        if any(not isinstance(k, str) or not k for k in self.observed_fields):
            raise ValueError("Invalid source field name")
        # Never accept inferences or labels as observations.
        forbidden = {"label", "ground_truth", "attack_label", "is_attack",
                     "attack_stage", "incident_id", "model_prediction"}
        if forbidden.intersection(self.observed_fields):
            raise ValueError("Source observations contain ground-truth/inference fields")
        if self.source_file_sha256 is not None and (
            len(self.source_file_sha256) != 64 or
            any(ch not in "0123456789abcdef" for ch in self.source_file_sha256.lower())
        ):
            raise ValueError("Invalid source digest")


@dataclass(frozen=True)
class NativeContract:
    agent: str
    source_telemetry_types: frozenset[str]
    checkpoint_sha256: str
    encoder_sha256: str
    required_observed_fields: tuple[str, ...]
    native_feature_names: tuple[str, ...]
    verified_source_semantics: bool
    verification_reference: str
    # True only if original training-time code/parameters have been independently
    # checked to reconstruct identical semantics from this telemetry source.
    verification_sha256: str

    def __post_init__(self):
        if self.agent not in AGENTS or not self.source_telemetry_types:
            raise ValueError("Unknown agent or no eligible telemetry type")
        if not self.required_observed_fields or not self.native_feature_names:
            raise ValueError("Empty native feature contract")
        if (len(set(self.required_observed_fields)) != len(self.required_observed_fields)
                or len(set(self.native_feature_names)) != len(self.native_feature_names)):
            raise ValueError("Duplicate feature names")
        if self.verified_source_semantics and (
            not self.verification_reference or
            not all(len(x) == 64 and all(c in "0123456789abcdef"
                                       for c in x.lower())
                    for x in (self.checkpoint_sha256, self.encoder_sha256,
                              self.verification_sha256))
        ):
            raise ValueError("Verified contract missing source hashes/proof")


@dataclass(frozen=True)
class FrozenBinding:
    contract: NativeContract
    # Installed programmatically from verified original training-time code.
    encoder: Callable[[Mapping[str, object]], Mapping[str, object]]
    # The callable must load/execute the original frozen checkpoint; no fitting.
    predict: Callable[[tuple[object, ...]], int]
    # Recorded by caller after checking exact loaded checkpoint/encoder bytes.
    loaded_checkpoint_sha256: str
    loaded_encoder_sha256: str


@dataclass(frozen=True)
class RouteReceipt:
    event_id: str
    dataset_id: str
    agent: str
    status: str
    reason: str
    source_sha256: str
    native_feature_sha256: str | None = None
    checkpoint_sha256: str | None = None
    decision: int | None = None


class StrictTelemetryRouter:
    def __init__(self, bindings: Sequence[FrozenBinding]):
        self.bindings = {}
        for b in bindings:
            a = b.contract.agent
            if a in self.bindings:
                raise ValueError("Duplicate agent binding " + a)
            self.bindings[a] = b

    def route(self, events: Sequence[SourceEvent], *,
              active_agents: Sequence[str] = AGENTS):
        active = tuple(active_agents)
        if not active or len(active) != len(set(active)) or any(a not in AGENTS for a in active):
            raise ValueError("Invalid active agent set")
        receipts: list[RouteReceipt] = []
        evidence: list[AgentEvidence] = []
        seen = set()
        for event in events:
            identity = (event.dataset_id, event.site_id, event.event_id)
            if identity in seen:
                raise ValueError("Duplicate source event identity " + str(identity))
            seen.add(identity)
            source_hash = digest_json(dict(event.observed_fields))
            for agent in active:
                binding = self.bindings.get(agent)
                if binding is None:
                    receipts.append(RouteReceipt(event.event_id, event.dataset_id, agent,
                                                 "ABSTAIN", "NO_VERIFIED_NATIVE_BINDING",
                                                 source_hash))
                    continue
                c = binding.contract
                if event.telemetry_type not in c.source_telemetry_types:
                    receipts.append(RouteReceipt(event.event_id, event.dataset_id, agent,
                                                 "ABSTAIN", "TELEMETRY_TYPE_NOT_APPLICABLE",
                                                 source_hash))
                    continue
                if not c.verified_source_semantics:
                    receipts.append(RouteReceipt(event.event_id, event.dataset_id, agent,
                                                 "ABSTAIN", "NATIVE_SEMANTICS_NOT_VERIFIED",
                                                 source_hash))
                    continue
                if (binding.loaded_checkpoint_sha256 != c.checkpoint_sha256 or
                        binding.loaded_encoder_sha256 != c.encoder_sha256):
                    raise ValueError("Original checkpoint/encoder hash mismatch: " + agent)
                absent = [key for key in c.required_observed_fields
                          if key not in event.observed_fields or
                          event.observed_fields[key] is None]
                if absent:
                    receipts.append(RouteReceipt(event.event_id, event.dataset_id, agent,
                                                 "ABSTAIN", "MISSING_REQUIRED_SOURCE_FIELDS:" + ",".join(absent),
                                                 source_hash))
                    continue
                # Encode exactly with the verified native encoder. No fallback
                # coercion, post-hoc imputation or default values are allowed.
                native = binding.encoder({key: event.observed_fields[key]
                                          for key in c.required_observed_fields})
                if not isinstance(native, Mapping) or set(native) != set(c.native_feature_names):
                    raise ValueError("Native encoder did not return exact feature contract: " + agent)
                ordered = tuple(native[name] for name in c.native_feature_names)
                if any(value is None or
                       (isinstance(value, float) and not math.isfinite(value))
                       for value in ordered):
                    raise ValueError("Native encoder generated missing/non-finite features: " + agent)
                before = digest_json(dict(event.observed_fields))
                result = binding.predict(ordered)
                if before != digest_json(dict(event.observed_fields)):
                    raise ValueError("Predictor modified immutable source observations")
                if type(result) is not int or result not in (0, 1):
                    raise ValueError("Frozen agent returned a non-binary decision: " + agent)
                receipts.append(RouteReceipt(event.event_id, event.dataset_id, agent,
                                             "SCORED", "ORIGINAL_FROZEN_CHECKPOINT",
                                             source_hash, digest_json(ordered),
                                             c.checkpoint_sha256, result))
                evidence.append(AgentEvidence(event.dataset_id, event.event_id,
                                               agent, result))
        return receipts, evidence

    def correlate(self, definitions: list[IncidentDefinition],
                  events: Sequence[SourceEvent], *,
                  active_agents: Sequence[str] = AGENTS,
                  policy: str = "majority",
                  incident_proof_validator: Callable[[IncidentDefinition], bool] | None = None):
        """Only externally proof-validated incident links are eligible.

        The proof validator must independently authenticate membership from
        source records/attestations, not event proximity or model predictions.
        """
        if any(inc.provenance != "verified_shared_scenario" for inc in definitions):
            raise ValueError("Incident linkage needs independently verified shared-scenario provenance")
        if incident_proof_validator is None and definitions:
            raise ValueError("Independent incident proof validator required")
        if any(incident_proof_validator(inc) is not True for inc in definitions):
            raise ValueError("Incident membership provenance failed independent proof validation")
        receipts, evidence = self.route(events, active_agents=active_agents)
        decisions = collaborate(definitions, evidence, required_agents=AGENTS, policy=policy)
        return receipts, evidence, decisions
