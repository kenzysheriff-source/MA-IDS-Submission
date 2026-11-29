"""Conservative, deterministic segment-aware incident triage.

A score is NOT a probability. Triage must never promote unrelated
benchmark records into one incident, or mark missing segments benign.
This module is an operations policy prototype, not trained RL.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Iterable

SEGMENTS={
    "traffic_monitor":"perimeter_ingress",
    "behavior_analyst":"dmz_application",
    "privilege_escalation":"endpoint_kernel",
    "file_integrity":"host_storage",
    "lateral_movement":"core_auth_mesh",
}

@dataclass(frozen=True)
class SegmentEvidence:
    agent: str
    site_id: str
    incident_id: str
    decision: int
    source_verified: bool
    original_specialist_scored: bool
    independent_incident_link_verified: bool

def triage(items: Iterable[SegmentEvidence],*,site_id:str,incident_id:str) -> dict:
    rows=tuple(items)
    if not site_id or not incident_id:raise ValueError("Trusted site and incident identity required")
    if not rows:raise ValueError("At least one real source observation required")
    seen=set()
    for r in rows:
        if not isinstance(r,SegmentEvidence) or r.agent not in SEGMENTS:
            raise ValueError("Unknown specialist evidence")
        if (r.site_id,r.incident_id)!=(site_id,incident_id):
            raise ValueError("Cross-site or unrelated incident evidence rejected")
        if r.agent in seen:raise ValueError("Repeated specialist on one incident")
        seen.add(r.agent)
        if type(r.decision) is not int or r.decision not in (0,1):
            raise ValueError("Only actual binary source decisions can be triaged")
        if any(type(b) is not bool for b in (
            r.source_verified,r.original_specialist_scored,
            r.independent_incident_link_verified)):
            raise ValueError("Evidence attestation flags must be explicit booleans")
    trusted=[r for r in rows if r.source_verified and r.original_specialist_scored
             and r.independent_incident_link_verified]
    positives=[r for r in trusted if r.decision==1]
    absent=[a for a in SEGMENTS if a not in seen]
    rejected=[r.agent for r in rows if r not in trusted]
    # No independent incident proof => NO cross-segment priority finding.
    if not trusted:
        priority="UNVERIFIED_ANALYST_REVIEW"
        correlated=False
    elif len(positives)>=3:
        priority="HIGH";correlated=True
    elif len(positives)==2:
        priority="MEDIUM";correlated=True
    elif len(positives)==1:
        priority="SINGLE_SPECIALIST_REVIEW";correlated=False
    else:
        priority="NO_VERIFIED_POSITIVE";correlated=False
    return {
      "site_id":site_id,"incident_id":incident_id,
      "priority":priority,
      "verified_positive_specialists":[r.agent for r in positives],
      "verified_positive_segments":[SEGMENTS[r.agent] for r in positives],
      "observed_segments":[SEGMENTS[r.agent] for r in rows],
      "absent_segments":[SEGMENTS[a] for a in absent],
      "excluded_unverified_specialists":rejected,
      "multi_segment_correlation_supported":correlated,
      "confidence_is_not_a_calibrated_probability":True,
      "analyst_review_required":True,
      "recipient_model_reassessment_performed":False,
      "auto_block_action_authorized":False,
    }
