"""Matched incident-level evaluation for availability-aware original RL collaboration.

Inputs must be source-linked original RL evidence and independently labeled
incidents, validated upstream. Missing agents abstain. OFF and ON are measured
on the *same* incidents, with an OFF lead fixed BEFORE test inspection.
No checkpoints, predictions, timestamps, labels or links are synthesized.
"""
from __future__ import annotations

from ma_ids.integration.availability_aware_collaboration import AGENTS, collaborate


def metrics(y, predictions):
    tp = sum(label == 1 and pred == 1 for label, pred in zip(y, predictions))
    fp = sum(label == 0 and pred == 1 for label, pred in zip(y, predictions))
    tn = sum(label == 0 and pred == 0 for label, pred in zip(y, predictions))
    fn = sum(label == 1 and pred == 0 for label, pred in zip(y, predictions))
    precision = tp / (tp + fp) if tp + fp else 0.
    recall = tp / (tp + fn) if tp + fn else 0.
    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn,
            "precision": precision, "recall": recall,
            "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.,
            "fpr": fp / (fp + tn) if fp + tn else None}


def evaluate(definitions, evidence, labels, lead_agents, *,
             required_agents=AGENTS, policy="majority", min_collaborators=2):
    """Compare predeclared single-specialist OFF vs fused ON on a paired subset.

    Independent labels and OFF lead maps use (site_id, incident_id) keys.
    Ties, missing leads, and one-specialist cases are excluded, *not* coded 0.
    These paired, selected-subset metrics are not population performance.
    """
    if type(min_collaborators) is not int or not 2 <= min_collaborators <= len(required_agents):
        raise ValueError("min_collaborators must be 2..number of specialists")
    outcomes = collaborate(definitions, evidence, required_agents=required_agents, policy=policy)
    keys = {(d.site_id, d.incident_id) for d in outcomes}
    if set(labels) != keys or set(lead_agents) != keys:
        raise ValueError("Independent truth and predeclared OFF lead must cover exactly all incidents")
    for key, label in labels.items():
        if type(label) is not int or label not in (0, 1):
            raise ValueError("Independent incident truth must be binary 0/1")
        if lead_agents[key] not in required_agents:
            raise ValueError("OFF lead must name one configured specialist")
    lookup = {(e.dataset_id, e.event_id, e.agent): e for e in evidence}
    included, excluded = [], []
    for incident, on in zip(definitions, outcomes):
        key = (incident.site_id, incident.incident_id)
        lead = lead_agents[key]
        votes = []
        for member in incident.members:
            if member.agent == lead:
                scored = lookup.get((member.dataset_id, member.event_id, member.agent))
                if scored is not None:
                    votes.append(scored.decision)
        reason = None
        if len(on.available_agents) < min_collaborators:
            reason = "fewer_than_minimum_genuine_collaborators"
        elif on.decision is None:
            reason = "on_abstained_or_tied"
        elif not votes:
            reason = "off_lead_unavailable"
        if reason:
            excluded.append({"site_id": key[0], "incident_id": key[1], "reason": reason,
                             "on_status": on.status, "available_agents": list(on.available_agents)})
        else:
            included.append({
                "site_id": key[0], "incident_id": key[1], "truth": labels[key],
                "off": int(any(votes)), "on": on.decision, "off_lead": lead,
                "available_agents": list(on.available_agents), "coverage": on.coverage})
    y = [row["truth"] for row in included]
    off_metrics = metrics(y, [row["off"] for row in included]) if included else None
    on_metrics = metrics(y, [row["on"] for row in included]) if included else None
    delta = ({k: on_metrics[k] - off_metrics[k] for k in ("precision", "recall", "f1", "fpr")
              if on_metrics[k] is not None and off_metrics[k] is not None}
             if included else None)
    return {
        "schema": "maids_matched_native_availability_on_off_v1",
        "interpretation": "Frozen specialist decision fusion, not communication-causal efficacy",
        "policy": policy, "min_collaborators": min_collaborators,
        "total_verified_incidents": len(outcomes), "paired_incidents": len(included),
        "paired_fraction": len(included) / len(outcomes) if outcomes else None,
        "paired_attack_incidents": sum(y), "paired_benign_incidents": len(y) - sum(y),
        "on": on_metrics, "off": off_metrics, "on_minus_off": delta,
        "included_incidents": included, "excluded_incidents": excluded,
        "limitations": [
            "Labels and predeclared OFF lead must be independently verified and fixed before test.",
            "Paired metrics condition on both arms deciding; disclose coverage/selection bias.",
            "At least two real checkpoint-compatible same-scenario specialists required.",
            "No actual inter-agent messages, FL or communication latency measured.",
            "Checkpoint-domain compatibility is not established by this evaluator alone.",
        ],
    }
