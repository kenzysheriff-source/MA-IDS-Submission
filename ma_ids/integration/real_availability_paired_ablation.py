"""Paired availability-aware experiment on saved, real DQN/PPO inference.

Uses the same independently labelled UNSW test observations for all policy
and availability scenarios. Other specialist datasets are never row-joined.
This is an offline decision/dropout experiment, not live communication or FL.
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path
import hashlib
import json

SPECIALISTS = ("traffic_monitor", "behavior_analyst")
ALL_SPECIALISTS = SPECIALISTS + ("privilege_escalation", "file_integrity", "lateral_movement")
POLICIES = {"both_alert", "any_alert", "traffic_only", "behavior_only", "majority_tie_abstain"}
SCENARIOS = (
    ("both_available", SPECIALISTS),
    ("behavior_unavailable", ("traffic_monitor",)),
    ("traffic_unavailable", ("behavior_analyst",)),
    ("both_unavailable", ()),
)


def _sha256(path):
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def _decision(policy, traffic, behavior):
    if policy == "traffic_only": return traffic
    if policy == "behavior_only": return behavior
    if policy == "any_alert": return int(bool(traffic or behavior))
    if policy == "both_alert": return int(bool(traffic and behavior))
    if policy == "majority_tie_abstain": return traffic if traffic == behavior else None
    raise ValueError("Unknown validation-selected decision policy")


def _metrics(truth, votes):
    if len(truth) != len(votes): raise ValueError("Mismatched labels and votes")
    counts = Counter((y, v) for y, v in zip(truth, votes) if v is not None)
    tp, fp, fn, tn = (counts[(1, 1)], counts[(0, 1)], counts[(1, 0)], counts[(0, 0)])
    evaluated = tp + fp + fn + tn
    ratio = lambda numerator, denominator: numerator / denominator if denominator else None
    return {
        "n": len(truth), "evaluated": evaluated, "abstained": len(truth)-evaluated,
        "coverage": ratio(evaluated, len(truth)),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": ratio(tp, tp+fp), "recall": ratio(tp, tp+fn),
        "f1": ratio(2*tp, 2*tp+fp+fn), "fpr": ratio(fp, fp+tn),
    }


def _load_original_run(run_dir):
    folder = Path(run_dir)
    report_path = folder / "report.json"
    decisions_path = folder / "heldout_decisions.jsonl"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if report.get("schema") != "maids_coordinator_ablation_v1":
        raise ValueError("Wrong original native coordinator experiment")
    policy = report.get("selected_policy")
    if policy not in POLICIES: raise ValueError("No valid validation-selected policy")
    provenance = report.get("provenance", {})
    if any(not isinstance(provenance.get(a), dict) or
           not isinstance(provenance[a].get("sha256"), str) or
           len(provenance[a]["sha256"]) != 64 for a in SPECIALISTS):
        raise ValueError("Original model checkpoint provenance missing")
    records, seen = [], set()
    with decisions_path.open(encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            if not line.strip(): continue
            row = json.loads(line)
            identifier = row.get("incident_id")
            if (not isinstance(identifier, str) or not identifier.startswith("UNSW_OFFICIAL_TEST_")
                    or identifier in seen):
                raise ValueError(f"Invalid or duplicate official test observation: {lineno}")
            seen.add(identifier)
            label = row.get("verified_benchmark_label")
            if type(label) is not int or label not in (0, 1):
                raise ValueError("Binary original benchmark label required")
            if row.get("ground_truth_excluded_from_predictions") is not True:
                raise ValueError("Potential label leakage")
            states = row.get("agents")
            if not isinstance(states, dict): raise ValueError("Missing agent availability")
            decisions = {}
            for agent in SPECIALISTS:
                state = states.get(agent)
                if not isinstance(state, dict) or state.get("status") != "ACTIVE":
                    raise ValueError(f"Missing original native {agent} output")
                v = state.get("decision")
                if type(v) is not int or v not in (0, 1):
                    raise ValueError("Nonbinary original model output")
                decisions[agent] = v
            for agent in ALL_SPECIALISTS[2:]:
                state = states.get(agent)
                if not isinstance(state, dict) or state.get("status") != "NO_SOURCE" or state.get("decision") is not None:
                    raise ValueError(f"Non-UNSW specialist {agent} improperly contributes")
            records.append((label, decisions))
    if not records or report.get("test_sample_count") != len(records):
        raise ValueError("Test count differs from original experiment report")
    counts = _metrics([r[0] for r in records], [r[1]["traffic_monitor"] for r in records])
    original_traffic = report.get("heldout_test", {}).get("traffic_only")
    if not isinstance(original_traffic, dict) or any(
        original_traffic.get(field) != counts[field] for field in ("tp", "fp", "fn", "tn", "evaluated")
    ):
        raise ValueError("Original test predictions disagree with recorded baseline")
    return records, report, {
        "original_report_sha256": _sha256(report_path),
        "original_heldout_decisions_sha256": _sha256(decisions_path),
        "original_checkpoint_sha256": {a: provenance[a]["sha256"] for a in SPECIALISTS},
    }


def evaluate_availability(records, selected_policy):
    if selected_policy not in POLICIES:
        raise ValueError("Unknown validation-selected policy")
    if not records: raise ValueError("No original labelled observations")
    labels = [label for label, _ in records]
    scenarios = []
    for name, enabled in SCENARIOS:
        active = set(enabled)
        on, off, behavior_off = [], [], []
        for label, predictions in records:
            if any(type(predictions.get(a)) is not int or predictions[a] not in (0,1) for a in SPECIALISTS):
                raise ValueError("Invalid original checkpoint predictions")
            available = {a: predictions[a] for a in active}
            off.append(available.get("traffic_monitor"))
            behavior_off.append(available.get("behavior_analyst"))
            if len(available) == 2:
                on.append(_decision(selected_policy, available["traffic_monitor"], available["behavior_analyst"]))
            elif len(available) == 1:
                on.append(next(iter(available.values())))  # Genuine standalone fallback, not collaboration
            else:
                on.append(None)
        paired = [(y, a, b) for y, a, b in zip(labels, on, off) if a is not None and b is not None]
        # Compare on precisely the same observations: no coverage-biased F1 delta.
        shared_y = [x[0] for x in paired]
        paired_on = _metrics(shared_y, [x[1] for x in paired])
        paired_off = _metrics(shared_y, [x[2] for x in paired])
        scenarios.append({
            "scenario": name,
            "available_agents": list(enabled),
            "no_source_agents": list(ALL_SPECIALISTS[2:]),
            "collaboration_on_policy": selected_policy if len(active) == 2 else "standalone_fallback" if active else "abstain",
            "collaboration_on": _metrics(labels, on),
            "collaboration_off_traffic_only": _metrics(labels, off),
            "collaboration_off_behavior_only": _metrics(labels, behavior_off),
            "paired_on_vs_traffic_off": {
                "same_evaluated_cohort": True,
                "common_decided_observations": len(paired),
                "on": paired_on, "off": paired_off,
                "f1_difference": paired_on["f1"] - paired_off["f1"]
                    if paired_on["f1"] is not None and paired_off["f1"] is not None else None,
                "fpr_difference": paired_on["fpr"] - paired_off["fpr"]
                    if paired_on["fpr"] is not None and paired_off["fpr"] is not None else None,
            },
            "is_multiagent": len(active) == 2,
        })
    return {
        "schema": "maids_real_availability_paired_ablation_v1",
        "observations": len(records),
        "original_validation_selected_policy": selected_policy,
        "scenarios": scenarios,
        "experiment_type": "offline_original_inference_decision_and_availability_mask_ablation",
        "native_models_reexecuted": False,
        "genuine_five_agent_incidents": 0,
        "reused_test_set_exploratory": True,
        "limitations": [
            "Real saved original DQN/PPO checkpoint decisions, not newly executed checkpoints.",
            "Only the two genuine UNSW-aligned specialists can collaborate; three unrelated telemetry specialists are NO_SOURCE.",
            "OFF = Traffic DQN alone; ON uses validation-selected DQN/PPO rule when both exist and genuine standalone fallback otherwise.",
            "ON and OFF use identical observations for paired deltas; both-unavailable results are undefined rather than benign.",
            "Availability is a controlled masking experiment, not observed real agent/service failure.",
            "This is a decision-fusion ablation, not causal proof of messaging, federated learning, RL adaptation or cross-source coordination.",
            "The official UNSW test set was examined in earlier work and is exploratory, not an untouched confirmatory cohort.",
        ],
    }


def run_experiment(run_dir):
    records, report, provenance = _load_original_run(run_dir)
    result = evaluate_availability(records, report["selected_policy"])
    result["original_experiment"] = str(run_dir)
    result["provenance"] = provenance
    result["original_joint_success"] = report.get("confidence_aware_experiment", {}).get("prespecified_joint_success")
    return result
