"""Read-only access to the archived MA-IDS evidence used by the demonstration.

Every number shown by the demo is computed here from a file in ``evaluation/``.
Each file is checked against its recorded SHA-256 digest before it is parsed:

* ``evaluation/SHA256SUMS`` covers the bundled release evidence;
* ``docs/FINAL_V16_EVIDENCE.md`` records the digest of the final V16 report,
  and that report records the digest of the prior integrated report.

Nothing in this module trains or executes a model. A digest mismatch raises
``EvidenceError`` so that the demo never displays altered numbers.

Three thesis result groups lack bundled source files (Table 4.2 non-RL comparator,
LANL shared scenario Table 4.6, and sequential simulator Table 4.13). They are exposed only
through ``THESIS_ONLY`` and are always labelled as not verifiable here.
"""
from __future__ import annotations

import hashlib
import json
import re
import statistics
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / "evaluation"
V16_DOC = ROOT / "docs" / "FINAL_V16_EVIDENCE.md"

AGENTS = {
    "traffic_monitor": "Traffic Monitor",
    "behavior_analyst": "Behaviour Analyst",
    "privilege_escalation": "Privilege Escalation",
    "file_integrity": "File Integrity",
    "lateral_movement": "Lateral Movement",
}
# Architecture specification (thesis Table 4.1, Chapter 3); not results.
SPEC = {
    "traffic_monitor": ("UNSW-NB15", "Network flows", "DQN", 192),
    "behavior_analyst": ("CERT r4.2", "User activity", "PPO", 8),
    "privilege_escalation": ("ADFA-LD", "System-call traces", "SAC", 384),
    "file_integrity": ("SILRAD", "Windows file and process events", "DQN", 35),
    "lateral_movement": ("LANL", "Authentication relationships", "GAT + actor-critic", 44),
}
ARM_LABELS = {
    "original_frozen_RL": "Original RL specialist",
    "isolated_two_feature_head": "Isolated head",
    "federated_two_feature_head": "FedAvg head",
    "isolated_matched_updates_head": "Matched isolated head",
    "personalized_fedavg_head": "Personalised FedAvg head",
    "centralized_joint_head": "Central joint head",
    "federated_site_noise_eps1": "Site noise, target ε = 1",
    "federated_site_noise_eps3": "Site noise, target ε = 3",
    "federated_site_noise_eps8": "Site noise, target ε = 8",
}

# Evidence classes, matching the thesis notation.
REPOSITORY = "Repository-verified [R]"
TRANSCRIBED = "Reported summary [S]"
SOFTWARE = "Software-flow evidence"
THESIS_ONLY_CLASS = "Thesis-reported; no source file in this repository"


class EvidenceError(RuntimeError):
    """Raised when an evidence file is missing or does not match its digest."""


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


@lru_cache(maxsize=1)
def expected_digests() -> dict[str, str]:
    """Map ``evaluation/``-relative path to the recorded SHA-256 digest."""
    table: dict[str, str] = {}
    for line in (EVAL / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        if line.strip():
            digest, rel = line.split(maxsplit=1)
            table[rel.strip()] = digest
    doc = V16_DOC.read_text(encoding="utf-8")
    final = re.search(r"Final local report.*?SHA-256: `([0-9a-f]{64})`", doc, re.S)
    prior = re.search(r"Prior integrated report SHA-256: `([0-9a-f]{64})`", doc)
    if not final or not prior:
        raise EvidenceError("V16 digests not found in docs/FINAL_V16_EVIDENCE.md")
    table["final_v16/end_to_end_report.json"] = final.group(1)
    table["final_v16/integrated_report.json"] = prior.group(1)
    return table


@lru_cache(maxsize=None)
def load(rel: str) -> dict:
    """Load ``evaluation/<rel>`` after verifying its recorded digest."""
    path = EVAL / rel
    expected = expected_digests().get(rel)
    if expected is None:
        raise EvidenceError(f"No recorded digest for {rel}")
    if not path.exists():
        raise EvidenceError(f"Missing evidence file {rel}")
    if sha256(path) != expected:
        raise EvidenceError(f"Digest mismatch for {rel}")
    return json.loads(path.read_text(encoding="utf-8"))


def integrity_report() -> list[dict]:
    """Verify every recorded evidence file; used by the Evidence page and tests."""
    rows = []
    for rel, expected in sorted(expected_digests().items()):
        path = EVAL / rel
        actual = sha256(path) if path.exists() else None
        status = None
        if path.suffix == ".json" and actual == expected:
            data = json.loads(path.read_text(encoding="utf-8"))
            status = data.get("status") or data.get("scientific_status") or data.get("schema")
        rows.append({"file": f"evaluation/{rel}", "recorded": expected, "actual": actual,
                     "verified": actual == expected, "declared_status": status})
    v16 = load("final_v16/end_to_end_report.json")
    prior_path = EVAL / "final_v16/integrated_report.json"
    prior_actual = sha256(prior_path) if prior_path.exists() else None
    rows.append({"file": "chain: end_to_end_report → integrated_report",
                 "recorded": v16["prior_report_sha256"],
                 "actual": prior_actual,
                 "verified": (v16["prior_report_sha256"] == prior_actual
                              == expected_digests()["final_v16/integrated_report.json"]
                              and v16.get("prior_five_arms_reproduced") is True),
                 "declared_status": "prior five arms reproduced"
                 if v16.get("prior_five_arms_reproduced") else "NOT reproduced"})
    return rows


def _mean_sd(values):
    values = [float(v) for v in values]
    return (statistics.mean(values), statistics.stdev(values) if len(values) > 1 else 0.0)


# ---------------------------------------------------------------- RQ1

def native_execution() -> dict:
    """Thesis Table 4.1: source-native execution counts (closure 002 summary)."""
    d = load("coordination/closure_002/REPORTED_SUMMARY.json")
    native = d["source_native"]
    return {"status": d["status"], "sampling": native["sampling"], "seed": native["sample_seed"],
            "records_per_model": native["records_per_model"],
            "decisions": native["total_decisions"], "alerts": native["total_alerts"],
            "alert_counts": native["alert_counts"],
            "shared_incident_verified": native["cross_dataset_shared_incident_verified"]}


def source_native_arms(arms=("original_frozen_RL", "isolated_two_feature_head",
                             "federated_two_feature_head", "centralized_joint_head")) -> list[dict]:
    """Per-source native metrics recomputed in the V16 run (thesis Table 4.2 arms)."""
    nm = load("final_v16/end_to_end_report.json")["native_metrics_reproduced"]
    rows = []
    for agent, by_arm in nm.items():
        for arm in arms:
            m = by_arm[arm]
            row = {"agent": agent, "arm": arm, "status": m["status"], "test_count": m["test_count"]}
            if m["status"] == "SOURCE_LABELED_BINARY":
                row.update(f1=m["f1"], precision=m["precision"], recall=m["recall"], fpr=m["fpr"],
                           tp=m["tp"], fp=m["fp"], fn=m["fn"], tn=m["tn"])
            else:
                row.update(known_positives=m["confirmed_positives"],
                           known_detected=m["confirmed_detected"],
                           coverage=m["confirmed_coverage"],
                           unlabelled_alert_fraction=m["unlabeled_alert_fraction_not_fpr"])
            rows.append(row)
    return rows


SPECIALIST_PAIRS = {
    "paired_traffic_monitor.json": ("traffic_monitor", "Original checkpoint", "Retrained checkpoint"),
    "paired_privilege_escalation.json": ("privilege_escalation", "Original checkpoint", "Retrained checkpoint"),
    "paired_file_integrity.json": ("file_integrity", "Original checkpoint", "Retrained checkpoint"),
    "paired_lateral_full.json": ("lateral_movement", "Original checkpoint", "Retrained checkpoint"),
    "paired_lateral_without_gat.json": ("lateral_movement", "Original checkpoint", "Ablation: without GAT"),
    "paired_lateral_without_temporal.json": ("lateral_movement", "Original checkpoint", "Ablation: without temporal features"),
}


def retrained_pairs() -> list[dict]:
    """Thesis Table 4.4 and lateral-movement ablations: same test events, two checkpoints."""
    rows = []
    for name, (agent, left, right) in SPECIALIST_PAIRS.items():
        d = load(f"specialists/{name}")
        for key, label in (("baseline", left), ("candidate", right)):
            m = d["metrics"][key]
            rows.append({"file": name, "agent": agent, "variant": label, "events": d["event_count"],
                         "status": d["scientific_status"], "tp": m["tp"], "fp": m["fp"],
                         "fn": m["fn"], "tn": m["tn"], "recall": m["recall"], "fpr": m["fpr"],
                         "precision": m["precision"], "f1": m["f1"],
                         "unlabelled_alert_fraction": m["unlabeled_alert_fraction_not_fpr"],
                         "limitations": d.get("limitations", [])})
    return rows


# ---------------------------------------------------------------- RQ1 / RQ3

def _dp_groups() -> dict[float, list[dict]]:
    groups: dict[float, list[dict]] = defaultdict(list)
    for run in load("federation/unsw_dp_sweep.json")["runs"]:
        groups[float(run["noise_multiplier"])].append(run)
    return dict(groups)


def central_vs_federated() -> dict:
    """Thesis Table 4.5: centralised DNN vs five-client FedAvg DQN, five seeds."""
    central = load("federation/unsw_centralized_dnn_report.json")
    zero = _dp_groups()[0.0]
    if sorted(r["seed"] for r in zero) != sorted(central["seeds"]):
        raise EvidenceError("Federated and centralised seeds do not match")
    metrics = ("f1", "recall", "false_positive_rate", "pr_auc")
    rows = []
    for m in metrics:
        c_mean, c_sd = _mean_sd(r["test"][m] for r in central["results"])
        if abs(c_mean - central["summary"][m]["mean"]) > 1e-9:
            raise EvidenceError("Central summary does not match its per-seed results")
        f_mean, f_sd = _mean_sd(r["test"][m] for r in zero)
        rows.append({"metric": m, "central_mean": c_mean, "central_sd": c_sd,
                     "federated_mean": f_mean, "federated_sd": f_sd})
    return {"rows": rows, "test_rows": central["test_rows"], "seeds": central["seeds"],
            "comparability": central["comparability"],
            "test_previously_inspected": central["test_previously_inspected"],
            "central_design": {k: central[k] for k in ("architecture", "epochs", "hidden",
                                                       "threshold_protocol", "train_rows",
                                                       "validation_rows")},
            "federated_design": {k: zero[0][k] for k in ("clients", "rounds", "local_steps",
                                                         "clip_norm", "secagg_shares",
                                                         "secagg_threshold")},
            "limitations": central.get("limitations", [])}


def noise_sweep() -> dict:
    """Thesis Table 4.10: update-noise sweep, mean ± SD over five seeds."""
    d = load("federation/unsw_dp_sweep.json")
    rows = []
    for sigma, runs in sorted(_dp_groups().items()):
        eps = {r["epsilon_upper_bound"] for r in runs}
        row = {"sigma": sigma, "runs": len(runs),
               "epsilon": None if eps == {None} else max(e for e in eps if e is not None)}
        for m in ("f1", "recall", "precision", "false_positive_rate", "pr_auc"):
            row[m], row[m + "_sd"] = _mean_sd(r["test"][m] for r in runs)
        rows.append(row)
    t = d["runs"][0]["test"]
    positives, n = t["tp"] + t["fn"], t["n"]
    ref = {"n": n, "positives": positives, "precision": positives / n,
           "f1": 2 * positives / (n + positives)}
    return {"rows": rows, "all_positive_reference": ref, "privacy_note": d["privacy_note"], "delta": d["runs"][0]["delta"],
            "accounting": d["runs"][0]["accounting"], "decision_rule": d["decision_rule"]}


def robustness() -> dict:
    """Thesis Table 4.11: one-round sign-flip corruption, FedAvg vs robust aggregators."""
    d = load("federation/robustness/report.json")
    groups: dict[tuple, list[float]] = defaultdict(list)
    for r in d["results"]:
        groups[(r["malicious_clients"], r["aggregator"])].append(r["test"]["f1"])
    rows = []
    for (clients, agg), values in sorted(groups.items()):
        mean, sd = _mean_sd(values)
        rows.append({"corrupted_sites": clients, "aggregator": agg, "runs": len(values),
                     "f1_mean": mean, "f1_sd": sd, "f1_worst": min(values)})
    return {"rows": rows, "attack": d["attack"], "attack_scale": d["attack_scale"],
            "scope": d["study_scope"], "limitations": d["limitations"]}


def joint_heads() -> dict:
    """V16: matched central / federated / site-noise heads on identical inputs."""
    d = load("final_v16/end_to_end_report.json")
    return {"native": d["binary_native_micro_summary"], "privacy": d["privacy_simulation"],
            "within_3pp": d["three_pp_descriptive_comparisons"], "scope": d["scope"],
            "paired": d["paired_analysis"]}


# ---------------------------------------------------------------- RQ2

def hunting() -> dict:
    """Thesis Tables 4.8-4.9: alert-triggered retrospective retrieval."""
    d = load("coordination/offline_hunting_report.json")
    return {"design": d["design"], "results": d["results"], "status": d["status"],
            "limitations": d.get("limitations", [])}


# ---------------------------------------------------------------- RQ4

def adaptation() -> dict:
    """Thesis Table 4.12: frozen vs delayed-label adaptive vs post-hoc anchored DQN."""
    d = load("adaptation/ait_lds_prequential_summary.json")
    cf = load("adaptation/ait_lds_counterfactual.json")["primary_reports"][0]
    anchored = {(r["label_column"], r["agent"], r["seed"]): r["anchored"] for r in cf["runs"]}
    rows = []
    for r in d["runs"]:
        key = (r["label_column"], r["agent"], r["seed"])
        rows.append({"label": r["label_column"], "view": r["agent"], "seed": r["seed"],
                     "windows": r["agent_available_scored_windows"],
                     "positives": r["positive_scored_windows"],
                     "frozen": r["frozen"], "adaptive": r["adaptive"],
                     "anchored": anchored.get(key)})
    return {"rows": rows, "delay": d["feedback_delay"], "learning_rate": d["learning_rate"],
            "status": d["status"], "unestablished": d.get("unestablished", []),
            "anchoring_hypothesis": cf["hypothesis"], "anchoring_protocol": cf["protocol"]}


# ---------------------------------------------------------------- RQ5

def voting() -> dict:
    """Thesis Table 4.15: four fixed decision-fusion rules, 200 scripted scenarios."""
    d = load("coordination/closure_002/REPORTED_SUMMARY.json")
    c = d["final_four_rule_closure"]
    return {"status": d["status"], "reported_status": c["reported_status"],
            "scenarios": c["synthetic_scenarios"], "policies": c["policies"],
            "limit": c["scientific_limit"]}


def cross_site() -> dict:
    """Thesis Section 4.8.5: five-segment cross-site acceptance fixture."""
    d = load("coordination/cross_site_demo.json")
    return {"checks": d["checks"], "passed": d["passed"], "off": d["collaboration_off"],
            "on": d["collaboration_on"], "deployment": d["deployment"],
            "evidence_class": d["evidence_class"], "excluded_claims": d["excluded_claims"],
            "routed": d["routed_context"]}


def association() -> dict:
    """Thesis Table 4.16 and V16: 350 constructed episodes, two linking rules, nine arms."""
    d = load("final_v16/end_to_end_report.json")
    return {arm: v["totals"] for arm, v in d["arms"].items()}


def optc() -> dict:
    """Thesis Table 4.17: OpTC semantic compatibility gate."""
    return load("coordination/closure_002/REPORTED_SUMMARY.json")["optc"]


# ---------------------------------------------------------------- Not in repository

THESIS_ONLY = {
    "non_rl_comparator": {
        "thesis_ref": "Thesis Table 4.2 (non-RL comparator column)",
        "note": "Non-RL comparator of the paired source-native evaluation. The comparator "
                "outputs are not bundled in this repository.",
        "rows": [
            {"Source": "UNSW-NB15", "Non-RL comparator": "F1 0.838; FPR 0.014"},
            {"Source": "CERT r4.2 (PU)", "Non-RL comparator": "5/157 known positives (3.2%)"},
            {"Source": "ADFA-LD", "Non-RL comparator": "F1 0.000; FPR 0.000"},
            {"Source": "SILRAD", "Non-RL comparator": "F1 0.325; FPR 0.041"},
            {"Source": "LANL (PU)", "Non-RL comparator": "38/48 known positives (79.2%)"},
        ],
    },
    "lanl_shared": {
        "thesis_ref": "Thesis Table 4.6",
        "note": "LANL shared scenario, six test incidents, 100 alerts/day validation budget, "
                "mean over seeds 0-4. The source report is not bundled in this repository.",
        "rows": [
            {"System": "Local only", "Incident recall": 0.233, "95% CI": "[0.033, 0.468]"},
            {"System": "Federated", "Incident recall": 0.133, "95% CI": "[0.000, 0.267]"},
            {"System": "Adaptive federated", "Incident recall": 0.067, "95% CI": "[0.000, 0.133]"},
            {"System": "Central Random Forest", "Incident recall": 0.667, "95% CI": "[0.333, 1.000]"},
        ],
    },
    "sequential": {
        "thesis_ref": "Thesis Table 4.13",
        "note": "Action-dependent sequential defence simulators V1-V4. The source reports "
                "are not bundled in this repository.",
        "rows": [
            {"Study": "V1", "Recorded result": "Functional mechanism checks passed"},
            {"Study": "V2", "Recorded result": "Reward 1.5918; 0 breaches; 0.176 false isolations per episode"},
            {"Study": "V3, γ = 0.95", "Recorded result": "Reward −15.4553; breach rate 0.8893"},
            {"Study": "V4 monitor", "Recorded result": "Objective −18.6400; breach rate 0.9320"},
            {"Study": "V4 investigate", "Recorded result": "Objective −18.7469; breach rate 0.8920"},
            {"Study": "V4 isolation-aware", "Recorded result": "Objective −16.2334; breach rate 0.5693"},
        ],
    },
}
