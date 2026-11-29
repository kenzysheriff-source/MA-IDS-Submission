#!/usr/bin/env python3
"""Final evidence consolidation for MA-IDS source-native synthetic scenarios.

Reads *saved* seed_*_scenarios.json and seed_*_report.json from the original
five frozen-model simulation, plus the matched token-ambiguity ablation.
Does not synthesize model predictions, modify incident labels, retrain models,
or tune correlation rules using observed test outcomes.

Usage:
python scripts/finalize_maids_multistage_experiment_v1.py \
 --native results/synthetic_multistage_native_v2 \
 --correlation results/synthetic_multistage_correlation_ablation_v1/summary.json \
 --output results/synthetic_multistage_final_v1
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ratio(n, d):
    return n / d if d else None


def summarize(native: Path, correlation: Path):
    files = sorted(native.glob("seed_*_scenarios.json"))
    if not files:
        raise FileNotFoundError(f"No native scenario files: {native}")
    corr = json.loads(correlation.read_text(encoding="utf-8"))
    if corr.get("schema") != "maids_token_ambiguity_correlation_ablation_v1":
        raise ValueError("wrong_correlation_schema")
    by_corr_seed = {str(x["seed"]): x for x in corr["seed_reports"]}
    by_agent = defaultdict(lambda: {"positive_stages": 0, "recognized_stages": 0,
                                     "verified_benign_stages": 0, "benign_alerts": 0,
                                     "unknown_unlabeled_stages": 0, "unknown_alerts": 0})
    by_scenario = defaultdict(lambda: {"cases": 0, "positive_stages": 0,
                                        "recognized_stages": 0, "first_alert_cases": 0,
                                        "any_alert_cases": 0, "benign_alerts": 0,
                                        "token_hunt_hits": 0, "recency_hits": 0,
                                        "token_hunt_false_links": 0})
    corr_totals = defaultdict(lambda: defaultdict(lambda: {"baseline_links": 0,
        "baseline_correct": 0, "baseline_incorrect": 0,
        "candidate_links": 0, "candidate_correct": 0,
        "candidate_incorrect": 0, "abstained_correct": 0,
        "abstained_incorrect": 0, "original_alerts": 0}))
    per_seed = []
    hashes = {}
    all_stage_alerts = 0
    for path in files:
        seed = path.name.removeprefix("seed_").removesuffix("_scenarios.json")
        report_file = native / f"seed_{seed}_report.json"
        if not report_file.is_file():
            raise FileNotFoundError(report_file)
        if seed not in by_corr_seed:
            raise ValueError(f"missing_correlation_seed:{seed}")
        cases = json.loads(path.read_text(encoding="utf-8"))
        report = json.loads(report_file.read_text(encoding="utf-8"))
        if report["mode"] != "verified_original_frozen_native_scores_validation_recalibrated":
            raise ValueError("wrong_native_model_mode")
        if int(seed) != report["seed"] or len(cases) != len(report["cases"]):
            raise ValueError("seed_or_case_count_mismatch")
        hashes[path.name] = sha(path)
        hashes[report_file.name] = sha(report_file)
        count_alerts = 0
        for c, saved in zip(cases, report["cases"]):
            if c["incident_id"] != saved["incident_id"] or c["kind"] != saved["kind"]:
                raise ValueError("case_order_or_identity_mismatch")
            group = by_scenario[c["kind"]]
            group["cases"] += 1
            group["token_hunt_hits"] += saved["token_hunt_true_synthetic_stages_at_budget5"]
            group["recency_hits"] += saved["recency_true_synthetic_stages_at_budget5"]
            group["token_hunt_false_links"] += saved["token_hunt_false_links_at_budget5"]
            if saved["first_alert_after_simulated_onset_s"] is not None:
                group["first_alert_cases"] += 1
            if any(r["decision"] == 1 for r in c["records"]):
                group["any_alert_cases"] += 1
            for r in c["records"]:
                agent = by_agent[r["agent"]]
                y, p = r["source_label"], r["decision"]
                if type(p) is not int or p not in (0, 1):
                    raise ValueError("invalid_native_decision")
                if y == 1 and type(y) is int:
                    agent["positive_stages"] += 1
                    agent["recognized_stages"] += p
                    group["positive_stages"] += 1
                    group["recognized_stages"] += p
                elif y == 0 and type(y) is int:
                    if r["agent"] in ("behavior_analyst", "lateral_movement"):
                        raise ValueError("PU_benign_label_not_allowed")
                    agent["verified_benign_stages"] += 1
                    agent["benign_alerts"] += p
                    group["benign_alerts"] += p
                elif y is None:
                    agent["unknown_unlabeled_stages"] += 1
                    agent["unknown_alerts"] += p
                else:
                    raise ValueError("invalid_source_label")
                count_alerts += p
        if count_alerts != report["totals"]["positive_specialist_alerts_on"]:
            raise ValueError(f"alert_count_mismatch:{seed}")
        if report["totals"]["positive_specialist_alerts_on"] != report["totals"]["positive_specialist_alerts_off"]:
            raise ValueError(f"original_alerts_not_preserved:{seed}")
        all_stage_alerts += count_alerts
        for entry in by_corr_seed[seed]["window_comparisons"]:
            w = str(entry["window_seconds"])
            dest = corr_totals[w]["pooled"]
            baseline, candidate = entry["baseline"], entry["ambiguity_aware"]
            for label, source in (("baseline", baseline), ("candidate", candidate)):
                dest[label + "_links"] += source["links"]
                dest[label + "_correct"] += source["correct"]
                dest[label + "_incorrect"] += source["incorrect"]
            dest["abstained_correct"] += entry["abstained_correct"]
            dest["abstained_incorrect"] += entry["abstained_incorrect"]
            dest["original_alerts"] += entry["positive_specialist_alerts_before"]
            if entry["positive_specialist_alerts_after"] != count_alerts:
                raise ValueError(f"ablation_alert_count_mismatch:{seed}")
        per_seed.append({"seed": int(seed), "scenarios": len(cases), "alerts": count_alerts})
    if len(by_corr_seed) != len(files):
        raise ValueError("correlation_seed_set_mismatch")
    agent_output = {}
    for agent, x in sorted(by_agent.items()):
        agent_output[agent] = {
            **x,
            "positive_stage_recognition_fraction":
                ratio(x["recognized_stages"], x["positive_stages"]),
            "verified_benign_false_alert_fraction":
                ratio(x["benign_alerts"], x["verified_benign_stages"]),
            "unknown_background_alert_fraction_not_fpr":
                ratio(x["unknown_alerts"], x["unknown_unlabeled_stages"]),
        }
    scenario_output = {}
    for kind, x in sorted(by_scenario.items()):
        scenario_output[kind] = {
            **x,
            "positive_stage_recognition_fraction":
                ratio(x["recognized_stages"], x["positive_stages"]),
            "scenarios_with_any_alert_fraction": ratio(x["any_alert_cases"], x["cases"]),
            "retrospective_hunt_added_hits_over_recency":
                x["token_hunt_hits"] - x["recency_hits"],
        }
    correlations = {}
    for window, groups in sorted(corr_totals.items(), key=lambda x: int(x[0])):
        x = groups["pooled"]
        btp, ctp = x["baseline_correct"], x["candidate_correct"]
        correlations[window] = {
            **x,
            "baseline_precision": ratio(btp, x["baseline_links"]),
            "ambiguity_aware_precision": ratio(ctp, x["candidate_links"]),
            "ambiguity_aware_recall_of_original_correct_links": ratio(ctp, btp),
            "precision_difference": (
                x["candidate_correct"] / x["candidate_links"]
                - x["baseline_correct"] / x["baseline_links"]
                if x["candidate_links"] and x["baseline_links"] else None
            ),
            "alerts_preserved": x["original_alerts"],
        }
    return {
        "schema": "maids_multistage_final_integrated_evidence_v1",
        "evidence_mode": "verified_original_frozen_native_scores",
        "seeds": [x["seed"] for x in per_seed],
        "scenario_count": sum(x["scenarios"] for x in per_seed),
        "original_positive_alerts": all_stage_alerts,
        "by_agent": agent_output,
        "by_scenario": scenario_output,
        "correlation_windows": correlations,
        "source_sha256": hashes,
        "ablation_sha256": sha(correlation),
        "analysis_constraints": {
            "original_alert_decisions_changed": False,
            "retrained_models": False,
            "model_scores_recomputed": False,
            "scenario_membership_assigned_from_public_source_labels": True,
            "positive_unlabeled_background_as_verified_negative": False,
            "association_method_changed_after_evaluation": False,
        },
    }


def markdown_summary(result):
    lines = [
        "# MA-IDS multi-stage experiment: final descriptive results",
        "",
        f"Experiments: {result['scenario_count']} scenarios across {len(result['seeds'])} seeds; "
        f"{result['original_positive_alerts']} original alerts retained.",
        "",
        "## Per-specialist recognition",
        "",
        "| Specialist | Labelled stages | Recognised | Recognition | Benign alerts / verified benign |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, row in result["by_agent"].items():
        frac = row["positive_stage_recognition_fraction"]
        lines.append(f"| {name} | {row['positive_stages']} | {row['recognized_stages']} | "
                     f"{frac:.1%} | {row['benign_alerts']}/{row['verified_benign_stages']} |")
    lines.extend(["", "## Correlation ablation", "",
                  "| Window | Baseline precision | Candidate precision | Candidate eligible-link recall | Incorrect links (before → after) |",
                  "|---|---:|---:|---:|---:|"])
    for w, row in result["correlation_windows"].items():
        lines.append(f"| {w} s | {row['baseline_precision']:.1%} | "
                     f"{row['ambiguity_aware_precision']:.1%} | "
                     f"{row['ambiguity_aware_recall_of_original_correct_links']:.1%} | "
                     f"{row['baseline_incorrect']} → {row['candidate_incorrect']} |")
    lines.extend(["", "## Scenario controls and retrospective hunting", "",
                  "| Scenario | Count | Stage recognition | Any-alert cases | Token hits | Recency hits |",
                  "|---|---:|---:|---:|---:|---:|"])
    for name, row in result["by_scenario"].items():
        value = row["positive_stage_recognition_fraction"]
        lines.append(f"| {name} | {row['cases']} | {value:.1%}" if value is not None
                     else f"| {name} | {row['cases']} | n/a" )
        lines[-1] += f" | {row['any_alert_cases']} | {row['token_hunt_hits']} | {row['recency_hits']} |"
    lines.extend(["", "No detector outputs were modified by the correlation ablation.",
                  "The candidate abstains on ambiguous pairs; precision and recall must be reported together.",
                  "An equal token-hunt and recency hit count is not evidence of a retrieval improvement.",
                  "First-alert timing is measured against the scenario timeline and is not a wall-clock latency result.",
                  ""])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", type=Path, required=True)
    parser.add_argument("--correlation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite final research evidence: {args.output}")
    report = summarize(args.native, args.correlation)
    args.output.mkdir(parents=True)
    (args.output / "FINAL_EVIDENCE.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (args.output / "FINAL_SUMMARY.md").write_text(markdown_summary(report), encoding="utf-8")
    print(markdown_summary(report))


if __name__ == "__main__":
    main()
