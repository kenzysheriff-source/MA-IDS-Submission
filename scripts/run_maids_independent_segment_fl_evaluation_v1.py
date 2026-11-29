#!/usr/bin/env python3
"""Evaluate independent five specialist detectors under LOCAL vs FL controls.

The five specialist agents inspect DIFFERENT source-native datasets/segments.
Each agent's binary alert depends ONLY on its own detector, NEVER another
agent's alert. Federated learning is compatible detection-head parameter
exchange, not a vote/alert-dependency. DP is separate from nonprivate FedAvg.

Consumes the original saved five-agent six-arm source-native metrics (must
have been verified/synced from Phase6). F1 and FPR are valid only for the three
binary-labelled cohorts; CERT and LANL report known-positive coverage, never
binary FPR. No synthetic same-incident join, no invented global F1/FPR.
"""
from __future__ import annotations
import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
AGENTS=("traffic_monitor","behavior_analyst","privilege_escalation",
        "file_integrity","lateral_movement")
BINARY={"traffic_monitor","privilege_escalation","file_integrity"}
ARMS=("original_frozen_RL","non_RL_source_baseline","isolated_two_feature_head",
      "federated_two_feature_head","isolated_matched_updates_head",
      "personalized_fedavg_head")
COMPARE=(
    ("global_fedavg_vs_isolated","federated_two_feature_head","isolated_two_feature_head"),
    ("personalized_fedavg_vs_matched_local","personalized_fedavg_head","isolated_matched_updates_head"),
    ("original_rl_vs_non_rl_source","original_frozen_RL","non_RL_source_baseline"),
)

def digest(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as handle:
        for blob in iter(lambda:handle.read(1048576),b""):h.update(blob)
    return h.hexdigest()

def analyze(payload):
    if payload.get("schema")!="maids_phase6_dashboard_evidence_v1":
        raise ValueError("Unexpected original-source Phase6 dashboard evidence schema")
    if payload.get("sync_status")!="verified_imported_phase6_artifacts":
        raise ValueError("Source-native Phase6 metrics must be resynced from verified frozen evidence; refusing bundled console snapshot")
    agents=payload.get("agents",[])
    if len(agents)!=5 or {a.get("id") for a in agents}!=set(AGENTS):
        raise ValueError("Require five original specialist cohorts")
    summary={}
    for agent in agents:
        name=agent["id"]
        expected="BINARY" if name in BINARY else "PU"
        if agent.get("truth")!=expected:
            raise ValueError(name+": invalid source label contract")
        arms=agent.get("models",{})
        if set(arms)!=set(ARMS):
            raise ValueError(name+": must have six matched original detector arms")
        comparisons={}
        metric="f1" if name in BINARY else "coverage"
        for label,a,b in COMPARE:
            ma,mb=arms[a],arms[b]
            if metric not in ma or metric not in mb or ma[metric] is None or mb[metric] is None:
                raise ValueError(name+": missing "+metric+" in matched evaluation")
            delta=float(ma[metric])-float(mb[metric])
            record={
                "primary_metric":"binary_F1" if name in BINARY else "confirmed_positive_coverage",
                "candidate":a,"control":b,
                "candidate_value":float(ma[metric]),
                "control_value":float(mb[metric]),
                "candidate_minus_control":delta,
                "primary_metric_improved":delta>0,
            }
            if name in BINARY:
                if ma.get("fpr") is None or mb.get("fpr") is None:
                    raise ValueError(name+": true FPR missing")
                record["candidate_fpr"]=float(ma["fpr"])
                record["control_fpr"]=float(mb["fpr"])
                record["fpr_change"]=record["candidate_fpr"]-record["control_fpr"]
                record["f1_higher_and_fpr_lower"]=delta>0 and record["fpr_change"]<0
            else:
                if ma.get("fpr") is not None or mb.get("fpr") is not None:
                    raise ValueError(name+": positive-unlabeled cohort cannot have true FPR")
                record["fpr"]="NOT_IDENTIFIABLE_PU"
                record["f1_higher_and_fpr_lower"]=None
            comparisons[label]=record
        summary[name]={
            "dataset":agent["dataset"],
            "source_supervision":expected,
            "measured_original_source_test_records":agent.get("events"),
            "original_rl_model_inference_executed_now":False,
            "agents_infer_independently":True,
            "collaboration_via_compatible_head_parameters_not_alert_voting":True,
            "comparisons":comparisons,
        }
    return {
        "schema":"maids_independent_specialist_fl_evaluation_v1",
        "status":"FIVE_INDEPENDENT_SEGMENT_DETECTION_COMPARISONS_COMPUTED",
        "generated_utc":dt.datetime.now(dt.timezone.utc).isoformat(),
        "source_status":payload.get("sync_status"),
        "original_test_previously_inspected":True,
        "real_source_native_stored_measurements_used":True,
        "fresh_rl_checkpoint_forward_pass_executed":False,
        "original_rl_checkpoints_federated":False,
        "federated_object":"shared_compatible_two_feature_detection_head",
        "raw_records_shared_through_fedavg":False,
        "fedavg_alone_formally_differentially_private":False,
        "alert_dependency_between_agents":False,
        "same_attack_required_between_specialists":False,
        "aggregation":"per-agent only: no pooling F1 or FPR across five incompatible source populations",
        "comparisons":summary,
        "summary":{
            "agents":len(summary),
            "binary_truth_agents":len(BINARY),
            "positive_unlabeled_agents":len(AGENTS)-len(BINARY),
            "global_fl_primary_metric_improved_agents":sum(
                row["comparisons"]["global_fedavg_vs_isolated"]["primary_metric_improved"]
                for row in summary.values()),
            "personalized_fl_primary_metric_improved_agents":sum(
                row["comparisons"]["personalized_fedavg_vs_matched_local"]["primary_metric_improved"]
                for row in summary.values()),
            "global_fl_joint_f1_up_fpr_down_agents":sum(
                row["comparisons"]["global_fedavg_vs_isolated"]["f1_higher_and_fpr_lower"] is True
                for row in summary.values()),
        },
        "interpretation":"Directly compares the already measured nonprivate FL, local and personalized controls for each independent original specialist. Negative transfer must be reported. Privacy protection beyond no raw-sharing requires DP ledger and accounting as a separate experiment.",
    }

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence",type=Path,default=ROOT/
        "dashboard/maids_react_dashboard/public/phase6_evidence.json")
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    if not args.evidence.is_file():raise FileNotFoundError(args.evidence)
    if args.output.exists():raise FileExistsError("Do not overwrite earlier evaluation")
    payload=json.loads(args.evidence.read_text(encoding="utf-8"))
    report=analyze(payload)
    report["source_sha256"]=digest(args.evidence)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print("FIVE-INDEPENDENT-SEGMENT FEDERATED COMPARISON: COMPUTED",flush=True)
    for name,row in report["comparisons"].items():
        delta=row["comparisons"]["global_fedavg_vs_isolated"]["candidate_minus_control"]
        print(name,"global FedAvg - isolated:",f"{delta:+.6f}",flush=True)
    print("Output:",args.output,flush=True)
if __name__=="__main__":main()
