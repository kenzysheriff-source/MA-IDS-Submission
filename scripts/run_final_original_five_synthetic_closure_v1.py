#!/usr/bin/env python3
"""FINAL (frozen) original-five synthetic campaign and coordination stress test.

NO retraining, threshold search, or checkpoint modification.
Genuine original-model decisions are read from a source-native run, then
placed in SCRIPTED attack/benign episodes; the scenario labels are *not*
labels for the original sensor measurements. Thus NO detection F1/FPR,
lead-time, privacy, or real multi-agent attack benefit is inferred.
This is the defensible final integration/coordination evaluation, not a
substitute for a verified same-incident study.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.run_original_five_synthetic_coordination_quick_v1 import (
    AGENTS, at_least_k_probability, native_sampling, pool_rates, read_native,
)

STAGES=(
    ("ingress","traffic_monitor"),
    ("user_activity","behavior_analyst"),
    ("privilege_escalation","privilege_escalation"),
    ("file_change","file_integrity"),
    ("lateral_authentication","lateral_movement"),
)
_WORDS=("zero","one","two","three","four","five","six","seven","eight","nine","ten")
DEFAULT_THRESHOLDS=(1,2,len(AGENTS)//2+1)
DEFAULT_START="2026-01-01T00:00:00+00:00"


def policy_name(k, n=len(AGENTS)):
    """Stable names; for five agents these match earlier reports."""
    if k==1:
        return "any_specialist"
    word=lambda x:_WORDS[x] if x<len(_WORDS) else str(x)
    name=f"{word(k)}_of_{word(n)}"
    return "majority_"+name if k==n//2+1 else name


def policy_names(thresholds):
    return ("isolated_lead",)+tuple(policy_name(k) for k in thresholds)


POLICIES=policy_names(DEFAULT_THRESHOLDS)


def make_episodes(decisions, *, scenarios, seed, thresholds=DEFAULT_THRESHOLDS,
                  lead="traffic_monitor", episode_spacing_s=900, stage_gap_s=60,
                  start_utc=DEFAULT_START):
    if scenarios < 2 or scenarios % 2:
        raise ValueError("Use an even scenario count of at least 2 for balanced scripted attack/benign controls")
    thresholds=tuple(sorted(set(int(k) for k in thresholds)))
    if not thresholds or thresholds[0]<1 or thresholds[-1]>len(AGENTS):
        raise ValueError(f"vote thresholds must be within 1..{len(AGENTS)}")
    if lead not in AGENTS:
        raise ValueError(f"unknown lead agent {lead!r}")
    rng=random.Random(seed)
    # Attack/benign intentions are assigned independently of sampled model outputs.
    truth=([1]*(scenarios//2))+([0]*(scenarios//2))
    rng.shuffle(truth)
    start=datetime.fromisoformat(start_utc)
    episodes=[]
    for i,label in enumerate(truth):
        votes={};evidence={};timeline=[]
        case_start=start+timedelta(seconds=episode_spacing_s*i)
        for stage_index,(stage,agent) in enumerate(STAGES):
            r=rng.choice(decisions[agent])
            votes[agent]=r["decision"]
            evidence[agent]={"dataset_id":r["dataset_id"],"event_id":r["event_id"]}
            timeline.append({
                "stage":stage,
                "agent":agent,
                "synthetic_timestamp_utc":(case_start+timedelta(seconds=stage_index*stage_gap_s)).isoformat(),
                "native_checkpoint_vote":r["decision"],
                "note":"Stage assignment and time are script-generated; not source-evidence timestamps.",
            })
        positive=sum(votes.values())
        verdicts={"isolated_lead":int(votes[lead])}
        verdicts.update({policy_name(k):int(positive>=k) for k in thresholds})
        episodes.append({
            "scenario_id":f"SYNTH-{i+1:05d}",
            "scripted_intention":"attack" if label else "benign",
            "scripted_label_not_sensor_truth":label,
            "native_source_label_alignment_verified":False,
            "true_shared_attack_observed":False,
            "event_origin":"five_distinct_native_datasets_randomly_resampled",
            "stage_timeline":timeline,
            "votes":votes,
            "source_references":evidence,
            "policy_decisions":verdicts,
            "policy_thresholds":{policy_name(k):k for k in thresholds},
            "lead_agent":lead,
        })
    return episodes


def audit(episodes, decisions=None):
    n=len(episodes)
    names=tuple(episodes[0]["policy_decisions"]) if episodes else POLICIES
    outcome={}
    for name in names:
        alerts=sum(x["policy_decisions"][name] for x in episodes)
        by_label={lab:sum(x["policy_decisions"][name] for x in episodes
                          if x["scripted_intention"]==lab) for lab in ("attack","benign")}
        outcome[name]={"alerts":alerts,"no_alerts":n-alerts,"alert_fraction":alerts/n,
                       "alerts_scripted_attack":by_label["attack"],
                       "alerts_scripted_benign":by_label["benign"]}
    counts={}
    for a in AGENTS:
        counts[a]=sum(x["votes"][a] for x in episodes)
    disagree={
        k:sum(x["policy_decisions"][k]!=x["policy_decisions"]["isolated_lead"]
              for x in episodes) for k in names if k!="isolated_lead"
    }
    expected=None
    if decisions is not None and episodes:
        rates=pool_rates(decisions)
        thresholds=episodes[0]["policy_thresholds"]
        lead=episodes[0]["lead_agent"]
        expected={
            "note":("Votes are resampled independently per agent, so every count is "
                    "determined by the agents' pool alert rates up to sampling noise; "
                    "observed counts near these values carry no collaboration signal."),
            "pool_alert_rates":rates,
            "pool_sizes":{a:len(v) for a,v in decisions.items()},
            "mean_reuse_per_native_record":{a:n/len(v) for a,v in decisions.items()},
            "alerts_if_independent":{"isolated_lead":n*rates[lead],
                **{name:n*at_least_k_probability(list(rates.values()),k)
                   for name,k in thresholds.items()}},
        }
    return {
        "scenarios":n,"scripted_attacks":sum(x["scripted_label_not_sensor_truth"] for x in episodes),
        "scripted_benign":sum(not x["scripted_label_not_sensor_truth"] for x in episodes),
        "agent_alerts":counts,"policies":outcome,
        "expected_under_independent_resampling":expected,
        "scripted_label_note":("Scripted attack/benign labels are shuffled independently of "
                               "the votes, so per-label alert counts are expected to match; "
                               "they are a sanity check, not detection evidence."),
        "decision_changes_vs_isolated":disagree,
        "detection_precision":None,"detection_recall":None,
        "detection_f1":None,"detection_fpr":None,"attack_detection_lead_time":None,
        "warning":"Scripted labels and timestamps are NOT semantically linked to the original checkpoint inputs. Therefore alert counts, not accuracy, are the measurable outputs."
    }


def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--native-dir",type=Path,required=True)
    ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--scenarios",type=int,default=200)
    ap.add_argument("--seed",type=int,default=42)
    ap.add_argument("--vote-thresholds",type=int,nargs="+",default=list(DEFAULT_THRESHOLDS),
                    help="k-of-n fusion rules to compare (default: 1, 2 and a simple majority)")
    ap.add_argument("--lead-agent",choices=AGENTS,default="traffic_monitor")
    ap.add_argument("--episode-spacing-seconds",type=float,default=900)
    ap.add_argument("--stage-gap-seconds",type=float,default=60)
    ap.add_argument("--start-utc",default=DEFAULT_START)
    args=ap.parse_args(argv)
    if args.output.exists():raise FileExistsError(f"Cannot overwrite final experiment: {args.output}")
    decisions,hashes=read_native(args.native_dir)
    cases=make_episodes(decisions,scenarios=args.scenarios,seed=args.seed,
                        thresholds=args.vote_thresholds,lead=args.lead_agent,
                        episode_spacing_s=args.episode_spacing_seconds,
                        stage_gap_s=args.stage_gap_seconds,start_utc=args.start_utc)
    metrics=audit(cases,decisions)
    sampling=native_sampling(args.native_dir)
    status="PASS_SOFTWARE_INTEGRATION_NO_DETECTION_EFFICACY_CLAIM"
    report={
        "schema":"maids_final_original_five_synthetic_closure_v1",
        "status":status,
        "evaluated_at_utc":datetime.now(timezone.utc).isoformat(),
        "scientific_classification":"SCRIPTED_SYNTHETIC_COORDINATION_STRESS_TEST_ONLY",
        "native_inference_completed":True,
        "all_five_original_frozen_models_scored":True,
        "scenario_input_compatibility":"ORIGINAL_SOURCE_NATIVE_ONLY",
        "genuine_five_way_attack_observations":False,
        "all_five_shared_incident_validated":False,
        "original_checkpoints_retrained":False,
        "input_labels_used_for_prediction":False,
        "synthetic_scenario_labels_independent_of_original_input_features":True,
        "five_agent_attack_detection_accuracy_tested":False,
        "frozen_policy_ablation":"isolated lead, any alert, >=2 and >=3 on identical replayed decisions",
        "seed":args.seed,
        "native_dir":str(args.native_dir.resolve()),
        "native_evidence_sha256":hashes,
        "native_sampling":sampling,
        "lead_agent":args.lead_agent,
        "vote_thresholds":sorted(set(args.vote_thresholds)),
        "metrics":metrics,
        "closure_decisions":{
            "five_original_models_native_inference":"PASS",
            "synthetic_attack_and_benign_episode_generator":"PASS_LABELS_ARE_CONSTRUCTION_INTENT_ONLY",
            "representative_native_decision_sample":"PASS" if sampling["mode"]=="random" else "NOT_ESTABLISHED_FIRST_N_SLICE",
            "decision_policy_on_off_and_threshold_sensitivity":"PASS",
            "real_or_semantically_grounded_five_agent_shared_attack":"NOT_EVALUABLE",
            "superior_detection_accuracy_vs_isolation":"NOT_EVALUABLE",
            "measured_communication_latency":"NOT_EVALUABLE",
            "final_evaluation_scope":"CLOSED_WITH_LIMITATIONS",
        },
        "interpretation":(
          "The five original trained specialists executed previously on compatible separate "
          "source-domain observations. This run tests how proposed fusion policies treat "
          "their unchanged outputs under reproducible artificial attack-stage schedules. "
          "Synthetic script truth is NOT ground truth for source-native detector inputs. "
          "Do not compute or claim synthetic model F1, FPR, detection lead time or "
          "same-incident five-way collaboration. Negative and null policy behaviour "
          "must be retained in the supervisor report."),
        "research_limits":[
            "No verified five-modality incident in the supplied benchmark corpus.",
            "The attack/benign scenario labels are construction intent only, not labels from model-observed inputs.",
            "CERT and LANL include positive/unlabelled, not established benign negatives.",
            "The five native encoders are dataset-specific; no validated common synthetic generator exists.",
            "Pure decision aggregation is not live message exchange, FedAvg or privacy-preserving communication.",
        ],
    }
    args.output.mkdir(parents=True,exist_ok=False)
    (args.output/"FINAL_REPORT.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    with (args.output/"SCENARIOS.jsonl").open("w",encoding="utf-8") as f:
        for row in cases:f.write(json.dumps(row,sort_keys=True)+"\n")
    with (args.output/"POLICY_COUNTS.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.writer(f);w.writerow(("policy","alerts","no_alerts","alert_fraction",
                                    "alerts_scripted_attack","alerts_scripted_benign",
                                    "expected_alerts_if_independent"))
        expect=metrics["expected_under_independent_resampling"]["alerts_if_independent"]
        for name,v in metrics["policies"].items():
            w.writerow((name,v["alerts"],v["no_alerts"],v["alert_fraction"],
                        v["alerts_scripted_attack"],v["alerts_scripted_benign"],
                        round(expect[name],3)))
    summary=(
        "# Final MA-IDS Synthetic Coordination Closure\n\n"
        f"Status: **{status}**. Original agents: **5/5**. "
        f"Scripted episodes: **{metrics['scenarios']}** "
        f"({metrics['scripted_attacks']} intended attacks, "
        f"{metrics['scripted_benign']} intended benign controls).\n\n"
        "Policy alert counts:\n\n"
        "| Policy | Alerts | Expected if independent | Changes vs isolated |\n|---|---:|---:|---:|\n"+
        "".join(
            f"| {name} | {v['alerts']} | "
            f"{metrics['expected_under_independent_resampling']['alerts_if_independent'][name]:.1f} | "
            f"{metrics['decision_changes_vs_isolated'].get(name,0)} |\n"
            for name,v in metrics["policies"].items())+
        (f"\n**Sampling warning:** {sampling['warning']}\n" if sampling["warning"] else "")+
        "\n**Important:** Scenario labels do not describe what the actual checkpoint input contains. "
        "F1/FPR, attack detection lead time, and real shared-incident collaboration are **NOT EVALUABLE**. "
        "The evaluation is complete as a synthetic coordination stress test, not as proof of IDS superiority.\n"
    )
    (args.output/"FINAL_SUPERVISOR_SUMMARY.md").write_text(summary,encoding="utf-8")
    print(summary)
    print("FINAL REPORT:",args.output/"FINAL_REPORT.json")


if __name__=="__main__":
    main()
