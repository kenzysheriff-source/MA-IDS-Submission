#!/usr/bin/env python3
"""Original five specialists: source-linked paired RL/FL inference statistics.

Reuses SHA-verified Phase6 original six-arm decisions and SHA-verified original
source-label export on their EXACT corresponding source event IDs. Every
specialist operates autonomously on its own source data. No shared-attack
labels, false PU benign labels, synthetic predictions, or new test tuning.

Comparison unit for uncertainty is a source split group (not IID events).
Cluster bootstrap is descriptive because original heldout cohorts have already
been explored. Paired exact group-direction sign tests are Holm-adjusted.
"""
from __future__ import annotations
import argparse
import datetime as dt
import hashlib
import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from ma_ids.experiments.frozen_replay import (
    AGENTS, ARMS, read_verified_replay, resolve_run, sha,
)
BINARY={"traffic_monitor","privilege_escalation","file_integrity"}
PAIRS=(
    ("fedavg_vs_local","federated_two_feature_head","isolated_two_feature_head"),
    ("personalized_vs_matched_local","personalized_fedavg_head","isolated_matched_updates_head"),
    ("original_RL_vs_non_RL","original_frozen_RL","non_RL_source_baseline"),
)

def read_labels(central_path,source_root):
    central_path=Path(central_path)
    central=json.loads(central_path.read_text(encoding="utf-8"))
    relative=central["frozen_native_split_score_export"]["source_report_path"]
    manifest_path=Path(relative)
    if not manifest_path.is_absolute():manifest_path=Path(source_root)/manifest_path
    manifest=json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema")!="maids_five_frozen_native_score_export_v1":
        raise ValueError("Frozen original RL source manifest schema mismatch")
    desired=central.get("frozen_native_split_score_export",{}).get("sha256")
    if desired and sha(manifest_path)!=desired:raise ValueError("Native original source manifest SHA mismatch")
    lookup={}
    for agent in AGENTS:
        file_ref=manifest["segments"][agent]["raw_score_files"]["test"]
        file=Path(file_ref["path"])
        if not file.is_absolute():file=Path(source_root)/file
        if not file.is_file() or sha(file)!=file_ref["sha256"]:
            raise ValueError(agent+": exact original test score file hash mismatch")
        seen={}
        with file.open(encoding="utf-8") as h:
            for line in h:
                if not line.strip():continue
                row=json.loads(line)
                key=row["source_event_id"]
                if key in seen:raise ValueError("Original source-event ID duplicated")
                y=row["label"]
                if agent in BINARY and (type(y)!=int or y not in (0,1)):
                    raise ValueError(agent+": genuine binary source label missing")
                if agent not in BINARY and y not in (None,1):
                    raise ValueError(agent+": PU source contains fabricated benign label")
                group=row["split_group_id"]
                if not isinstance(group,str) or not group:
                    raise ValueError("Original native source split group missing")
                seen[key]=(y,group)
        lookup[agent]=seen
    return lookup,manifest_path

def measure(rows,arm,agent):
    if agent in BINARY:
        tp=fp=fn=tn=0
        for x in rows:
            y,p=x["label"],int(x["decisions"][arm]["decision"]=="ALERT")
            if y==1 and p:tp+=1
            elif y==1:fn+=1
            elif p:fp+=1
            else:tn+=1
        return {"f1":2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.,
                "recall":tp/(tp+fn) if tp+fn else None,
                "fpr":fp/(fp+tn) if fp+tn else None,
                "tp":tp,"fp":fp,"tn":tn,"fn":fn,"n":len(rows)}
    positives=detected=unlabeled=unlabeled_alerts=0
    for x in rows:
        y=x["label"];p=x["decisions"][arm]["decision"]=="ALERT"
        if y==1:
            positives+=1
            detected+=bool(p)
        else:
            unlabeled+=1
            unlabeled_alerts+=bool(p)
    return {
        "confirmed_positive_coverage":detected/positives if positives else None,
        "unlabeled_alert_fraction_not_fpr":unlabeled_alerts/unlabeled if unlabeled else None,
        "confirmed_positives":positives,"confirmed_detected":detected,
        "unlabeled":unlabeled,"unlabeled_alerts":unlabeled_alerts,
        "fpr":None,"f1":None,"n":len(rows),
    }

def primary(stats,agent):
    return stats["f1"] if agent in BINARY else stats["confirmed_positive_coverage"]

def exact_sign_one_sided(wins,losses):
    n=wins+losses
    if n<5:return None
    return sum(math.comb(n,k) for k in range(wins,n+1))/(2**n)

def bootstrap_groups(rows,a,b,agent,seeds=500,seed=42):
    grouped=defaultdict(list)
    for row in rows:grouped[row["group"]].append(row)
    keys=sorted(grouped)
    if len(keys)<3:
        return None
    rng=random.Random(seed)
    deltas=[]
    for _ in range(seeds):
        sample=[]
        for _ in keys:sample.extend(grouped[rng.choice(keys)])
        x=primary(measure(sample,a,agent),agent)
        y=primary(measure(sample,b,agent),agent)
        if x is not None and y is not None:
            deltas.append(x-y)
    if len(deltas)<max(30,seeds//3):return None
    deltas.sort()
    return {
        "resamples":len(deltas),"seed":seed,
        "percentile_95_interval":[deltas[int(.025*(len(deltas)-1))],
                                  deltas[int(.975*(len(deltas)-1))]],
        "resampling_unit":"original source split_group_id",
        "exploratory_previously_inspected_test":True,
    }

def evaluate(verified,label_map,seed=42,resamples=500):
    by_agent={a:[] for a in AGENTS}
    for row in verified["events"]:
        agent=row["agent"];eid=row["original_source_event_id"]
        if eid not in label_map[agent]:
            raise ValueError(agent+": replay event missing from source-attested test label export")
        label,group=label_map[agent][eid]
        by_agent[agent].append({"label":label,"group":group,
                               "decisions":row["decisions"],"source_event_id":eid})
    summaries={}
    raw_sign=[]
    for agent in AGENTS:
        rows=by_agent[agent]
        if len(rows)!=len(label_map[agent]):
            raise ValueError(agent+": replay incomplete relative to frozen source manifest test rows")
        for r in rows:
            if r["source_event_id"] not in label_map[agent]:raise ValueError("Broken source reference")
        metrics={arm:measure(rows,arm,agent) for arm in ARMS}
        per={}
        groups=defaultdict(list)
        for r in rows:groups[r["group"]].append(r)
        for name,a,b in PAIRS:
            effect=primary(metrics[a],agent)-primary(metrics[b],agent)
            group_diffs=[]
            for group in sorted(groups):
                ma=primary(measure(groups[group],a,agent),agent)
                mb=primary(measure(groups[group],b,agent),agent)
                if ma is not None and mb is not None:group_diffs.append(ma-mb)
            wins=sum(x>1e-12 for x in group_diffs)
            losses=sum(x< -1e-12 for x in group_diffs)
            test={
                "candidate":a,"control":b,
                "primary_metric":"binary_F1" if agent in BINARY else "known_positive_coverage",
                "candidate_minus_control":effect,
                "improved_on_observed_test":effect>0,
                "source_split_groups":len(groups),
                "group_with_estimable_primary_metric":len(group_diffs),
                "informative_group_directions":wins+losses,
                "wins":wins,"losses":losses,
                "p_one_sided_exploratory":exact_sign_one_sided(wins,losses),
                "cluster_bootstrap":bootstrap_groups(rows,a,b,agent,resamples,seed),
            }
            if agent in BINARY:
                test["fpr_change"]=metrics[a]["fpr"]-metrics[b]["fpr"]
            else:
                test["unlabeled_alert_fraction_change_not_fpr"]=(
                    metrics[a]["unlabeled_alert_fraction_not_fpr"]-
                    metrics[b]["unlabeled_alert_fraction_not_fpr"])
            per[name]=test
            if test["p_one_sided_exploratory"] is not None:raw_sign.append(test)
        summaries[agent]={
            "source_truth":"BINARY" if agent in BINARY else "POSITIVE_UNLABELED",
            "test_event_count":len(rows),
            "source_split_groups":len(groups),
            "matched_six_arm_metrics":metrics,
            "pairwise":per,
        }
    ranked=sorted(raw_sign,key=lambda t:t["p_one_sided_exploratory"])
    p_max=0.
    for i,t in enumerate(ranked):
        # Predeclared family has 5 agents x 3 contrasts = 15 hypotheses.
        # Even untestable contrasts retain their family slot for a conservative Holm bound.
        p_max=max(p_max,min(1.,t["p_one_sided_exploratory"]*(len(AGENTS)*len(PAIRS)-i)))
        t["p_holm_exploratory"]=p_max
        t["holm_exploratory_below_0_05"]=p_max<.05
    return {
        "schema":"maids_five_original_rl_fl_paired_source_group_inference_v1",
        "status":"SOURCE_LINKED_FIVE_AGENT_PAIRED_STATISTICS_COMPUTED",
        "generated_utc":dt.datetime.now(dt.timezone.utc).isoformat(),
        "archived_replay_source_sha256":verified["verified_source_sha256"],
        "agents":summaries,
        "planned_comparisons_per_agent":[p[0] for p in PAIRS],
        "paired_sign_tests_with_at_least_five_informative_groups":len(raw_sign),
        "holm_family":"15 predeclared original-agent x comparison contrasts; conservative Holm adjusted with all 15 slots, untestable comparisons omitted from p-value reporting",
        "cohorts_previously_inspected_exploratory_only":True,
        "statistical_unit":"original source split groups, not source event IID",
        "no_common_attack_or_cross_dataset_fpr":True,
        "original_rl_models_retrained_or_reexecuted":False,
        "source_event_ground_truth_exposed_to_inference":False,
    }

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=ROOT)
    p.add_argument("--central-report",type=Path,default=ROOT/"results/maids_integrated/central_question_end_to_end_v1/LATEST_REPORT.json")
    p.add_argument("--phase6-run",type=Path,default=ROOT/"results/maids_integrated/phase6_final_v1/run_20261108T144408139972Z")
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--bootstrap-resamples",type=int,default=500)
    args=p.parse_args()
    if args.output.exists():raise FileExistsError("Refusing to overwrite source-linked paired stats")
    run=read_verified_replay(args.phase6_run)
    labels,source=read_labels(args.central_report,args.root)
    report=evaluate(run,labels,args.seed,args.bootstrap_resamples)
    report["original_test_label_manifest_sha256"]=sha(source)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print("SOURCE-GROUP RL/FL PAIRED ANALYSIS:",report["status"],flush=True)
    for agent,metrics in report["agents"].items():
        print(agent,"FL-local:",
              round(metrics["pairwise"]["fedavg_vs_local"]["candidate_minus_control"],5),
              "personalized-matched local:",
              round(metrics["pairwise"]["personalized_vs_matched_local"]["candidate_minus_control"],5),flush=True)
    print("Report:",args.output,flush=True)
if __name__=="__main__":main()
