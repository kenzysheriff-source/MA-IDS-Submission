#!/usr/bin/env python3
"""MA-IDS one-file retrospective, causal threat-hunting experiment.

INPUT: existing v3 challenging audit.json + predictions.csv (frozen specialist
scores and archived CALIBRATION thresholds). No new model inference or training.

At each independently raised specialist alert, issue a retrospective hunt:
  A. OFF: keep alert; no retrospective query
  B. RECENCY baseline: return most recent K eligible historical nonalert events
  C. SPECIALIST hunt: return K historical nonalert events ranked by highest
     per-role (score - archived calibration threshold), without any test labels.
Both hunt arms issue identical queries and use the same budget.

Optional --entity-column restricts evidence to the same observed entity value
as the trigger and allows entity-scoped links. Without this column the run is
TEMPORAL-ONLY: no shared-incident identity can be claimed.

Ground-truth labels/stage/incident ID are used AFTER the run for evaluation
only. The output is a SINGLE JSON report (optional --output). No files are
modified/overwritten; the original training pipeline is never touched.

Run:
 python scripts/run_maids_threat_hunt_end_to_end_v1.py \\
  --input results/collaboration_simulation_v3_challenging \\
  --lookback 10 --budget 3
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict, deque
from pathlib import Path

ROLES = (
    ("Traffic_Monitor_DQN", "traffic_monitor"),
    ("Behavior_Analyst_PPO", "behavior_analyst"),
    ("File_Integrity_DQN", "file_integrity"),
    ("Privilege_Escalation_SAC", "privilege_escalation"),
    ("Lateral_Movement_GAT", "lateral_movement"),
)
OFF_PRED = "pred_MA_IDS_Coordination_OFF"

def sha(path):
    d=hashlib.sha256()
    with path.open("rb") as f:
        for c in iter(lambda:f.read(1048576),b""):
            d.update(c)
    return d.hexdigest()

def finite_score(s,label):
    try: v=float(s)
    except (ValueError,TypeError):raise ValueError(f"{label} is not numeric: {s!r}")
    if not math.isfinite(v) or not 0<=v<=1:
        raise ValueError(f"{label} must be in [0,1]: {s!r}")
    return v

def integer(s,label):
    try:
        v=int(s)
    except (ValueError,TypeError):raise ValueError(f"Invalid integer {label}: {s!r}")
    return v

def one_zero(s,label):
    if str(s).strip() not in ("0","1"):
        raise ValueError(f"{label} must be 0/1: {s!r}")
    return int(s)

def load_data(directory,entity_column):
    audit_file=directory/"audit.json"
    predictions_file=directory/"predictions.csv"
    if not audit_file.is_file() or not predictions_file.is_file():
        raise FileNotFoundError(f"Expected audit.json and predictions.csv in {directory}")
    audit=json.loads(audit_file.read_text(encoding="utf-8"))
    if audit.get("quick_mode"):
        raise ValueError("Quick-mode is not accepted for the thesis experiment")
    thresholds={}
    for item in audit.get("per_seed_specialists",[]):
        seed=integer(item["seed"],"seed")
        if seed in thresholds:raise ValueError(f"Duplicate seed {seed}")
        thresholds[seed]={}
        for name,_ in ROLES:
            entry=item.get("metrics",{}).get(name,{})
            if entry.get("threshold") is None:
                raise ValueError(f"Missing archived train/calibration threshold seed={seed} role={name}")
            thresholds[seed][name]=finite_score(entry["threshold"],"threshold")
    needed={"seed","sample","is_attack","incident_id","stage",OFF_PRED}
    needed|={"score_"+name for name,_ in ROLES}
    if entity_column:needed.add(entity_column)
    events=[]
    with predictions_file.open("r",encoding="utf-8",newline="") as f:
        rd=csv.DictReader(f)
        missing=needed-set(rd.fieldnames or ())
        if missing:
            raise ValueError("Missing required columns: "+", ".join(sorted(missing)))
        for r in rd:
            e={"seed":integer(r["seed"],"seed"),"sample":integer(r["sample"],"sample"),
               "_truth":one_zero(r["is_attack"],"is_attack"),
               "_incident":integer(r["incident_id"],"incident_id"),
               "_stage":integer(r["stage"],"stage"),
               "archived_off":one_zero(r[OFF_PRED],OFF_PRED),
               "scores":{name:finite_score(r["score_"+name],"score_"+name) for name,_ in ROLES},
               "entity":r[entity_column].strip() if entity_column else None}
            if entity_column and not e["entity"]:
                raise ValueError("Empty entity key in supplied entity-column; no implicit cross-entity fallback")
            if e["_stage"] not in range(6) or e["_truth"]!=int(e["_stage"]>0):
                raise ValueError("Inconsistent held-out attack label/stage")
            if (e["_incident"]>=0)!=bool(e["_truth"]):
                raise ValueError("Inconsistent held-out incident ID")
            events.append(e)
    events.sort(key=lambda e:(e["seed"],e["sample"]))
    seeds=sorted({e["seed"] for e in events})
    if not events or seeds!=sorted(int(s) for s in audit.get("seeds",[])):
        raise ValueError("Audit and predictions seed mismatch")
    if set(thresholds)!=set(seeds):
        raise ValueError("Missing specialist calibration thresholds for some seeds")
    for seed in seeds:
        samples=[e["sample"] for e in events if e["seed"]==seed]
        if samples!=list(range(len(samples))):
            raise ValueError(f"Missing/duplicate/out-of-order index in seed {seed}")
    return events,thresholds,{"audit.json":sha(audit_file),"predictions.csv":sha(predictions_file)}

class SpecialistAgent:
    def __init__(self,name,role,threshold):
        self.name,self.role,self.threshold=name,role,threshold
        self.calls=0
    def observe_and_decide(self,local_record):
        if set(local_record)!={"score"}:
            raise PermissionError("Only local score is allowed into specialist")
        score=finite_score(local_record["score"],self.name)
        self.calls+=1
        return score>=self.threshold

class EvidenceStore:
    """Causal evidence history. Rows here have no incident, stage or truth."""
    def __init__(self,lookback):
        self.lookback=lookback
        self.history=deque()
        self.last_sample=-1
    def candidates(self,sample,entity):
        if sample!=self.last_sample+1:
            raise ValueError("Samples must be processed chronologically")
        while self.history and self.history[0]["sample"]<sample-self.lookback:
            self.history.popleft()
        return [e for e in self.history
                if not e["initial_alert"] and (entity is None or e["entity"]==entity)]
    def ingest(self,row):
        if set(row)!={"sample","entity","initial_alert","anomaly_margin"}:
            raise PermissionError("Forbidden fields in evidence store")
        self.last_sample=row["sample"]
        self.history.append(row)

def diagnostics(picks,trigger_of,truth_index):
    """Ground truth used ONLY in external post-hoc evaluation."""
    unique={k for values in picks.values() for k in values}
    positive={k for k in unique if truth_index[k]["truth"]==1}
    # Trigger-to-evidence matching is a POST-HOC measure: never returned to hunters.
    linked=set()
    for trigger,found in picks.items():
        t=truth_index[trigger]
        if t["incident"]<0:continue
        for key in found:
            e=truth_index[key]
            if e["incident"]==t["incident"] and e["seed"]==t["seed"] and e["stage"]!=t["stage"]:
                linked.add(key)
    retrieved=sum(map(len,picks.values()))
    return {"unique_evidence_events":len(unique),
            "unique_attack_labeled_evidence_events":len(positive),
            "unique_benign_evidence_events":len(unique)-len(positive),
            "unique_evidence_attack_precision":len(positive)/len(unique) if unique else None,
            "retrieved_items_including_duplicates":retrieved,
            "posthoc_same_synthetic_incident_distinct_stage_events":len(linked),
            "note":"Same-incident linkage is an EVALUATION label, never an input; not real-source attack-chain validation"}

def experiment(events,thresholds,lookback,budget):
    by_seed=defaultdict(list)
    for e in events:by_seed[e["seed"]].append(e)
    truth_index={(e["seed"],e["sample"]):{"truth":e["_truth"],"incident":e["_incident"],
                       "stage":e["_stage"],"seed":e["seed"]} for e in events}
    off_alert_keys=set()
    all_candidates=set()
    global_picks={"recency":defaultdict(list),"specialist":defaultdict(list)}
    per_seed=[]
    invocations=Counter()
    query_count=0
    historical_candidates_examined=0
    disagreements=0
    on_alert_keys=set()
    trigger_keys=set()
    for seed,rows in sorted(by_seed.items()):
        agents=[SpecialistAgent(name,role,thresholds[seed][name]) for name,role in ROLES]
        store=EvidenceStore(lookback)
        picks={"recency":defaultdict(list),"specialist":defaultdict(list)}
        alert_count=0
        for row in rows:
            sample=row["sample"]; key=(seed,sample)
            local_actions=[a.observe_and_decide({"score":row["scores"][a.name]}) for a in agents]
            alert=any(local_actions)
            disagreements+=int(alert!=bool(row["archived_off"]))
            if alert:
                alert_count+=1
                trigger_keys.add(key)
                off_alert_keys.add(key)
                on_alert_keys.add(key)  # hunting NEVER suppresses a detection
                pool=store.candidates(sample,row["entity"])
                query_count+=1
                historical_candidates_examined+=len(pool)
                all_candidates.update((seed,e["sample"]) for e in pool)
                # Same candidates and same budget in both arms.
                recency=sorted(pool,key=lambda e:-e["sample"])[:budget]
                scored=sorted(pool,key=lambda e:(-e["anomaly_margin"],-e["sample"]))[:budget]
                for label,selected in (("recency",recency),("specialist",scored)):
                    picks[label][key]=[(seed,e["sample"]) for e in selected]
                    global_picks[label][key]=picks[label][key]
            margin=max(row["scores"][name]-thresholds[seed][name] for name,_ in ROLES)
            store.ingest({"sample":sample,"entity":row["entity"],"initial_alert":bool(alert),
                          "anomaly_margin":margin})
        invocations.update({a.role:a.calls for a in agents})
        per_seed.append({"seed":seed,"events":len(rows),"triggers":alert_count,
                         "recency":diagnostics(picks["recency"],None,truth_index),
                         "specialist":diagnostics(picks["specialist"],None,truth_index)})
    # Genuine nonalert historical event discovery: surfaced after trigger, without
    # manufacturing a detection action or retroactively changing time of initial alert.
    eligible_attack={k for k in all_candidates if truth_index[k]["truth"]==1}
    by_method={}
    for label in ("recency","specialist"):
        picks=global_picks[label]
        summary=diagnostics(picks,None,truth_index)
        surfaced={k for p in picks.values() for k in p}
        discovered_attack=surfaced & eligible_attack
        summary.update({
            "eligible_prior_nonalert_attack_events":len(eligible_attack),
            "discovered_prior_nonalert_attack_events":len(discovered_attack),
            "discovery_recall_over_queried_eligible_attack_events":
                len(discovered_attack)/len(eligible_attack) if eligible_attack else None,
            "additional_detection_alerts_created":0,
            "preserved_original_alerts":len(on_alert_keys)})
        by_method[label]=summary
    # Incident-level: how many synthetic incidents yield a retrospective
    # distinct-stage same-ID evidence match after a true incident trigger?
    incident_keys={(e["seed"],e["_incident"]) for e in events if e["_incident"]>=0}
    per_incident={}
    for label in ("recency","specialist"):
        matched=set()
        for t,found in global_picks[label].items():
            tr=truth_index[t]
            if tr["incident"]<0:continue
            for k in found:
                ev=truth_index[k]
                if ev["seed"]==tr["seed"] and ev["incident"]==tr["incident"] and ev["stage"]!=tr["stage"]:
                    matched.add((tr["seed"],tr["incident"]))
        per_incident[label]={"synthetic_incidents":len(incident_keys),
            "incidents_with_posthoc_same_incident_multistage_evidence":len(matched),
            "fraction_of_all_synthetic_incidents":len(matched)/len(incident_keys) if incident_keys else None}
    return {
        "events":len(events),"seeds":len(by_seed),
        "agent_invocations":dict(invocations),
        "total_hunt_queries":query_count,
        "historical_candidate_rows_examined":historical_candidates_examined,
        "original_independent_alerts":len(off_alert_keys),
        "hunting_on_alerts_preserved":len(on_alert_keys),
        "alerts_not_suppressed":off_alert_keys==on_alert_keys,
        "methods":by_method,"incident_reconstruction_proxy":per_incident,
        "per_seed":per_seed
    }

def self_test():
    # Synthetic fixture checks only (not research evidence).
    agents=[SpecialistAgent("x","a",0.5),SpecialistAgent("y","b",0.5)]
    assert agents[0].observe_and_decide({"score":0.6})
    assert not agents[1].observe_and_decide({"score":0.4})
    s=EvidenceStore(3)
    assert s.candidates(0,None)==[]
    s.ingest({"sample":0,"entity":None,"initial_alert":False,"anomaly_margin":-0.2})
    assert len(s.candidates(1,None))==1
    s.ingest({"sample":1,"entity":None,"initial_alert":True,"anomaly_margin":0.1})
    assert len(s.candidates(2,None))==1
    s.ingest({"sample":2,"entity":None,"initial_alert":False,"anomaly_margin":-0.1})
    s.candidates(3,None)
    s.ingest({"sample":3,"entity":None,"initial_alert":False,"anomaly_margin":-0.3})
    assert not s.candidates(4,"different")
    print("SELF-TEST PASS: software logic only")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",type=Path,help="Existing v3 folder containing audit.json and predictions.csv")
    p.add_argument("--lookback",type=int,help="Maximum prior sample steps accessible to a hunt; specify before analyzing outputs")
    p.add_argument("--budget",type=int,help="Maximum retrieved events per hunt; same for both ranking arms")
    p.add_argument("--entity-column",default=None,
                   help="Optional name of observed, non-label join-key column in predictions.csv")
    p.add_argument("--output",type=Path,default=None,
                   help="Single JSON output file, default INPUT/threat_hunting_end_to_end_v1.json")
    p.add_argument("--self-test",action="store_true")
    a=p.parse_args()
    if a.self_test:
        self_test()
        return
    if a.input is None or a.lookback is None or a.budget is None:
        p.error("--input, --lookback, and --budget are required")
    if a.lookback<1 or a.budget<1:
        p.error("--lookback and --budget must be positive")
    source=a.input.expanduser().resolve()
    output=(a.output or source/"threat_hunting_end_to_end_v1.json").expanduser().resolve()
    if output.exists():p.error("Refusing to overwrite existing output: "+str(output))
    if output.parent==source.parent and output.name in ("audit.json","predictions.csv"):
        p.error("Refusing to write over input files")
    events,thresholds,hashes=load_data(source,a.entity_column)
    results=experiment(events,thresholds,a.lookback,a.budget)
    report={
        "schema":"maids_threat_hunt_frozen_synthetic_scores_v1",
        "status":"EXECUTED_CAUSAL_RETROSPECTIVE_HUNT_NOT_NATIVE_INFERENCE",
        "scope":"entity-scoped retrospective evidence retrieval" if a.entity_column else "temporal-only retrospective evidence retrieval",
        "inputs_sha256":hashes,
        "design":{"lookback_sample_steps":a.lookback,"per_hunt_budget":a.budget,
                  "entity_column":a.entity_column,
                  "trigger":"any calibrated independent specialist ALERT",
                  "recency_baseline":"K most recent historical nonalert events",
                  "specialist_hunt":"K historical nonalert events ranked by max(score - role calibration threshold)",
                  "candidate_scope":"prior samples only; shared entity if configured",
                  "labels_in_runtime":False,
                  "ground_truth":"reserved exclusively for retrospective evaluator"},
        "results":results,
        "limitations":[
            "Existing synthetic specialist score replay only; no fresh DQN/PPO/SAC/GAT checkpoint forward passes.",
            "No federated learning, actual endpoint tools or production telemetry retrieval.",
            "Without --entity-column, results reflect temporal co-occurrence and cannot establish attack-chain identity.",
            "Even with an entity-column, same-entity evidence alone is not verified causal attack propagation.",
            "Archived incident IDs/stages are reserved for POST-HOC evaluation and never queried by hunting logic.",
            "Hunting discovers prior nonalert observations; it does not create new real-time detection alerts or change detection latency.",
            "A past attack-labeled row may be selected after its occurrence; discovery delay is not wall-clock latency.",
            "Ranking is fixed from archived calibrated scores; no test-set threshold tuning is performed.",
            "Synthetic events and stage linkages are not real shared-incident benchmark evidence.",
            "One lookback/budget configuration is one experiment; selecting a winner using held-out test outputs would invalidate confirmatory claims."
        ]}
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open("x",encoding="utf-8") as f:
        json.dump(report,f,indent=2,allow_nan=False)
        f.write("\n")
    print("END-TO-END HUNT EXPERIMENT COMPLETED")
    print("Scope:",report["scope"])
    print("Agents:",sum(results["agent_invocations"].values()),
          "Hunts:",results["total_hunt_queries"])
    print("Alert preservation:",results["alerts_not_suppressed"])
    for label,data in results["methods"].items():
        print(label,": prior nonalert attack discovery",
              data["discovered_prior_nonalert_attack_events"],"/",
              data["eligible_prior_nonalert_attack_events"],
              "evidence precision:",data["unique_evidence_attack_precision"])
    print("Report:",output)

if __name__=="__main__":
    main()
