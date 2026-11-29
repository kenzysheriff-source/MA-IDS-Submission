#!/usr/bin/env python3
"""Final MA-IDS synthetic-only alert-preserving, five-zone agent coordination.

One logical enterprise; five specialist ROLE interfaces run over archived
synthetic calibrated scores. Coordinator processes only causal, allowlisted
alert envelopes, not ground truth or incident IDs. The detection channel
ALWAYS preserves isolated alerts. A separate PRIORITY channel escalates
when two distinct specialists have alerted within the last N samples.

This is NEW software invocation/message processing over EXISTING frozen
synthetic scores. No fresh RL/GAT neural checkpoint inference, real network
isolation, formal privacy accounting, FedAvg, or physical response actions.

The original v3 temporal learned coordinator is left untouched: do NOT
attribute its classification improvement to this alert-preserving mode.

Usage:
  python scripts/run_maids_final_alert_preserving_v1.py \\
     --input results/collaboration_simulation_v3_challenging
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter, deque, defaultdict
from pathlib import Path

ROLES = (
    ("Traffic_Monitor_DQN", "traffic_monitor", "perimeter_ingress"),
    ("Behavior_Analyst_PPO", "behavior_analyst", "dmz_application"),
    ("File_Integrity_DQN", "file_integrity", "host_storage"),
    ("Privilege_Escalation_SAC", "privilege_escalation", "endpoint_kernel"),
    ("Lateral_Movement_GAT", "lateral_movement", "core_auth_mesh"),
)
OFF_COL = "pred_MA_IDS_Coordination_OFF"
DEFAULT_WINDOW = 5


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def binary(x, label):
    if str(x).strip() not in ("0", "1"):
        raise ValueError(f"{label} must be binary 0/1: {x!r}")
    return int(x)


def probability(x, label):
    try:
        v = float(x)
    except (TypeError, ValueError):
        raise ValueError(f"Non-numeric {label}")
    if not math.isfinite(v) or not 0 <= v <= 1:
        raise ValueError(f"Invalid calibrated {label}: {x}")
    return v


def load(audit_file, predictions_file):
    audit = json.loads(audit_file.read_text(encoding="utf-8"))
    if audit.get("quick_mode") is True:
        raise ValueError("Quick-mode results cannot be used as final evidence")
    if audit.get("scenario") != "challenging":
        raise ValueError("This final experiment is predeclared for v3 challenging scenario")
    thresholds = {}
    for seed_info in audit.get("per_seed_specialists", []):
        seed = int(seed_info["seed"])
        if seed in thresholds:
            raise ValueError("Duplicate specialist calibration seed")
        values = {}
        for name, _, _ in ROLES:
            m = seed_info["metrics"].get(name, {})
            if m.get("threshold") is None:
                raise ValueError(f"Calibration threshold absent for seed {seed}, {name}")
            values[name] = probability(m["threshold"], "calibration threshold")
        thresholds[seed] = values
    required = {"seed", "sample", "incident_id", "stage", "is_attack", OFF_COL}
    required |= {"score_" + name for name, _, _ in ROLES}
    events = []
    with predictions_file.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if not required.issubset(reader.fieldnames or []):
            raise ValueError("Missing v3 columns: " + str(sorted(required - set(reader.fieldnames or []))))
        for raw in reader:
            e = {k: int(raw[k]) for k in ("seed", "sample", "incident_id", "stage")}
            e["truth"] = binary(raw["is_attack"], "is_attack")
            e["archived_off"] = binary(raw[OFF_COL], OFF_COL)
            e["scores"] = {name: probability(raw["score_" + name], name) for name, _, _ in ROLES}
            if e["stage"] not in range(6) or e["truth"] != int(e["stage"] > 0):
                raise ValueError("Synthetic stage / label mismatch")
            if (e["incident_id"] >= 0) != bool(e["truth"]):
                raise ValueError("Synthetic incident / label mismatch")
            events.append(e)
    events.sort(key=lambda r: (r["seed"], r["sample"]))
    seeds = sorted(set(e["seed"] for e in events))
    if not events or seeds != sorted(map(int, audit.get("seeds", []))):
        raise ValueError("Audit/predictions seed mismatch")
    if set(thresholds) != set(seeds):
        raise ValueError("Missing per-seed calibration thresholds")
    for seed in seeds:
        samples = [e["sample"] for e in events if e["seed"] == seed]
        if samples != list(range(len(samples))):
            raise ValueError(f"Non-contiguous or duplicate sample order for seed {seed}")
    return audit, thresholds, events


class EdgeAgent:
    """Role-bound synthetic score adapter, not a fresh trained-model forward pass."""
    def __init__(self, name, role, zone, threshold):
        self.name, self.role, self.zone, self.threshold = name, role, zone, threshold
        self.calls = 0

    def act(self, local_observation):
        if set(local_observation) != {"local_calibrated_score"}:
            raise PermissionError("Agent cannot access other zones or hidden truth")
        score = probability(local_observation["local_calibrated_score"], self.name)
        self.calls += 1
        return score >= self.threshold


class EscalationCoordinator:
    """Consumes ALERTS only, keeps no labels, incident IDs, host IDs or raw scores."""
    def __init__(self, window):
        self.window = window
        self.previous = -1
        self.events = deque()

    def accept_step(self, sample, alerts):
        if sample != self.previous + 1:
            raise ValueError("Out-of-order coordinator sample")
        self.previous = sample
        while self.events and self.events[0][0] < sample - self.window + 1:
            self.events.popleft()
        valid_roles = {r for _, r, _ in ROLES}
        valid_zones = {role: zone for _, role, zone in ROLES}
        if len({m["role"] for m in alerts}) != len(alerts):
            raise ValueError("Duplicate role in same step")
        for m in alerts:
            if set(m) != {"sample", "role", "zone", "action"}:
                raise PermissionError("Unexpected information in coordinator message")
            if m["sample"] != sample or m["role"] not in valid_roles or m["zone"] != valid_zones[m["role"]] or m["action"] != "ALERT":
                raise ValueError("Invalid or cross-zone spoofed alert")
            self.events.append((sample, m["role"]))
        distinct = sorted({role for _, role in self.events})
        return int(len(distinct) >= 2), distinct


def conf(y, p):
    tp = sum(a == 1 and b == 1 for a,b in zip(y,p))
    fp = sum(a == 0 and b == 1 for a,b in zip(y,p))
    tn = sum(a == 0 and b == 0 for a,b in zip(y,p))
    fn = sum(a == 1 and b == 0 for a,b in zip(y,p))
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return {"tp":tp,"fp":fp,"tn":tn,"fn":fn,
            "precision":prec,"recall":rec,
            "fpr":fp/(fp+tn) if fp+tn else 0.0,
            "f1":2*prec*rec/(prec+rec) if prec+rec else 0.0}


def execute(thresholds, events, window):
    by_seed=defaultdict(list)
    for e in events:
        by_seed[e["seed"]].append(e)
    traces=[]
    seed_metrics=[]
    invocation_counts=Counter()
    total_messages=0
    archived_off_disagreements=0
    episodes=defaultdict(list)
    for seed, cohort in sorted(by_seed.items()):
        agents=[EdgeAgent(name,role,zone,thresholds[seed][name]) for name,role,zone in ROLES]
        coord=EscalationCoordinator(window)
        labels=[]; independent=[]; preserved=[]; priorities=[]
        for e in cohort:
            sample=e["sample"]
            envelopes=[]
            for agent in agents:
                action=agent.act({"local_calibrated_score":e["scores"][agent.name]})
                if action:
                    envelopes.append({"sample":sample,"role":agent.role,
                                      "zone":agent.zone,"action":"ALERT"})
            # OFF local alert OR; ON must NEVER suppress this action.
            off=int(bool(envelopes))
            priority,corroborators=coord.accept_step(sample,envelopes)
            on=off
            if on!=off:
                raise AssertionError("Alert preserving invariant broken")
            total_messages+=len(envelopes)
            archived_off_disagreements+=int(off!=e["archived_off"])
            labels.append(e["truth"]);independent.append(off)
            preserved.append(on);priorities.append(priority)
            # Trace contains ONLY what the runtime sees, no attack labels/IDs.
            traces.append({"seed":seed,"sample":sample,
                           "agents_invoked":[agent.role for agent in agents],
                           "delivered_alert_messages":envelopes,
                           "independent_detection_alert":off,
                           "preserved_coordinator_detection_alert":on,
                           "additional_priority_escalation":priority,
                           "recent_distinct_alerting_roles":corroborators})
            if e["incident_id"]>=0:
                # Evaluator only: never passed to the coordinator or agents.
                episodes[(seed,e["incident_id"])].append(
                    (e["stage"],sample,off,on,priority))
        invocation_counts.update({a.role:a.calls for a in agents})
        old=conf(labels,independent);new=conf(labels,preserved)
        if old!=new:
            raise AssertionError("OFF/ON detection metrics must be identical")
        priority_metrics=conf(labels,priorities)
        seed_metrics.append({"seed":seed,"test_samples":len(cohort),
                             "off_detection":old,
                             "on_detection":new,
                             "on_priority_classifier":priority_metrics,
                             "priority_events":sum(priorities)})
    incidents=[]
    for (seed,iid),stages in sorted(episodes.items()):
        stages.sort(key=lambda x:x[1])
        if [x[0] for x in stages] != [1,2,3,4,5]:
            raise ValueError(f"Not an exact five-stage incident: {seed}/{iid}")
        o=[r for r in stages if r[2]]
        n=[r for r in stages if r[3]]
        pri=[r for r in stages if r[4]]
        incidents.append({"seed":seed,"incident_id":iid,
            "off_first_stage":o[0][0] if o else None,
            "on_first_stage":n[0][0] if n else None,
            "first_escalation_stage":pri[0][0] if pri else None,
            "off_first_alert_sample_delay":o[0][1]-stages[0][1] if o else None,
            "on_first_alert_sample_delay":n[0][1]-stages[0][1] if n else None,
            "priority_escalated_during_incident":bool(pri)})
    if not incidents:
        raise ValueError("No five-stage synthetic incidents")
    n=len(incidents)
    def capture(mode):
        stage="off_first_stage" if mode=="off" else "on_first_stage"
        delay="off_first_alert_sample_delay" if mode=="off" else "on_first_alert_sample_delay"
        return {
            "captured_incidents":sum(r[stage] is not None for r in incidents),
            "capture_rate":sum(r[stage] is not None for r in incidents)/n,
            "pre_stage5_capture_rate":sum(r[stage] is not None and r[stage]<5 for r in incidents)/n,
            "mean_missed_penalty5_steps":sum(r[delay] if r[delay] is not None else 5 for r in incidents)/n}
    summary={
        "source_test_events":len(events),"synthetic_incidents":n,
        "invocations_by_role":dict(invocation_counts),
        "message_count":total_messages,
        "coordination_purpose":"preserve detection; add priority only",
        "priority_escalated_incidents":sum(r["priority_escalated_during_incident"] for r in incidents),
        "priority_escalated_incident_rate":sum(r["priority_escalated_during_incident"] for r in incidents)/n,
        "off_incident_detection":capture("off"),
        "on_incident_detection":capture("on"),
        "per_seed":seed_metrics,
        "archived_v3_off_disagreements":archived_off_disagreements,
    }
    assert summary["off_incident_detection"]==summary["on_incident_detection"]
    return summary,traces,incidents


def write_jsonl(path,rows):
    with path.open("x",encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row,sort_keys=True,allow_nan=False)+"\n")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",type=Path,
                   default=Path("results/collaboration_simulation_v3_challenging"))
    p.add_argument("--output",type=Path,default=None)
    p.add_argument("--window",type=int,default=DEFAULT_WINDOW,
                   help="Fixed sample window (>=2). Do not tune against final test data.")
    args=p.parse_args()
    if args.window<2:p.error("--window must be >=2")
    src=args.input.resolve()
    ap,pp=src/"audit.json",src/"predictions.csv"
    if not ap.is_file() or not pp.is_file():
        p.error("Missing existing v3 audit.json or predictions.csv")
    output=(args.output or src/"final_alert_preserving_v1").resolve()
    if output.exists():p.error("Output exists; refusing to overwrite: "+str(output))
    if output==src or output==src.parent:p.error("Use a dedicated output directory")
    audit,thresholds,events=load(ap,pp)
    result,traces,incidents=execute(thresholds,events,args.window)
    report={
        "schema":"maids_final_alert_preserving_synthetic_coordination_v1",
        "status":"COMPLETED_SYNTHETIC_SOFTWARE_COORDINATION_NOT_NATIVE_INFERENCE",
        "scope":"one organization, five logical segments; existing challenging v3 synthetic test set",
        "source_hashes":{"audit.json":digest(ap),"predictions.csv":digest(pp)},
        "predeclared_configuration":{"consensus_window_sample_steps":args.window,
            "specialist_thresholds":"archived per-seed calibration-selected",
            "detection":"OR of specialist alerts for BOTH OFF and ON",
            "priority":"ON escalates if 2 distinct specialists alerted within prior window"},
        "results":result,
        "limitations":[
            "The five software specialist adapters consume existing synthetic-model scores; no new neural inference.",
            "ON and OFF detection alerts are intentionally identical, so this protocol CANNOT improve detection F1/FPR/first-alert latency.",
            "Corroboration is a temporal multi-role heuristic, not verified matching incident identity; priority correlation can span unrelated activity.",
            "A priority event on an attack row does not independently prove the collaborating roles observed the same attack.",
            "No runtime sockets, production security zones, containment or analyst response times were evaluated.",
            "No federated training or differential privacy mechanism was invoked.",
            "Sample steps are not clock-based network latency.",
            "The existing learned temporal-fusion results belong to a separate experimental arm."
        ]
    }
    output.mkdir(parents=True,exist_ok=False)
    write_jsonl(output/"coordination_message_trace.jsonl",traces)
    write_jsonl(output/"incident_level_results.jsonl",incidents)
    (output/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    with (output/"seedwise_detection_and_priority.csv").open("x",newline="",encoding="utf-8") as f:
        cols=["seed","mode","tp","fp","tn","fn","precision","recall","fpr","f1"]
        writer=csv.DictWriter(f,fieldnames=cols);writer.writeheader()
        for rec in result["per_seed"]:
            for mode,key in (("OFF","off_detection"),("ON-preserved","on_detection"),
                             ("ON-priority-only","on_priority_classifier")):
                writer.writerow({"seed":rec["seed"],"mode":mode,**rec[key]})
    with (output/"THESIS_FINDINGS.md").open("x",encoding="utf-8") as f:
        m=result["off_incident_detection"]
        f.write("# Final alert-preserving collaboration experiment (synthetic-only)\n\n")
        f.write("Five local software agent interfaces were called in chronological sample order. ")
        f.write("Both arms preserve the same specialist detections; the ON arm additionally passes ")
        f.write("allowlisted alerts to a causal priority coordinator.\n\n")
        f.write(f'- Specialist invocations: {sum(result["invocations_by_role"].values())}\n')
        f.write(f'- Sent alert messages: {result["message_count"]}\n')
        f.write(f'- Synthetic incident capture, both arms: {m["capture_rate"]:.4%}\n')
        f.write(f'- Before-stage-five capture, both arms: {m["pre_stage5_capture_rate"]:.4%}\n')
        f.write(f'- Mean first-alert delay with five-step miss penalty, both arms: {m["mean_missed_penalty5_steps"]:.4f} sample steps\n')
        f.write(f'- Synthetic incidents with an ON priority escalation: {result["priority_escalated_incidents"]}/{result["synthetic_incidents"]}\n\n')
        f.write("## Limitations\n\n")
        for caveat in report["limitations"]:f.write("- "+caveat+"\n")
    print("FINAL ALERT-PRESERVING SYNTHETIC EXPERIMENT COMPLETED")
    print("Specialist invocations:",sum(result["invocations_by_role"].values()))
    print("Messages:",result["message_count"])
    print("Capture OFF/ON:",result["off_incident_detection"]["capture_rate"],
          result["on_incident_detection"]["capture_rate"])
    print("Incident priorities:",result["priority_escalated_incidents"],
          "/",result["synthetic_incidents"])
    print("Archived OFF prediction disagreements:",result["archived_v3_off_disagreements"])
    print("No fresh specialist forward inference, federated training or formal DP executed.")
    print("Output:",output)

if __name__=="__main__":
    main()
