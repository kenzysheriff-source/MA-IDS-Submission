"""Evidence-locked RQ2 paired time-to-detect analysis.

Input must contain independently sourced, confirmed attack start/end
times and genuine timestamped alert exports from both the proposed
system and a conventional baseline. No invented baseline timestamps,
no synthetic incident IDs and no attribution solely by time proximity.

This is a measurement/audit harness, NOT an assertion that native
RL agents detected lateral movement or earlier-stage attacks.
"""
from __future__ import annotations
from collections import defaultdict
from datetime import datetime,timezone,timedelta
import math

SYSTEMS=("maids","baseline")
TARGET_STAGES=("privilege_escalation","lateral_movement")


def parse_time(value):
    if not isinstance(value,str) or not value:
        raise ValueError("Timestamp must be a non-empty ISO 8601 string")
    try:
        dt=datetime.fromisoformat(value.replace("Z","+00:00"))
    except ValueError as e:
        raise ValueError(f"Invalid timestamp {value}") from e
    if dt.tzinfo is None or dt.utcoffset() is None:
        raise ValueError("Must supply timezone-aware timestamps; never infer timezone")
    return dt.astimezone(timezone.utc)

def validate_incident(raw):
    for key in ("incident_id","site_id","dataset_id","start_at",
                "end_at","ground_truth_source","independent_truth_verified_by"):
        if not isinstance(raw.get(key),str) or not raw[key]:
            raise ValueError(f"Missing independently verified incident field {key}")
    start,end=parse_time(raw["start_at"]),parse_time(raw["end_at"])
    if end<=start:raise ValueError("Invalid incident time ordering")
    stage=raw.get("attack_stage")
    if stage not in TARGET_STAGES:
        raise ValueError(f"Not a verified RQ2 target attack stage: {stage}")
    links=raw.get("verified_source_event_ids")
    if (not isinstance(links,list) or not links or
        any(not isinstance(e,str) or not e for e in links) or len(links)!=len(set(links))):
        raise ValueError("Missing real, unique source event provenance")
    return (start,end,set(links))

def validate_alert(raw):
    for key in ("system","alert_id","incident_id","site_id",
                "dataset_id","observed_at","source_event_id",
                "raw_alert_reference"):
        if not isinstance(raw.get(key),str) or not raw[key]:
            raise ValueError(f"Missing raw alert evidence {key}")
    if raw["system"] not in SYSTEMS:raise ValueError("Invalid detector system")
    return parse_time(raw["observed_at"])

def evaluate(incidents,alerts,max_post_incident_minutes=30):
    if max_post_incident_minutes<0 or max_post_incident_minutes>1440:
        raise ValueError("Invalid postincident attribution window")
    if not isinstance(incidents,list) or not incidents:
        raise ValueError("No verified incident ground truth: RQ2 BLOCKED")
    if not isinstance(alerts,list) or not alerts:
        raise ValueError("No raw detector alert records: RQ2 BLOCKED")
    inc_by_key={}
    for inc in incidents:
        start,end,source_ids=validate_incident(inc)
        key=(inc["dataset_id"],inc["site_id"],inc["incident_id"])
        if key in inc_by_key:raise ValueError("Duplicate incident definition")
        inc_by_key[key]=(inc,start,end,source_ids)
    alerts_by=defaultdict(list)
    seen=set()
    rejected=[]
    raw_system_counts={s:0 for s in SYSTEMS}
    for alert in alerts:
        t=validate_alert(alert)
        keyid=(alert["system"],alert["alert_id"])
        if keyid in seen:raise ValueError("Duplicate raw detector alert ID")
        seen.add(keyid)
        raw_system_counts[alert["system"]]+=1
        key=(alert["dataset_id"],alert["site_id"],alert["incident_id"])
        found=inc_by_key.get(key)
        if found is None:
            rejected.append({"alert_id":alert["alert_id"],
                             "reason":"no verified matching incident provenance"})
            continue
        _,start,end,source_ids=found
        if alert["source_event_id"] not in source_ids:
            rejected.append({"alert_id":alert["alert_id"],
                             "reason":"alert event absent from independently verified incident event IDs"})
            continue
        if not start<=t<=end+timedelta(minutes=max_post_incident_minutes):
            rejected.append({"alert_id":alert["alert_id"],
                             "reason":"alert outside verified incident attribution interval"})
            continue
        alerts_by[(key,alert["system"])].append((t,alert["alert_id"]))
    if raw_system_counts["maids"]==0 or raw_system_counts["baseline"]==0:
        raise ValueError("Both real systems must provide alerts; no substitute detector allowed")
    measurements=[]
    paired=[]
    for key,(inc,start,end,source_ids) in sorted(inc_by_key.items()):
        observed={}
        for system in SYSTEMS:
            candidates=alerts_by.get((key,system),[])
            if candidates:
                first,source_alert=min(candidates)
                observed[system]={
                    "detected":True,
                    "first_alert_at":first.isoformat(),
                    "first_alert_id":source_alert,
                    "time_to_detect_seconds":(first-start).total_seconds(),
                }
            else:
                observed[system]={
                    "detected":False,"first_alert_at":None,
                    "first_alert_id":None,"time_to_detect_seconds":None}
        delta=None
        if all(observed[s]["detected"] for s in SYSTEMS):
            delta=(observed["baseline"]["time_to_detect_seconds"]-
                   observed["maids"]["time_to_detect_seconds"])
            paired.append(delta)
        measurements.append({
            "incident_id":inc["incident_id"],"dataset_id":inc["dataset_id"],
            "site_id":inc["site_id"],"attack_stage":inc["attack_stage"],
            "verified_start_at":start.isoformat(),
            "verified_ground_truth_source":inc["ground_truth_source"],
            "verified_event_count":len(source_ids),
            "maids":observed["maids"],"baseline":observed["baseline"],
            "baseline_minus_maids_ttd_seconds":delta,
            "interpretation":("MA-IDS earlier" if delta is not None and delta>0 else
                "baseline earlier" if delta is not None and delta<0 else
                "same first-detection time" if delta==0 else
                "not paired: one or both systems missed the incident"),
        })
    return {
        "schema":"maids_verified_rq2_attack_ttd_v1",
        "status":"MEASURED_TIMELINES_ONLY_IF_INDEPENDENT_SOURCE_VERIFICATION_PASSED",
        "verified_incidents":len(inc_by_key),
        "verified_privilege_escalation":sum(x["attack_stage"]=="privilege_escalation"
                                             for x in measurements),
        "verified_lateral_movement":sum(x["attack_stage"]=="lateral_movement"
                                             for x in measurements),
        "maids_detected_incidents":sum(x["maids"]["detected"] for x in measurements),
        "baseline_detected_incidents":sum(x["baseline"]["detected"] for x in measurements),
        "both_detected_incidents":len(paired),
        "maids_earlier_paired_incidents":sum(x>0 for x in paired),
        "baseline_earlier_paired_incidents":sum(x<0 for x in paired),
        "tie_paired_incidents":sum(x==0 for x in paired),
        "mean_baseline_minus_maids_ttd_seconds":sum(paired)/len(paired) if paired else None,
        "median_baseline_minus_maids_ttd_seconds":sorted(paired)[len(paired)//2]
             if len(paired)%2==1 else
             ((sorted(paired)[len(paired)//2-1]+sorted(paired)[len(paired)//2])/2
             if paired else None),
        "unmatched_or_rejected_alerts":rejected,
        "incident_measurements":measurements,
        "limitations":[
            "Independent source-ground-truth verification is an external evidence requirement; schema checks alone cannot certify a human's attribution.",
            "No false-positive denominator: unlinked alerts are reported but not used to invent benign negative events.",
            "Missing detections are marked missing, not imputed with the end of an incident.",
            "Only privilege-escalation/lateral-movement stages qualify for RQ2.",
            "Paired detection-time differences are measured only when both systems detect the same independently verified incident.",
            "Attack start time and alert timestamps must use explicitly timezone-aware UTC-convertible ISO 8601 formats.",
        ],
    }
