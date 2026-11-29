"""Auditable, same-window communication delivery intervention for NEW AIT RL.

The five fixed DQN outputs are independent. OFF: only the recipient's
own frozen decision. ON: recipient receives validated SAME-WINDOW
messages from different telemetry families, then applies the
validation-selected coordinator rule to received source scores.
This measures a software-mediated message-delivery decision effect,
NOT learned inter-agent communication, original five checkpoints,
federation, or improved detection speed.

Messages NEVER contain incident truth or stage annotations.
"""
from __future__ import annotations
from dataclasses import dataclass,asdict
from collections import defaultdict
from hashlib import sha256
import json
import math
from ma_ids.experiments.ait_lds_rl_views_v1 import NAMES,REQUIRED_VIEW
from ma_ids.experiments.ait_lds_rl_fusion_v1 import (
    choose_lead,evaluate as prior_evaluate,threshold_off,
)


@dataclass(frozen=True)
class AlertPacket:
    event_key:str
    sender:str
    source_family:str
    score:float
    packet_sha256:str


def seal(event_key,sender,score):
    if sender not in NAMES or not isinstance(event_key,str) or not event_key:
        raise ValueError("Invalid event/sender")
    value=float(score)
    if not math.isfinite(value) or not 0<=value<=1:
        raise ValueError("Invalid frozen percentile score")
    family=REQUIRED_VIEW[sender]
    wire=json.dumps(
        {"event_key":event_key,"sender":sender,"source_family":family,"score":value},
        sort_keys=True,separators=(",",":"),allow_nan=False)
    return AlertPacket(event_key,sender,family,value,sha256(wire.encode()).hexdigest())


def receive(packet,event_key,allow_delivery=True):
    if not allow_delivery:return None
    expected=seal(packet.event_key,packet.sender,packet.score)
    if packet!=expected:raise ValueError("Tampered communication packet")
    if packet.event_key!=event_key:
        raise ValueError("Rejected cross-incident message")
    return packet


def transmit(row,lead,allow_delivery):
    """Route only other-source peers; lead's own family is not corroboration."""
    if lead not in row["scores_by_perspective"]:
        raise ValueError("Recipient lead absent")
    own_family=REQUIRED_VIEW[lead]
    packets=[]
    accepted=[]
    for sender in NAMES:
        if sender==lead or sender not in row["scores_by_perspective"]:
            continue
        if REQUIRED_VIEW[sender]==own_family:
            continue
        packet=seal(row["window"],sender,row["scores_by_perspective"][sender])
        packets.append(packet)
        accepted_packet=receive(packet,row["window"],allow_delivery)
        if accepted_packet is not None:accepted.append(accepted_packet)
    return packets,accepted


def decision(row,lead,policy,threshold,delivery):
    """Return decision AND genuine receipt trace, without any truth access."""
    if lead not in row["scores_by_perspective"]:
        raise ValueError("Recipient absent")
    outbox,inbox=transmit(row,lead,delivery)
    # Original frozen fusion takes the MAX of *all local perspectives*
    # within the lead's telemetry family before combining families.
    # Those scores are locally available, not received from other sources.
    # OFF remains the original standalone lead's own score.
    own_family=REQUIRED_VIEW[lead]
    own_local=max(
        float(value) for agent,value in row["scores_by_perspective"].items()
        if REQUIRED_VIEW[agent]==own_family
    )
    source={own_family:own_local}
    for packet in inbox:
        source[packet.source_family]=max(source.get(packet.source_family,0.),packet.score)
    ordered=sorted(source.values(),reverse=True)
    if not delivery or len(ordered)<2:
        return None,outbox,inbox,source
    if policy=="max":score=ordered[0]
    elif policy=="soft025":score=ordered[0]+.25*ordered[1]
    elif policy=="second":score=ordered[1]
    else:raise ValueError("Invalid policy")
    return int(score>threshold),outbox,inbox,source


def binary(rows):
    tp=fp=fn=tn=0
    first=None
    for r in rows:
        y=r["truth"]
        pred=r["prediction"]
        if y and pred:
            tp+=1
            first=first or r["event_key"]
        elif y:fn+=1
        elif pred:fp+=1
        else:tn+=1
    return {"tp":tp,"fp":fp,"fn":fn,"tn":tn,
        "precision":tp/(tp+fp) if tp+fp else 0.,
        "recall":tp/(tp+fn) if tp+fn else 0.,
        "f1":2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.,
        "fpr":fp/(fp+tn) if fp+tn else None,
        "first_true_positive_window":first}


def run_intervention(validation,test,target_fpr=.01):
    """Compare OFF vs ON with the SAME eligible windows and frozen weights."""
    lead=choose_lead(validation,target_fpr)
    prior=prior_evaluate(validation,test,lead,target_fpr)
    policy=prior["on_policy_selected_on_validation_only"]
    cut=prior["validation_candidate_results"][policy]["cut"]
    eligible_val=[dict(r,off=r["scores_by_perspective"][lead])
                  for r in validation
                  if r["eligible_collaboration"] and lead in r["scores_by_perspective"]]
    off_cut=threshold_off(eligible_val,target_fpr)

    trace=[]
    off_obs=[]
    on_obs=[]
    seen=set()
    for row in test:
        if not (row["eligible_collaboration"] and lead in row["scores_by_perspective"]):
            continue
        key=row["window"]
        if key in seen:raise ValueError("Duplicate matched-window event ID")
        seen.add(key)
        off=int(row["scores_by_perspective"][lead]>off_cut)
        no_message,no_outbox,no_inbox,_=decision(row,lead,policy,cut,False)
        if no_message is not None or no_inbox:
            raise ValueError("OFF recipient incorrectly received messages")
        yes,outbox,inbox,sources=decision(row,lead,policy,cut,True)
        if yes is None or len(set(sources))<2 or not inbox:
            raise ValueError("Eligible ON event lacks genuine other-source delivered messages")
        truth=int(row["y"])
        off_obs.append({"event_key":key,"truth":truth,"prediction":off})
        on_obs.append({"event_key":key,"truth":truth,"prediction":yes})
        trace.append({
            "event_key":key,"recipient":lead,
            "lead_source_family":REQUIRED_VIEW[lead],
            "source_families_after_delivery":sorted(sources),
            "message_outbox_count":len(outbox),
            "off_delivery_count":len(no_inbox),
            "on_delivery_count":len(inbox),
            "inbox":[asdict(p) for p in inbox],
            "truth_for_evaluation_only":truth,
            "off_recipient_decision":off,
            "on_recipient_with_messages_decision":yes,
        })
    off_metrics=binary(off_obs)
    on_metrics=binary(on_obs)
    prior_off,prior_on=prior["test_off"],prior["test_on"]
    for key in ("tp","fp","fn","tn","precision","recall","f1","fpr"):
        if off_metrics[key]!=prior_off[key] or on_metrics[key]!=prior_on[key]:
            raise ValueError(f"Communication intervention altered original score-based result: {key}")
    if len(trace)!=prior["test_paired_windows"]:
        raise ValueError("Original paired window count disagrees")
    changed=sum(x["off_recipient_decision"]!=x["on_recipient_with_messages_decision"] for x in trace)
    return {
        "schema":"maids_new_ait_explicit_message_intervention_v1",
        "status":"OBSERVABLE_SOFTWARE_MESSAGE_DELIVERY_EFFECT_NOT_LEARNED_INTERAGENT_COMMUNICATION",
        "original_five_heterogeneous_agents":False,
        "frozen_models_and_original_test_windows":True,
        "intervention":"Block vs deliver actual validated cross-source alert packets to a software recipient.",
        "off_no_messages":off_metrics,
        "on_delivered_messages":on_metrics,
        "f1_gain":on_metrics["f1"]-off_metrics["f1"],
        "validation_only_recipient":lead,
        "validation_only_policy":policy,
        "validation_only_off_cut":off_cut,
        "validation_only_on_cut":cut,
        "paired_windows":len(trace),
        "positive_paired_windows":sum(x["truth_for_evaluation_only"] for x in trace),
        "decision_changed_windows":changed,
        "transmitted_packets":sum(x["message_outbox_count"] for x in trace),
        "received_packets_on":sum(x["on_delivery_count"] for x in trace),
        "received_packets_off":sum(x["off_delivery_count"] for x in trace),
        "delivery_trace":trace,
        "limitations":[
            "Actual in-process message packets and validation, not a distributed socket/message broker.",
            "Recipient is a decision policy, not a retrained DQN that consumes messages.",
            "Mathematically equivalent to predeclared policy fusion using received messages; not an independent replication.",
            "Communication OFF retains original per-lead decisions; ON selects same validation policy as frozen fusion study.",
            "No evidence of faster alerting: all message exchanges occur within same static five-minute window.",
            "Same AIT dataset/campaign as six previous experiments and extremely few attack-positive windows.",
        ],
    }
