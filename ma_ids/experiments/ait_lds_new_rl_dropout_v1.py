"""Read-only NEW AIT-LDS DQN source/perspective dropout assessment.

Fixed five frozen DQN Q-margin scores, fixed OFF lead and ON policy
and thresholds selected from original full-availability VALIDATION.
Masks remove perspectives; no retraining, re-selection or recalibration
from held-out test; missing source never contributes a zero vote.
Tests robustness of policy fusion, NOT actual inter-agent messaging.
"""
from __future__ import annotations
import itertools
from ma_ids.experiments.ait_lds_rl_views_v1 import NAMES,REQUIRED_VIEW
from ma_ids.experiments.ait_lds_rl_fusion_v1 import (
    choose_lead,evaluate as evaluate_orig,threshold_off)


def scored(row,policy,disabled):
    source_scores={}
    disabled=set(disabled)
    for agent,value in row["scores_by_perspective"].items():
        if agent in disabled:continue
        source=REQUIRED_VIEW[agent]
        source_scores[source]=max(source_scores.get(source,0.),value)
    ordered=sorted(source_scores.values(),reverse=True)
    if len(ordered)<2:return None,len(ordered)
    if policy=="max":return ordered[0],len(ordered)
    if policy=="soft025":return ordered[0]+.25*ordered[1],len(ordered)
    if policy=="second":return ordered[1],len(ordered)
    raise ValueError("Invalid frozen ON policy")


def confusion(paired):
    tp=fp=fn=tn=0
    for r in paired:
        y=r["truth"]
        pred=r["on"]
        if y and pred:tp+=1
        elif y:fn+=1
        elif pred:fp+=1
        else:tn+=1
    return {"tp":tp,"fp":fp,"fn":fn,"tn":tn,
            "f1":2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.,
            "recall":tp/(tp+fn) if tp+fn else 0.,
            "fpr":fp/(fp+tn) if fp+tn else None}


def evaluate_dropout(validation,test,target_fpr=.01):
    # Freeze the policy selected from the unmasked ORIGINAL validation.
    lead=choose_lead(validation,target_fpr)
    prior=evaluate_orig(validation,test,lead,target_fpr)
    policy=prior["on_policy_selected_on_validation_only"]
    cut=prior["validation_candidate_results"][policy]["cut"]
    prior_v=[
        dict(row,off=row["scores_by_perspective"][lead])
        for row in validation
        if row["eligible_collaboration"] and lead in row["scores_by_perspective"]
    ]
    off_cut=threshold_off(prior_v,target_fpr)
    masks=[]
    for n in range(len(NAMES)+1):
        for disabled in itertools.combinations(NAMES,n):
            paired=[]
            coverage=0
            available_source_counts={}
            for row in test:
                fusion,src_count=scored(row,policy,disabled)
                available_source_counts[src_count]=available_source_counts.get(src_count,0)+1
                if fusion is None:continue
                coverage+=1
                if lead in disabled or lead not in row["scores_by_perspective"]:continue
                off=int(row["scores_by_perspective"][lead]>off_cut)
                paired.append({"truth":row["y"],"off":off,"on":int(fusion>cut)})
            observed=confusion(paired) if paired else None
            masks.append({
              "disabled_agents":list(disabled),
              "remaining_agents":[a for a in NAMES if a not in disabled],
              "available_two_source_windows":coverage,
              "paired_with_original_off_lead":len(paired),
              "paired_attack_windows":sum(r["truth"] for r in paired),
              "paired_benign_windows":sum(1-r["truth"] for r in paired),
              "source_families_after_mask_histogram":available_source_counts,
              "on_paired":observed,
              "on_minus_off_f1":(
                observed["f1"] -
                2*sum(r["truth"] and r["off"] for r in paired) /
                max(1,2*sum(r["truth"] and r["off"] for r in paired)+
                    sum((not r["truth"]) and r["off"] for r in paired)+
                    sum(r["truth"] and not r["off"] for r in paired))
                if observed else None),
            })
    base=masks[0]
    if (base["paired_with_original_off_lead"]!=prior["test_paired_windows"] or
        base["on_paired"]!={
            k:prior["test_on"][k] for k in ("tp","fp","fn","tn","f1","recall","fpr")
        }):
        raise ValueError("Unmasked dropout must reproduce frozen original RL fusion exactly")
    return {
      "schema":"maids_new_ait_frozen_rl_dropout_v1",
      "status":"REAL_FROZEN_DQN_SCORE_DROPOUT_ABLATION_NOT_COMMUNICATION",
      "original_native_heterogeneous_agents":False,
      "original_validation_selected_lead":lead,
      "original_validation_selected_on_policy":policy,
      "frozen_original_validation_cut":cut,
      "frozen_original_off_cut":off_cut,
      "tested_masks":len(masks),"original_test_windows":len(test),
      "masks":masks,
      "limitations":[
        "Masks availability on saved genuine DQN scores; does not perform new RL inference.",
        "Only 3 independent log families despite 5 perspectives.",
        "No cause-effect conclusion about live inter-agent communications.",
        "Fixed unmasked thresholds; no test retuning. Paired subset changes per mask.",
        "A masked OFF lead prevents paired ON/OFF comparison; do not impute benign.",
        "AIT-LDS windows have few positive samples and previously inspected campaign.",
      ],
    }
