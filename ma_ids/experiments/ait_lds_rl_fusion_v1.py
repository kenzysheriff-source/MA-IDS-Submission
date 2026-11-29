"""Source-aware score combination for five NEW AIT-LDS RL log perspectives.

There are only THREE independent telemetry source families. Two HTTP
perspectives do not constitute cross-modal corroboration. Missing views
abstain and never receive a zero vote.
"""
from __future__ import annotations
import math
from bisect import bisect_right
from ma_ids.experiments.ait_lds_rl_views_v1 import NAMES,REQUIRED_VIEW

POLICIES=("max","soft025","second")

def normalize_fit(validation, raw_scores):
    """Validation-negative reference distributions only; never fit on test."""
    result={}
    for name in NAMES:
        vals=sorted(float(raw_scores[name][i]) for i,w in enumerate(validation)
                    if w["available"][name] and w["y"]==0)
        if len(vals)<5 or not all(math.isfinite(x) for x in vals):
            raise ValueError(f"Not enough valid validation negatives for {name}")
        result[name]=vals
    return result

def calibrated_scores(records,raw_scores,references,disabled=()):
    disabled=set(disabled)
    if disabled-set(NAMES):raise ValueError("Unknown disabled perspectives")
    rows=[]
    for i,w in enumerate(records):
        sources={}
        agent_scores={}
        for name in NAMES:
            if name in disabled or not w["available"][name]:
                continue
            value=float(raw_scores[name][i])
            if not math.isfinite(value):raise ValueError("Non-finite policy score")
            ref=references[name]
            rank=bisect_right(ref,value)/len(ref)
            agent_scores[name]=rank
            source=REQUIRED_VIEW[name]
            sources[source]=max(sources.get(source,0.),rank)
        values=sorted(sources.values(),reverse=True)
        rows.append({
            "window":w["window"],"y":w["y"],"stages":w["stages"],
            "source_families":sorted(sources),
            "available_perspectives":sorted(agent_scores),
            "scores_by_perspective":agent_scores,
            "scores":{
                "max":values[0] if values else None,
                "soft025":values[0]+.25*values[1] if len(values)>1 else None,
                "second":values[1] if len(values)>1 else None,
            },
            "eligible_collaboration":len(values)>=2,
        })
    return rows

def threshold(rows,key,positive_fpr):
    if not 0<positive_fpr<.5:raise ValueError("Invalid FPR target")
    arr=sorted(float(r["scores"][key]) for r in rows
               if r["y"]==0 and r["eligible_collaboration"] and r["scores"][key] is not None)
    if len(arr)<10:raise ValueError("Insufficient negative validation multi-source windows")
    # Empirical nearest rank; > threshold cannot over-alert by quantile ties.
    index=min(len(arr)-1,math.ceil((1-positive_fpr)*len(arr))-1)
    return arr[index]

def confusion(rows,field,cut):
    tp=fp=fn=tn=0
    stages={}
    first_tp=None
    for w in rows:
        y=w["y"]
        score=w[field] if field=="off" else w["scores"][field]
        if score is None:raise ValueError("Unscored paired incident")
        pred=int(score>cut)
        if y and pred:tp+=1;first_tp=first_tp or w["window"]
        elif y:fn+=1
        elif pred:fp+=1
        else:tn+=1
        for stage in w["stages"]:
            stats=stages.setdefault(stage,{"total":0,"detected":0})
            stats["total"]+=1
            stats["detected"]+=int(pred)
    pr=tp/(tp+fp) if tp+fp else 0.
    re=tp/(tp+fn) if tp+fn else 0.
    return {"tp":tp,"fp":fp,"fn":fn,"tn":tn,"precision":pr,"recall":re,
            "f1":2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.,
            "fpr":fp/(fp+tn) if fp+tn else None,
            "first_true_positive_window":first_tp,
            "stage_recall":{name:{"total":x["total"],"detected":x["detected"],
                "recall":x["detected"]/x["total"]} for name,x in stages.items()}}

def evaluate(validation,test,lead,target_fpr):
    if lead not in NAMES:raise ValueError("Invalid OFF lead")
    # Restrict both arms to the same eligible windows:
    # lead present AND >=2 distinct source families.
    def paired(rows):
        out=[]
        for w in rows:
            off=w["scores_by_perspective"].get(lead)
            if w["eligible_collaboration"] and off is not None:
                out.append(dict(w,off=off))
        return out
    v=paired(validation)
    t=paired(test)
    if not v:raise ValueError("No eligible paired validation windows")
    off_cut=threshold_off(v,target_fpr)
    off_v=confusion(v,"off",off_cut)
    candidates={}
    for mode in POLICIES:
        cut=threshold(v,mode,target_fpr)
        candidates[mode]={"cut":cut,"validation":confusion(v,mode,cut)}
    winner=max(POLICIES,key=lambda mode:(
        candidates[mode]["validation"]["f1"],
        -candidates[mode]["validation"]["fp"],
        -POLICIES.index(mode)))
    on=candidates[winner]
    off_test=confusion(t,"off",off_cut) if t else None
    on_test=confusion(t,winner,on["cut"]) if t else None
    return {
        "off_lead_selected_on_validation_only":lead,
        "on_policy_selected_on_validation_only":winner,
        "validation_candidate_results":candidates,
        "validation_off":off_v,
        "test_off":off_test,"test_on":on_test,
        "validation_paired_windows":len(v),"test_paired_windows":len(t),
        "test_total_windows":len(test),
        "test_positive_paired_windows":sum(x["y"] for x in t),
        "test_negative_paired_windows":sum(1-x["y"] for x in t),
        "test_paired_coverage":len(t)/len(test) if test else None,
        "test_on_minus_off":({
            k:on_test[k]-off_test[k] for k in ("precision","recall","f1","fpr")
            if on_test[k] is not None and off_test[k] is not None
        } if t else None),
        "test_pair_outcomes":[{"window":r["window"],"y":r["y"],"source_families":r["source_families"],
            "off":int(r["off"]>off_cut),"on":int(r["scores"][winner]>on["cut"])}
            for r in t],
    }

def threshold_off(rows,target_fpr):
    arr=sorted(w["off"] for w in rows if w["y"]==0)
    if len(arr)<10:raise ValueError("Not enough validation negatives for OFF lead")
    return arr[min(len(arr)-1,math.ceil((1-target_fpr)*len(arr))-1)]

def choose_lead(validation,target_fpr):
    best=None;winner=None
    for name in NAMES:
        v=[dict(w,off=w["scores_by_perspective"][name]) for w in validation
           if w["eligible_collaboration"] and name in w["scores_by_perspective"]]
        if len([x for x in v if x["y"]==0])<10:continue
        cut=threshold_off(v,target_fpr)
        metric=confusion(v,"off",cut)
        rank=(metric["f1"],-metric["fp"],len(v),-NAMES.index(name))
        if best is None or rank>best:best=rank;winner=name
    if winner is None:raise ValueError("No eligible OFF reference lead")
    return winner
