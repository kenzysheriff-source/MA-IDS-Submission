"""Matched centralized IDS benchmark for NEW AIT-LDS DQN experiments.

This is a CENTRALIZED SUPERVISED baseline, not a sixth RL agent.
Trained on training-host five-perspective log counts and availability
masks; validation sets an FPR-limited threshold; test is sealed until
scoring. Contrast with frozen NEW DQN ON/OFF predictions on the exact
same eligible test windows, not a differently filtered sample.
"""
from __future__ import annotations

import math
from pathlib import Path
import numpy as np

from ma_ids.experiments.ait_lds_rl_views_v1 import NAMES, KEYS


def matrix(rows):
    x=[]
    for r in rows:
        features=r["features"]
        available=r["available"]
        vector=[]
        for name in NAMES:
            if name not in features or name not in available:
                raise ValueError("Missing actual source-observation feature or mask")
            vals=features[name]
            if len(vals)!=len(KEYS[name]):
                raise ValueError("Incorrect original perspective feature schema")
            present=available[name]
            if type(present) is not bool:
                raise ValueError("Availability must be a real boolean")
            if not present and any(float(v)!=0 for v in vals):
                raise ValueError("Absent source cannot have measured feature counts")
            vector.extend(float(v) for v in vals)
            vector.append(float(present))
        x.append(vector)
    arr=np.asarray(x,dtype=np.float64)
    if arr.ndim!=2 or arr.shape[1]!=sum(len(KEYS[n])+1 for n in NAMES):
        raise ValueError("Invalid centralized observation matrix")
    if not np.isfinite(arr).all():
        raise ValueError("Non-finite input")
    return arr


def conservative_threshold(negative_scores,target_fpr):
    arr=np.asarray(negative_scores,dtype=float)
    if arr.ndim!=1 or len(arr)<10 or not np.isfinite(arr).all():
        raise ValueError("Insufficient finite validation negatives")
    if not (0<target_fpr<.5):
        raise ValueError("Invalid validation FPR budget")
    # Restrictive tie handling; never use test labels to set threshold.
    index=min(len(arr)-1,math.ceil((1-target_fpr)*len(arr))-1)
    return float(np.sort(arr)[index])


def confusion(y,scores,threshold):
    y=np.asarray(y)
    scores=np.asarray(scores,dtype=float)
    if len(y)!=len(scores) or not set(np.unique(y)).issubset({0,1}):
        raise ValueError("Invalid binary comparison")
    if not np.isfinite(scores).all():
        raise ValueError("Unscored paired cases")
    p=(scores>threshold).astype(int)
    tp=int(((y==1)&(p==1)).sum())
    fn=int(((y==1)&(p==0)).sum())
    fp=int(((y==0)&(p==1)).sum())
    tn=int(((y==0)&(p==0)).sum())
    return {"tp":tp,"fp":fp,"fn":fn,"tn":tn,
        "precision":tp/(tp+fp) if tp+fp else 0.,
        "recall":tp/(tp+fn) if tp+fn else 0.,
        "f1":2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.,
        "fpr":fp/(fp+tn) if fp+tn else None}


def train_centralized(train,validation,seed=42):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.impute import SimpleImputer
    # No fitting on validation or test. Rows are native observed five-minute
    # log windows, not raw features from held-out datasets.
    x=matrix(train)
    y=np.asarray([r["y"] for r in train],dtype=int)
    if not {0,1}.issubset(set(y)):
        raise ValueError("Centralized training needs both attack and benign windows")
    model=RandomForestClassifier(
        n_estimators=200,min_samples_leaf=2,random_state=seed,
        class_weight="balanced_subsample",n_jobs=1)
    model.fit(x,y)
    def probability(rows):
        if not rows:return np.zeros(0,dtype=float)
        values=model.predict_proba(matrix(rows))
        classes=list(model.classes_)
        return np.asarray(values[:,classes.index(1)],dtype=float)
    return model,probability


def evaluate_against_frozen_rl(train,validation,test,frozen,seed,target_fpr=.01):
    """Compare a centralized RF to exact frozen NEW DQN paired test windows."""
    from ma_ids.experiments.ait_lds_rl_fusion_v1 import (
        calibrated_scores,choose_lead,evaluate as rl_evaluate)
    val_frozen=frozen["validation"]
    test_frozen=frozen["test"]
    if len(validation)!=len(val_frozen) or len(test)!=len(test_frozen):
        raise ValueError("Frozen model scores not aligned with actual window counts")
    for records,prior in ((validation,val_frozen),(test,test_frozen)):
        for raw,score in zip(records,prior):
            if (raw["window"]!=score["window"] or raw["y"]!=score["y"] or
                 sorted(k for k,v in raw["available"].items() if v)!=score["available_perspectives"]):
                raise ValueError("Actual independent log window differs from previously frozen RL evidence")
    # Recompute validation-selected lead and ON rule using frozen scores.
    lead=choose_lead(val_frozen,target_fpr)
    rl=rl_evaluate(val_frozen,test_frozen,lead,target_fpr)
    previous=rl["test_pair_outcomes"]
    paired_key=[r["window"] for r in previous]
    test_lookup={r["window"]:i for i,r in enumerate(test)}
    if len(test_lookup)!=len(test) or len(set(paired_key))!=len(previous):
        raise ValueError("Duplicate test window ID")
    indices=[test_lookup[w] for w in paired_key]
    if any(test[i]["y"]!=entry["y"] for i,entry in zip(indices,previous)):
        raise ValueError("Paired truth mismatch")
    model,prob=train_centralized(train,validation,seed)
    score_val=prob(validation)
    score_test=prob(test)
    # Same eligible VALIDATION population for RF, RL-OFF and RL-ON.
    # No hidden FPR-budget advantage from differing validation denominators.
    paired_validation_ids={
        w["window"] for w in val_frozen
        if w["eligible_collaboration"] and lead in w["scores_by_perspective"]
    }
    neg_val=[p for row,p in zip(validation,score_val)
             if row["window"] in paired_validation_ids and row["y"]==0]
    cut=conservative_threshold(neg_val,target_fpr)
    y=np.asarray([test[i]["y"] for i in indices],dtype=int)
    c=confusion(y,score_test[indices],cut) if len(indices) else None
    off=rl["test_off"]
    on=rl["test_on"]
    def delta(b):
        return {name:on[name]-b[name] for name in ("precision","recall","f1","fpr")
                if on is not None and b is not None and
                on[name] is not None and b[name] is not None}
    return {
        "schema":"maids_new_rl_vs_central_rf_paired_v1",
        "baseline_family":"supervised_centralized_random_forest",
        "original_native_heterogeneous_rl_agents":False,
        "frozen_rl_score_evidence_not_retrained":True,
        "seed":seed,
        "train_windows":len(train),"validation_windows":len(validation),
        "test_windows_total":len(test),"paired_test_windows":len(indices),
        "paired_positive_windows":int(y.sum()),"paired_negative_windows":int(len(y)-y.sum()),
        "validation_selected_rl_lead":lead,
        "validation_selected_rl_fusion_rule":rl["on_policy_selected_on_validation_only"],
        "central_validation_threshold":cut,
        "centralized_test_paired":c,"rl_off_test_paired":off,
        "rl_on_test_paired":on,
        "rl_on_minus_central":delta(c),
        "rl_on_minus_rl_off":delta(off),
        "paired_test_decisions":[{
            "window":w["window"],"truth":w["y"],"off":w["off"],"on":w["on"],
            "central":int(score_test[i]>cut)}
            for w,i in zip(previous,indices)],
        "limitations":[
            "AIT-LDS log-window proxy labels; few test positives and previously explored hosts.",
            "Same three real log-source families across five NEW DQN perspectives.",
            "Central RF uses a supervised learning algorithm and a joint feature vector; training objectives differ.",
            "Central and RL thresholds calibrated at the same validation FPR target on the identical available-paired validation population.",
            "Paired test subsets depend on each RL seed's selected lead and source availability.",
            "No causal agent-to-agent communication, DP federation, concept drift or prealert timing is established.",
        ],
    }
