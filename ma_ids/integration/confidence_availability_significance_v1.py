"""Paired frozen confidence-aware DQN/PPO availability experiment.

Only consumes real saved UNSW model decisions and confidence-aware held-out
decisions. No retraining, test recalibration, new source associations or
invented missing-agent votes.
"""
from __future__ import annotations
from collections import Counter
from pathlib import Path
import json
import hashlib
import numpy as np
from scipy.stats import binomtest

from ma_ids.integration.real_availability_paired_ablation import _load_original_run

def _ratio(a, b):
    return a / b if b else None

def _metrics(y, votes):
    valid = votes >= 0
    t, d = y[valid], votes[valid]
    tp=int(((t==1)&(d==1)).sum())
    fp=int(((t==0)&(d==1)).sum())
    fn=int(((t==1)&(d==0)).sum())
    tn=int(((t==0)&(d==0)).sum())
    return {"n":len(y),"evaluated":len(t),"abstained":int((~valid).sum()),
            "coverage":_ratio(len(t),len(y)),"tp":tp,"fp":fp,"fn":fn,"tn":tn,
            "f1":_ratio(2*tp,2*tp+fp+fn),"recall":_ratio(tp,tp+fn),
            "precision":_ratio(tp,tp+fp),"fpr":_ratio(fp,fp+tn)}

def _hash(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def load_original_cohort(folder):
    folder=Path(folder)
    records, report, provenance = _load_original_run(folder)
    labels=np.asarray([r[0] for r in records],dtype=np.int8)
    dqn=np.asarray([r[1]["traffic_monitor"] for r in records],dtype=np.int8)
    ppo=np.asarray([r[1]["behavior_analyst"] for r in records],dtype=np.int8)
    calibrated=[]
    with (folder/"heldout_decisions.jsonl").open(encoding="utf-8") as f:
        for line in f:
            if not line.strip(): continue
            obj=json.loads(line)
            vote=obj.get("confidence_aware_verdict")
            if type(vote) is not int or vote not in (0,1):
                raise ValueError("Native ablation does not have saved confidence-aware decisions")
            calibrated.append(vote)
    if len(calibrated)!=len(labels): raise ValueError("Confidence prediction count mismatch")
    conf=report.get("confidence_aware_experiment")
    if not isinstance(conf,dict) or conf.get("threshold_selected_on_tuning_only") is None:
        raise ValueError("Missing validation-only confidence model specification")
    scores=np.asarray(calibrated,dtype=np.int8)
    recorded=conf.get("heldout_metrics",{})
    check=_metrics(labels,scores)
    if any(recorded.get(k)!=check[k] for k in ("tp","fp","tn","fn")):
        raise ValueError("Saved calibrated decisions disagree with original heldout report")
    return labels,dqn,ppo,scores,report,provenance

def paired_evidence(labels, on, off, *, bootstrap=2000, seed=42):
    """Exact positive-window discordance; paired bootstrap conditional on records.

    McNemar 2-sided exact tests correct/incorrect pairing; separate
    positives-only discordance tests detection sensitivity.
    """
    eligible=(on>=0)&(off>=0)
    y=labels[eligible];a=on[eligible];b=off[eligible]
    if not len(y):
        return {"paired_n":0,"exact_mcnemar_p":None,"positive_mcnemar_p":None,
                "delta_recall":None,"delta_f1":None,"delta_recall_ci95":None,
                "delta_f1_ci95":None,"positive_discordant_on_only":0,
                "positive_discordant_off_only":0}
    good_a=(a==y);good_b=(b==y)
    correct_on_only=int((good_a&~good_b).sum())
    correct_off_only=int((~good_a&good_b).sum())
    correct_total=correct_on_only+correct_off_only
    positive=(y==1)
    on_only=int(((a==1)&(b==0)&positive).sum())
    off_only=int(((a==0)&(b==1)&positive).sum())
    pos_disc=on_only+off_only
    m_on=_metrics(y,a);m_off=_metrics(y,b)
    def delta(key):
        x,z=m_on[key],m_off[key]
        return x-z if x is not None and z is not None else None
    rng=np.random.default_rng(seed)
    pos_indices=np.flatnonzero(y==1)
    neg_indices=np.flatnonzero(y==0)
    f1_diffs=[]
    recall_diffs=[]
    # Paired stratified-by-label resampling retains the same cohort for ON/OFF.
    # For dependent host/day windows this IID resampling is only exploratory.
    for _ in range(bootstrap):
        chunks=[]
        if len(pos_indices):chunks.append(rng.choice(pos_indices,len(pos_indices),replace=True))
        if len(neg_indices):chunks.append(rng.choice(neg_indices,len(neg_indices),replace=True))
        idx=np.concatenate(chunks)
        ma=_metrics(y[idx],a[idx]);mb=_metrics(y[idx],b[idx])
        if ma["f1"] is not None and mb["f1"] is not None:
            f1_diffs.append(ma["f1"]-mb["f1"])
        if ma["recall"] is not None and mb["recall"] is not None:
            recall_diffs.append(ma["recall"]-mb["recall"])
    def interval(values):
        return [float(v) for v in np.quantile(values,[.025,.975])] if values else None
    return {
        "paired_n":int(len(y)),
        "positive_windows":int(positive.sum()),
        "correct_discordant_on_only":correct_on_only,
        "correct_discordant_off_only":correct_off_only,
        "exact_mcnemar_p":float(binomtest(correct_on_only,correct_total,.5).pvalue) if correct_total else 1.0,
        "positive_discordant_on_only":on_only,
        "positive_discordant_off_only":off_only,
        "positive_mcnemar_p":float(binomtest(on_only,pos_disc,.5).pvalue) if pos_disc else 1.0,
        "delta_recall":delta("recall"),
        "delta_f1":delta("f1"),
        "delta_fpr":delta("fpr"),
        "delta_recall_ci95":interval(recall_diffs),
        "delta_f1_ci95":interval(f1_diffs),
        "ci_method":"paired_label_stratified_IID_bootstrap_exploratory_not_group_blocked",
    }

def run(folder, *, bootstrap=2000, seed=42, fpr_cap=0.01):
    if bootstrap<100 or not 0<=fpr_cap<=1:
        raise ValueError("bootstrap >= 100 and FPR cap in [0,1] required")
    y,dqn,ppo,confidence,report,provenance=load_original_cohort(folder)
    outcomes=[]
    for name in ("both_available","behavior_unavailable","traffic_unavailable","both_unavailable"):
        if name=="both_available": on=confidence
        elif name=="behavior_unavailable":on=dqn
        elif name=="traffic_unavailable":on=ppo
        else:on=np.full(len(y),-1,dtype=np.int8)
        off=dqn if name in ("both_available","behavior_unavailable") else np.full(len(y),-1,dtype=np.int8)
        full_on=_metrics(y,on);full_off=_metrics(y,off)
        paired=paired_evidence(y,on,off,bootstrap=bootstrap,seed=seed)
        outcomes.append({"scenario":name,"on":full_on,"off_dqn_only":full_off,
                         "paired_comparison":paired,
                         "on_at_prespecified_fpr_cap":full_on["fpr"] is not None and full_on["fpr"]<=fpr_cap,
                         "off_at_prespecified_fpr_cap":full_off["fpr"] is not None and full_off["fpr"]<=fpr_cap})
    both=outcomes[0]
    paired=both["paired_comparison"]
    decision=(
        both["on_at_prespecified_fpr_cap"] and
        paired["positive_discordant_on_only"]>paired["positive_discordant_off_only"] and
        paired["positive_mcnemar_p"]<.05 and
        paired["delta_recall_ci95"] is not None and paired["delta_recall_ci95"][0]>0
    )
    return {
        "schema":"maids_real_confidence_availability_significance_v1",
        "original_run":str(folder),
        "n":int(len(y)),
        "validation_selected_binary_rule":report["selected_policy"],
        "confidence_method":report["confidence_aware_experiment"].get("method"),
        "confidence_threshold_tuned_on_validation":report["confidence_aware_experiment"]["threshold_selected_on_tuning_only"],
        "prespecified_test_fpr_cap":fpr_cap,
        "bootstrap_replicates":bootstrap,"bootstrap_seed":seed,
        "scenarios":outcomes,
        "passes_directional_exploratory_criterion":bool(decision),
        "original_joint_success":report["confidence_aware_experiment"].get("prespecified_joint_success"),
        "provenance":provenance,
        "no_live_models_executed":True,
        "no_5_agent_shared_incident_claim":True,
        "limitations":[
            "Original DQN/PPO predictions and calibrated scores are frozen; this is offline availability masking.",
            "Other three specialists are NO_SOURCE on UNSW-NB15 and are never inserted into paired decisions.",
            "The previously inspected official UNSW test set is exploratory and cannot be newly predeclared.",
            "The FPR cap and positive discordance criterion are prospective for future new cohorts, not retroactive evidence of confirmatory success.",
            "IID row bootstrap may underestimate uncertainty for correlated network records; use host/day block bootstrap on LANL.",
            "If OFF lacks decisions, paired statistical improvement is undefined; coverage comparison remains descriptive.",
            "Confidence-aware ON includes supervised logistic-score fusion; it is not itself RL policy adaptation.",
        ]
    }
