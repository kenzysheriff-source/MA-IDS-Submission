"""Paired LANL specialist-view evaluation on exported *real* keyed predictions.

Precomputed modes are compared on exactly the same view/window/entity.
The 'federated' vs 'local_only' difference is not a communication ON/OFF
intervention: the models differ in how they were trained.
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path
import json
import math
import hashlib

import numpy as np
import pandas as pd
from scipy.stats import binomtest

VIEWS=("host_flow","user_auth")
REQUIRED_MODES=("federated","local_only","central_rf")
COLS=("window","entity","label","prediction","segment")


def _hash(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def validate_frame(df, source):
    if not all(c in df.columns for c in COLS):
        raise ValueError(f"{source}: missing keyed inference columns")
    frame=df[list(COLS)].copy()
    if frame.empty: raise ValueError(f"{source}: no test windows")
    if frame[["window","entity"]].isna().any().any() or frame[["window","entity"]].duplicated().any():
        raise ValueError(f"{source}: null/duplicate identity")
    for col in ("label","prediction"):
        if frame[col].isna().any() or not frame[col].isin([0,1]).all():
            raise ValueError(f"{source}: invalid binary {col}")
        frame[col]=frame[col].astype(np.int8)
    if frame["window"].isna().any() or not np.isfinite(pd.to_numeric(frame["window"],errors="coerce")).all():
        raise ValueError(f"{source}: invalid time window")
    # LANL hourly window numbering. Avoid silently interpreting timestamps.
    window=pd.to_numeric(frame["window"])
    if (window<0).any() or ((window%1)!=0).any():
        raise ValueError(f"{source}: windows must be nonnegative hour indices")
    frame["window"]=window.astype(np.int64)
    return frame


def paired_modes(frames):
    if set(frames)!=set(REQUIRED_MODES):
        raise ValueError("Require federated, local_only and central_rf per-view outputs")
    indexed={}
    key=None
    for mode in REQUIRED_MODES:
        df=validate_frame(frames[mode],mode).set_index(["window","entity"]).sort_index()
        idx=df.index
        if key is None:key=idx
        elif len(key)!=len(idx) or not key.equals(idx):
            raise ValueError(f"Key mismatch for {mode}; refusing partial inner join")
        indexed[mode]=df
    labels=indexed["federated"]["label"]
    for mode in REQUIRED_MODES[1:]:
        if not labels.equals(indexed[mode]["label"]):
            raise ValueError(f"{mode}: labels differ for otherwise matched window keys")
    return pd.DataFrame({
        "window":key.get_level_values("window"),
        "entity":key.get_level_values("entity"),
        "label":labels.to_numpy(),
        "federated":indexed["federated"]["prediction"].to_numpy(),
        "local_only":indexed["local_only"]["prediction"].to_numpy(),
        "central_rf":indexed["central_rf"]["prediction"].to_numpy(),
    })


def score(y,p):
    y=np.asarray(y);p=np.asarray(p)
    if len(y)!=len(p) or not len(y):raise ValueError("Empty or unmatched cohort")
    tp=int(((y==1)&(p==1)).sum());fp=int(((y==0)&(p==1)).sum())
    fn=int(((y==1)&(p==0)).sum());tn=int(((y==0)&(p==0)).sum())
    ratio=lambda a,b:a/b if b else None
    return {"n":int(len(y)),"positives":int((y==1).sum()),
            "tp":tp,"fp":fp,"fn":fn,"tn":tn,"f1":ratio(2*tp,2*tp+fp+fn),
            "precision":ratio(tp,tp+fp),"recall":ratio(tp,tp+fn),
            "fpr":ratio(fp,fp+tn)}


def _point_delta(a,b,key):
    return a[key]-b[key] if a[key] is not None and b[key] is not None else None


def compare(frame, on_col, off_col, *, n_boot=1000, seed=42, fpr_cap=.01):
    if n_boot<100 or not 0<=fpr_cap<=1:raise ValueError("Invalid bootstrap count or FPR cap")
    y=frame["label"].to_numpy()
    on=frame[on_col].to_numpy();off=frame[off_col].to_numpy()
    a=score(y,on);b=score(y,off)
    positive=y==1
    plus=int(((on==1)&(off==0)&positive).sum())
    minus=int(((on==0)&(off==1)&positive).sum())
    correct_on=(on==y);correct_off=(off==y)
    b_only=int((correct_on&~correct_off).sum())
    c_only=int((~correct_on&correct_off).sum())
    npos=int(positive.sum())
    disc=plus+minus
    q_ci=binomtest(plus,disc).proportion_ci(.95,method="exact") if disc else None
    # Conditional interval given observed discordant-positive count.
    # Not an unconditional exact CI for delta recall.
    conditional_delta_ci=(
        [(2*q_ci.low-1)*disc/npos,(2*q_ci.high-1)*disc/npos]
        if q_ci is not None and npos else None
    )
    # Block resampling by entity/day. Groups are distinct (entity, day) pairs.
    day=(frame["window"].to_numpy()//24).astype(np.int64)
    group_frame=pd.DataFrame({"entity":frame["entity"].to_numpy(),"day":day})
    ids=group_frame.groupby(["entity","day"],sort=False).ngroup().to_numpy()
    order=np.argsort(ids,kind="stable");sorted_ids=ids[order]
    boundaries=np.r_[0,np.flatnonzero(np.diff(sorted_ids))+1,len(sorted_ids)]
    groups=[order[boundaries[i]:boundaries[i+1]] for i in range(len(boundaries)-1)]
    rng=np.random.default_rng(seed)
    recall_boot=[];f1_boot=[]
    for _ in range(n_boot):
        selected=rng.integers(0,len(groups),size=len(groups))
        ix=np.concatenate([groups[g] for g in selected])
        aa=score(y[ix],on[ix]);bb=score(y[ix],off[ix])
        d_f1=_point_delta(aa,bb,"f1")
        d_rec=_point_delta(aa,bb,"recall")
        if d_f1 is not None:f1_boot.append(d_f1)
        if d_rec is not None:recall_boot.append(d_rec)
    interval=lambda values: [float(x) for x in np.quantile(values,[.025,.975])] if values else None
    # Absolute best case: all discordants favor ON; exact 2-sided p <.05 requires 6.
    # This is a lower bound on required ON-only detections, not an F1 MDE.
    min_detectable_win=6
    return {
        "on":a,"off":b,
        "delta_f1":_point_delta(a,b,"f1"),
        "delta_recall":_point_delta(a,b,"recall"),
        "delta_fpr":_point_delta(a,b,"fpr"),
        "discordant_positive_on_only":plus,
        "discordant_positive_off_only":minus,
        "positive_mcnemar_exact_p":float(binomtest(plus,disc,.5).pvalue) if disc else 1.0,
        "all_label_correctness_discordance_on_only":b_only,
        "all_label_correctness_discordance_off_only":c_only,
        "correctness_mcnemar_exact_p":float(binomtest(b_only,b_only+c_only,.5).pvalue)
             if b_only+c_only else 1.0,
        "conditional_discordance_exact_ci95_for_delta_recall":conditional_delta_ci,
        "entity_day_block_bootstrap_ci95_delta_recall":interval(recall_boot),
        "entity_day_block_bootstrap_ci95_delta_f1":interval(f1_boot),
        "number_of_entity_day_blocks":len(groups),
        "bootstrap_replicates":n_boot,"bootstrap_seed":seed,
        "fpr_cap":fpr_cap,
        "on_meets_test_fpr_cap":a["fpr"] is not None and a["fpr"]<=fpr_cap,
        "off_meets_test_fpr_cap":b["fpr"] is not None and b["fpr"]<=fpr_cap,
        "minimum_perfectly_one_sided_discordants_for_two_sided_p_below_0_05":min_detectable_win,
        "best_case_minimum_detectable_delta_recall_if_n_positive":min_detectable_win/npos if npos else None,
        "f1_minimum_detectable_effect":"NOT_IDENTIFIABLE_FROM_POSITIVE_COUNT_ALONE",
    }


def run(root, *, seeds=(42,43,44), budgets=(100,), views=VIEWS,
        n_boot=1000, bootstrap_seed=2026, fpr_cap=.01):
    root=Path(root)
    if not seeds or not budgets:raise ValueError("Need at least one seed and alert budget")
    report_path=root/"report.json"
    if not report_path.is_file():raise FileNotFoundError(report_path)
    original=json.loads(report_path.read_text())
    if original.get("schema")!="maids_lanl_shared_run_v2":
        raise ValueError("Expected LANL shared-scenario v2/v3 run report")
    protocol=original.get("protocol",{})
    if not protocol.get("paired_window_exports"):
        raise ValueError("No genuine per-window export in source run; rerun with --export-paired-windows")
    if original.get("smoke_run"):raise ValueError("Smoke data cannot be presented as research evaluation")
    if not set(seeds)<=set(protocol.get("seeds",[])):
        raise ValueError("Requested seeds missing in source run")
    if not set(budgets)<=set(protocol.get("alert_budgets_per_day",[])):
        raise ValueError("Requested budget missing in source run")
    result={"schema":"maids_lanl_real_window_paired_v1","source_run":str(root),
            "source_report_sha256":_hash(report_path),
            "seeds":list(seeds),"budgets":list(budgets),"views":list(views),
            "analysis_method":"paired_exact_mcnemar_and_entity_day_block_bootstrap",
            "fpr_cap":fpr_cap,"comparisons":[],"files":[]}
    for s in seeds:
        for budget in budgets:
            for view in views:
                if view not in VIEWS:raise ValueError("Unsupported specialist view")
                frames={}
                for mode in REQUIRED_MODES:
                    path=root/f"seed{s}"/mode/f"paired_windows_{view}_b{budget}.parquet"
                    if not path.is_file():raise FileNotFoundError(path)
                    frames[mode]=pd.read_parquet(path)
                    result["files"].append({"path":str(path),"sha256":_hash(path)})
                aligned=paired_modes(frames)
                comparison={
                    "seed":s,"budget":budget,"view":view,"same_keyed_windows":int(len(aligned)),
                    "federated_vs_local_only":compare(aligned,"federated","local_only",
                        n_boot=n_boot,seed=bootstrap_seed+s,fpr_cap=fpr_cap),
                    "federated_vs_central_rf":compare(aligned,"federated","central_rf",
                        n_boot=n_boot,seed=bootstrap_seed+s,fpr_cap=fpr_cap),
                    "central_rf":score(aligned["label"],aligned["central_rf"])
                }
                result["comparisons"].append(comparison)
    result["limitations"]=[
        "Five Louvain groups are network segments, not five original RL specialist models.",
        "Only host_flow and user_auth original LANL view-level predictions are compared independently.",
        "federated, local_only and central_rf train different models: comparisons do NOT toggle only agent communication.",
        "False-positive cap is checked on test; underlying LANL thresholds were validation-selected for alert budgets, not for this FPR cap.",
        "Host/day windows can remain dependent; entity/day block bootstrap is exploratory and may understate shared-incident dependence.",
        "Repeated seeds reuse underlying test events; do not pool their p-values as independent tests.",
        "The LANL v3 test split was previously evaluated; findings are exploratory, not fresh holdout.",
        "LANL reported red-team labels are incomplete; apparent false positives are an upper-bound proxy.",
        "Exact binomial confidence interval for positive discordance is conditional on number of discordant cases.",
        "No live original five-agent cross-dataset checkpoint replay, message-passing intervention, or five-agent same-incident detection is claimed."
    ]
    return result
