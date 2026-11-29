"""Personalized all-five nonprivate FedAvg head: validation-only model choice.

Original RL checkpoints and source-native event labels stay unchanged.
For each client, compare a FedAvg-initialized locally refined head with
a matched-budget isolated locally refined head. Every candidate uses the
SAME original two-dimensional head. All hyperparameters and thresholds
are selected from validation only; the test cohort is never used to select.

No private gradient releases. No five-way shared-incident implication.
"""
from __future__ import annotations

import numpy as np


def refine_local(start, client, *, steps=40, rate=0.15, proximal=0.0, anchor=None):
    """Train-only full-batch head optimization with optional FedProx tether."""
    from scripts.run_maids_five_original_multifeature_fl_pu_v1 import client_gradient
    w = np.asarray(start,dtype=float).copy()
    if w.shape != (3,) or steps<1 or not (0<rate<=1) or proximal<0:
        raise ValueError("Invalid personalized head optimizer parameters")
    center = np.asarray(anchor,dtype=float) if anchor is not None else None
    if proximal and (center is None or center.shape != w.shape):
        raise ValueError("Proximal model requires frozen shared global head")
    for _ in range(steps):
        grad=client_gradient(w,client)
        if proximal:
            grad=grad+proximal*(w-center)
        w=w-rate*grad
        w[:2]=np.maximum(w[:2],0.)
        if not np.isfinite(w).all():
            raise ValueError("Nonfinite personalized model")
    return w


def select_personalization(client, heads, validation_budget=0.01, *, steps=40, rate=.15):
    """Select personalized FedAvg candidate, never peek at TEST rows.

    The isolated control is given the same additional local update budget as
    the personalized FedAvg arm.  Personalization strength is tuned using
    validation scores and labels only.  The selected personalized head can
    still lose on the independent source test and is never called a success
    solely because of validation improvement.
    """
    from scripts.run_maids_five_original_multifeature_fl_pu_v1 import (
        choose_cutoff, evaluate_scores, predict)
    name=client["agent"]
    mode=client["mode"]
    y=client["Y"]["validation"]
    iso_control=refine_local(heads["isolated"][name],client,steps=steps,rate=rate)
    global_head=np.asarray(heads["federated"],dtype=float)
    strengths=(0.,.05,.2,.8)
    options={}
    def validation_quality(w):
        scores=predict(w,client["X"]["validation"])
        cut,detail=choose_cutoff(scores,y,mode,validation_budget)
        m=evaluate_scores(scores,y,cut,mode)
        if mode=="BINARY":
            quality=(m["f1"],-m["fpr"],m["recall"])
        else:
            quality=(m["confirmed_coverage"] if m["confirmed_coverage"] is not None else -1.,
                     -m["unlabeled_alert_fraction_not_fpr"])
        return quality,cut,detail,m
    control_quality,control_cut,control_detail,control_metrics=validation_quality(iso_control)
    for mu in strengths:
        w=refine_local(global_head,client,steps=steps,rate=rate,
                       proximal=mu,anchor=global_head)
        quality,cut,detail,metrics=validation_quality(w)
        options[mu]={
            "weights":w,"quality":quality,"cutoff":cut,"threshold_detail":detail,
            "metrics":metrics,
        }
    # Ascending mu order supplies a deterministic tie-break.
    chosen=max(options,key=lambda mu:(options[mu]["quality"],-mu))
    picked=options[chosen]
    return {
        "isolated_matched_updates":iso_control,
        "personalized_fedavg":picked["weights"],
        "choice":{
            "algorithm":"FedAvg initialization plus local FedProx-style refinement",
            "candidate_proximal_strengths":list(strengths),
            "selected_proximal_strength":chosen,
            "global_information_used":True,
            "matched_extra_local_gradient_steps":steps,
            "candidate_selected_by_validation_only":True,
            "isolated_control_validation_metrics":control_metrics,
            "personalized_validation_metrics":picked["metrics"],
            "validation_personalized_beats_isolated":picked["quality"]>control_quality,
            "test_used_in_selection":False,
            "old_test_already_inspected":True,
        }
    }


def fit_personalized_heads(clients,heads,validation_budget=.01,steps=40,rate=.15):
    if not clients or set(heads.get("isolated",{}))!=set(clients):
        raise ValueError("All eligible clients need matching original isolated heads")
    result={"isolated_matched_updates":{}, "personalized_fedavg":{}, "selection":{}}
    for name,client in clients.items():
        selected=select_personalization(client,heads,validation_budget,
                                        steps=steps,rate=rate)
        result["isolated_matched_updates"][name]=selected["isolated_matched_updates"]
        result["personalized_fedavg"][name]=selected["personalized_fedavg"]
        result["selection"][name]=selected["choice"]
    return result
