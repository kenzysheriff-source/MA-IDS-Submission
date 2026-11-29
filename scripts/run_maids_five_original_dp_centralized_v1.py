#!/usr/bin/env python3
"""Original-five-client DP-FedAvg vs nonprivate FedAvg vs centralized heads.

REAL source-native frozen agent records. This script DOES train a new shared
compatible head with Gaussian-noised per-example-clipped gradients and a
conservative composition accountant across *all* repeated DP releases.

DP SCOPE: fixed precomputed 2-feature client representations conditional on
public, frozen source encoders/normalizers. Original RL pretraining and
IsolationForest/rank feature construction in prepare_client are NONPRIVATE;
their original training dependence is outside the DP guarantee. Neither
whole-model end-to-end raw-record DP nor client-level DP is claimed.

Never mix PU unknown with verified negative labels. Real nonprivate
centralized comparator is a same-architecture pooled 2-feature head, NOT
a real cross-source same-incident IDS. Original test cohorts inspected:
exploratory performance, not independent confirmation.
"""
from __future__ import annotations
import argparse
import datetime as dt
import hashlib
import fcntl
import json
import math
import os
import secrets
import sys
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from scripts.run_maids_five_original_multifeature_fl_pu_v1 import (
    AGENTS,BINARY,SPLITS,sha,source_records,source_features,
    prepare_client,choose_cutoff,evaluate_scores,sigmoid,predict,
)

SCHEMA="maids_original_five_dp_fedavg_centralized_v1"

def privacy_accounting(rounds,repeat_count,sigma,delta):
    if (type(rounds)!=int or rounds<1 or type(repeat_count)!=int
        or repeat_count<1 or sigma<=0 or not 0<delta<1):
        raise ValueError("Invalid real five-client differential privacy ledger settings")
    # Each original client participates in every round of every release.
    # Replacement adjacency within a fixed-size client, clip C, gradient
    # average sensitivity 2C/n. Gaussian sigma*(2C/n).
    rho=rounds*repeat_count/(2*sigma*sigma)
    eps=rho+2*math.sqrt(rho*math.log(1/delta))
    return {"accountant":"full-participation Gaussian zCDP without sampling amplification",
            "adjacency":"replace one fixed precomputed two-feature row of a fixed-size client",
            "rounds_per_release":rounds,"repeat_releases":repeat_count,
            "all_noisy_client_update_releases_per_client":rounds*repeat_count,
            "gaussian_noise_multiplier":sigma,"delta":delta,"rho_total":rho,
            "epsilon_total_upper_bound":eps,
            "client_level_dp":False,"raw_source_record_end_to_end_dp":False,
            "normalization_and_native_model_training_private":False,
            "fixed_precomputed_feature_vectors_only":True,
            "per_client_training_count_public":True,
            "nonprivate_control_results_outside_privacy_guarantee":True}

class PrivateClient:
    """Keep per-example rows inside the client; coordinator receives model only."""
    def __init__(self,name,prepared):
        self.name=name
        self._x=np.column_stack((np.asarray(prepared["X"]["train"],dtype=float),
                                 np.ones(len(prepared["X"]["train"]),dtype=float)))
        self._y=np.asarray(prepared["Y"]["train"],dtype=object)
        self.mode=prepared["mode"]
        self.n=len(self._x)
        if self._x.shape[1]!=3 or self.n<32 or not np.isfinite(self._x).all():
            raise ValueError("Original five-client DP head requires valid train-only 2-feature rows")
        if self.mode=="BINARY":
            if set(self._y.tolist())!={0,1}:
                raise ValueError("Binary real-source client must have verified 0/1")
        elif self.mode=="PU":
            if set(self._y.tolist())!={None,1}:
                raise ValueError("Known-positive/unlabeled client label contract violated")
        else:raise ValueError("Unknown original-client training supervision")

    def clipped_gradient(self,w,clip):
        # PUBLIC, FIXED class coefficient: no private group-count-sensitive weights.
        x=self._x
        if self.mode=="BINARY":
            y=self._y.astype(float)
            p=sigmoid(x@w)
            weight=np.where(y==1.,2.,1.)
            per=(p-y)[:,None]*x*weight[:,None]
        else:
            # Positive-unlabeled *linear contrast objective*:
            # positives increase ranking, unknowns reduce ranking pressure.
            # Unknown != true negative. Bias does not receive PU gradient.
            sign=np.where(self._y==1,-2.,1.)
            per=x*sign[:,None]
            per[:,2]=0.
        norms=np.linalg.norm(per,axis=1)
        clipped=per*np.minimum(1.,clip/np.maximum(norms,1e-15))[:,None]
        return np.mean(clipped,axis=0)

    def noisy_update(self,w,rate,clip,sigma,rng):
        grad=self.clipped_gradient(w,clip)
        noise=np.array([rng.gauss(0.,sigma*2*clip/self.n) for _ in range(3)])
        next_w=w-rate*(grad+noise)
        next_w[:2]=np.maximum(next_w[:2],0.)
        if not np.isfinite(next_w).all():raise ValueError("Nonfinite DP client update")
        return next_w

    def regular_update(self,w,rate,clip):
        next_w=w-rate*self.clipped_gradient(w,clip)
        next_w[:2]=np.maximum(next_w[:2],0.)
        return next_w

def fit_centralized(clients,rounds,rate,clip):
    # Centralized, nonprivate control explicitly has pooled original rows.
    # The comparator is the same 3-weight detection-head architecture,
    # optimized with the same step count, using per-row population weights.
    w=np.array([.01,.01,0.],dtype=float)
    for _ in range(rounds):
        grad=sum(c.n*c.clipped_gradient(w,clip) for c in clients.values())
        grad/=sum(c.n for c in clients.values())
        w-=rate*grad
        w[:2]=np.maximum(w[:2],0.)
    return w

def fit_global(clients,rounds,rate,clip,sigma=None,rng=None):
    if (sigma is None) != (rng is None):
        raise ValueError("DP global training must provide a private RNG and sigma together")
    w=np.array([.01,.01,0.],dtype=float)
    weights=np.sqrt(np.asarray([client.n for client in clients.values()],dtype=float))
    weights/=weights.sum()
    for _ in range(rounds):
        new=[]
        for client in clients.values():
            next_w=(client.noisy_update(w,rate,clip,sigma,rng)
                    if sigma is not None else client.regular_update(w,rate,clip))
            new.append(next_w)
        w=np.average(np.stack(new),axis=0,weights=weights)
        if not np.isfinite(w).all():raise ValueError("DP training diverged")
    return w

def eval_head(w,client,budget):
    val=predict(w,client["X"]["validation"])
    test=predict(w,client["X"]["test"])
    cutoff,details=choose_cutoff(val,client["Y"]["validation"],client["mode"],budget)
    metrics=evaluate_scores(test,client["Y"]["test"],cutoff,client["mode"])
    if client["mode"]=="PU" and (metrics.get("fpr") is not None or metrics.get("f1") is not None):
        raise ValueError("PU unknown records incorrectly treated as benign")
    return {"cutoff":"NO_ALERT" if not math.isfinite(cutoff) else float(cutoff),
            "threshold_selected_on":"original_validation_only",
            "validation_evidence":details,"test":metrics}

def summarize(results):
    # No pooling across unrelated data sources: metrics are per agent.
    body={}
    for name in AGENTS:
        records=[entry[name] for entry in results]
        field="f1" if name in BINARY else "confirmed_coverage"
        values=[v["test"][field] for v in records]
        body[name]={"primary_metric":"binary_F1" if name in BINARY else "PU_known_positive_coverage",
                    "mean":float(np.mean(values)),
                    "std_across_noise_releases":float(np.std(values,ddof=1)) if len(values)>1 else None,
                    "min":float(np.min(values)),"max":float(np.max(values)),
                    "test_rows":records[0]["test"]["test_count"],
                    "all_releases":records}
    return body

def reserve_privacy_budget(root,native_hash,planned,limit):
    """Fail-closed persistent source-scope release ledger across repeated invocations.

    Reservation happens BEFORE training; it is NOT rolled back if interrupted.
    This ledger covers this implementation only, not unrelated training scripts.
    """
    directory=root/"results/maids_integrated/five_original_dp_central_v1"
    directory.mkdir(parents=True,exist_ok=True)
    locked=directory/"PRIVACY_RELEASE_LEDGER.lock"
    file=directory/"PRIVACY_RELEASE_LEDGER.json"
    with locked.open("a+",encoding="utf-8") as handle:
        fcntl.flock(handle,fcntl.LOCK_EX)
        body={"schema":"maids_original_five_dp_release_ledger_v1","releases":[]}
        if file.exists():
            body=json.loads(file.read_text(encoding="utf-8"))
            if body.get("schema")!="maids_original_five_dp_release_ledger_v1":
                raise ValueError("Unknown permanent DP release ledger schema")
        prior=[x for x in body["releases"] if x["source_manifest_sha256"]==native_hash]
        if any(x["delta"]!=planned["delta"] for x in prior):
            raise ValueError("Previous DP releases use a different delta; refusing to change accountant silently")
        rho=sum(x["rho_reserved"] for x in prior)+planned["rho_total"]
        cumulative=rho+2*math.sqrt(rho*math.log(1/planned["delta"]))
        if cumulative>limit:
            raise ValueError(f"Previous DP releases + planned releases exceed cumulative epsilon limit: {cumulative:.4f} > {limit}")
        entry={"source_manifest_sha256":native_hash,
               "reserved_utc":dt.datetime.now(dt.timezone.utc).isoformat(),
               "delta":planned["delta"],"rho_reserved":planned["rho_total"],
               "epsilon_cumulative_reserved":cumulative,
               "rounds":planned["rounds_per_release"],
               "repeat_releases":planned["repeat_releases"],
               "status":"IRREVOCABLY_RESERVED_BEFORE_TRAINING"}
        body["releases"].append(entry)
        tmp=file.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(body,indent=2)+"\n",encoding="utf-8")
        os.replace(tmp,file)
        fcntl.flock(handle,fcntl.LOCK_UN)
    return {"ledger_path":str(file),
            "reservation_record":entry,"epsilon_cumulative_reserved":cumulative,
            "number_of_reserved_workflow_runs_on_same_manifest":len(prior)+1,
            "scope":"This workflow's DP training releases only; other scripts and nonprivate control outputs excluded"}


def run(root,central_report,output,rounds=8,repeats=5,sigma=50.,clip=1.,
        rate=.15,delta=1e-6,budget=.01,max_epsilon=1.):
    root=Path(root).resolve()
    central_report=Path(central_report)
    if not central_report.is_absolute():central_report=root/central_report
    output=Path(output)
    if not output.is_absolute():output=root/output
    if output.exists():raise FileExistsError("Refuse overwriting previous five-agent DP experiment")
    if not (0<rate<=1 and 0<clip<=10 and 0<budget<=.05 and 0<max_epsilon<=1):
        raise ValueError("Invalid predeclared five-agent DP or evaluation settings")
    accounting=privacy_accounting(rounds,repeats,sigma,delta)
    if accounting["epsilon_total_upper_bound"]>max_epsilon:
        raise ValueError("DP budget would be exceeded across ALL repeated releases")
    source=json.loads(central_report.read_text())
    study=source.get("five_original_multifeature_fl_pu",{})
    if (study.get("status")!="ALL_FIVE_ORIGINAL_NONPRIVATE_MULTIFEATURE_FL_EVALUATED"
        or set(study.get("per_agent",{}))!=set(AGENTS)):
        raise ValueError("Real original five-agent central source report invalid")
    native_ref=source.get("frozen_native_split_score_export",{}).get("source_report_path")
    if not isinstance(native_ref,str) or not native_ref:
        raise ValueError("Frozen source export missing from original study")
    native_path=Path(native_ref)
    if not native_path.is_absolute():native_path=root/native_path
    frozen=json.loads(native_path.read_text())
    if frozen.get("schema")!="maids_five_frozen_native_score_export_v1":
        raise ValueError("Unknown frozen five-agent source score schema")
    native_hash=sha(native_path)
    for name in AGENTS:
        if study["original_source_lineage"][name]["native_export_report_sha256"]!=native_hash:
            raise ValueError("Frozen source-native export hash changed")
    rows=source_records(frozen)
    clients={}
    prep={}
    lineage={}
    for i,name in enumerate(AGENTS):
        print("LOAD ORIGINAL CLIENT",name,flush=True)
        features,src=source_features(root,name,rows[name])
        c=prepare_client(name,rows[name],features,seed=700+i)
        if c["rl_and_anomaly_dimensions"]!=2:
            raise ValueError("Shared two-feature architecture changed")
        prep[name]=c
        clients[name]=PrivateClient(name,c)
        lineage[name]={"original_source":src,"train_rows":clients[name].n,
                      "source_event_id_sha256":hashlib.sha256(
                        "\n".join(r["source_event_id"] for r in rows[name]["test"]).encode()).hexdigest()}
    if len(clients)!=5:raise ValueError("All five original clients required")
    if delta>=min(1/c.n for c in clients.values()):
        raise ValueError("Formal RQ3 delta must be smaller than 1/N for every original source client")
    # Reserve the *entire* training release budget before any private update.
    # An interrupted run still consumes its reservation, preventing retries
    # from silently claiming the same epsilon a second time.
    reservation=reserve_privacy_budget(root,native_hash,accounting,max_epsilon)
    print("CUMULATIVE DP EPSILON RESERVED",reservation["epsilon_cumulative_reserved"],flush=True)
    print("CENTRALIZED MATCHED ORIGINAL-HEAD CONTROL",flush=True)
    central_w=fit_centralized(clients,rounds,rate,clip)
    nonprivate_w=fit_global(clients,rounds,rate,clip)
    centralized={name:eval_head(central_w,c,budget) for name,c in prep.items()}
    fl={name:eval_head(nonprivate_w,c,budget) for name,c in prep.items()}
    rng=secrets.SystemRandom()
    private_runs=[]
    print("DP ORIGINAL FIVE CLIENTS", "releases",repeats,"epsilon total",accounting["epsilon_total_upper_bound"],flush=True)
    for repeat in range(repeats):
        w=fit_global(clients,rounds,rate,clip,sigma=sigma,rng=rng)
        measured={name:eval_head(w,c,budget) for name,c in prep.items()}
        private_runs.append(measured)
        print("DP RELEASE",repeat+1,[(n,round(measured[n]["test"].get(
            "f1" if n in BINARY else "confirmed_coverage",0),4)) for n in AGENTS],flush=True)
    result={
      "schema":SCHEMA,"status":"FIVE_ORIGINAL_SOURCE_DP_HEAD_CONTROLLED_EXPERIMENT_COMPLETE",
      "generated_utc":dt.datetime.now(dt.timezone.utc).isoformat(),
      "original_central_study_sha256":sha(central_report),
      "frozen_native_scores_sha256":native_hash,
      "all_five_original_clients":True,
      "architecture":"Three-parameter two-feature compatible detection head; original native RL frozen",
      "preparation":"Original nonprivate scaler/IsolationForest/train-risk ranking; fixed pretrained input representation for DP mechanism",
      "dp_learning_gradient":"Per-example clipped binary BCE or PU linear contrast; public fixed weights; two-feature head ONLY",
      "dp_noise_generator":"secrets.SystemRandom, cryptographically sourced, unreproducible private noise",
      "privacy_ledger":accounting,
      "privacy_release_registry":reservation,
      "coordinator_sees_original_training_rows":False,
      "dp_release_channel_only":True,"centralized_and_nonprivate_controls_intentionally_nonprivate":True,
      "dp_is_entire_original_maids_privacy":False,
      "repeated_dp_releases_composed":True,
      "supervision":{"binary_agents":sorted(BINARY),
                     "positive_unlabeled_agents":sorted(set(AGENTS)-BINARY)},
      "source_lineage":lineage,"test_previously_inspected":True,
      "new_confirmatory_holdout":False,
      "centralized_matched_head":centralized,"federated_nonprivate_head":fl,
      "differentially_private_head_by_client":summarize(private_runs),
      "no_single_shared_incident_or_cross_source_global_binary_accuracy":True,
      "hypothesis_RQ1_full_supported":False,
      "hypothesis_RQ3_full_supported":False,
      "limitations":[
        "The privacy guarantee applies to the clipped Gaussian head-update mechanism conditional on FIXED feature vectors; native RL training and original nonprivate feature preparation are outside its scope.",
        "Centralized and nonprivate control weights are intentionally nonprivate releases and cannot be combined with DP weights into an end-to-end DP guarantee.",
        "All clients execute as logical locally encapsulated processes in one WSL process; no secure aggregation or separately deployed machines.",
        "No client-level, user-level, raw-source or end-to-end privacy claim; public client counts and frozen feature encoders are assumptions.",
        "Training data are five unrelated source-native benchmark populations; no common verified incident labels exist.",
        "CERT/LANL remain positive–unlabeled: do not calculate FPR or F1 for unknown background.",
        "Repeated private runs on the same inspected original test cohorts measure noise sensitivity, not independent confirmatory statistical superiority.",
      ],
    }
    output.mkdir(parents=True,exist_ok=False)
    report=output/"FIVE_ORIGINAL_CLIENT_DP_CENTRAL_REPORT.json"
    report.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    md=output/"FIVE_ORIGINAL_CLIENT_DP_CENTRAL_SUPERVISOR.md"
    lines=["# Original five-client DP-FedAvg versus centralized and nonprivate heads","",
           f"- **Combined epsilon across {repeats} noisy releases:** {accounting['epsilon_total_upper_bound']:.5f}",
           f"- **Delta:** {delta:.7g}; clip: {clip}; noise multiplier: {sigma}; rounds per release: {rounds}",
           "- Record-adjacency guarantee is scoped to the FIXED two-feature head input; not full raw-source MA-IDS DP.",
           "- Each original RL checkpoint remains frozen. Unknown CERT/LANL activity is not counted as normal.",
           "- Two-feature centralized/head controls are measured on exactly the same source-native test rows.",
           "","| Original client | Central head | Nonprivate FedAvg | DP mean across repeated releases |",
           "|---|---|---|---|"]
    for name in AGENTS:
        field="f1" if name in BINARY else "confirmed_coverage"
        lines.append(f"| {name} | {centralized[name]['test'][field]:.5f} | "+
                     f"{fl[name]['test'][field]:.5f} | {result['differentially_private_head_by_client'][name]['mean']:.5f} |")
    lines+=["","### Interpretation","","- The numeric comparison is binary F1 for three agents and known-positive coverage for the PU agents; do not average these metrics into one five-client F1.",
            "- This is real five-client DP-head training on original-source frozen representations; it is not native policy DP.",
            "- The original datasets are different scenarios, so this does not prove centralized whole-incident superiority.",
            "- Tested original test cohorts were previously inspected; no independently unseen claim.",""]
    md.write_text("\n".join(lines))
    print("FIVE-CLIENT DP REPORT",report,flush=True)
    print("SUPERVISOR",md,flush=True)
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=ROOT)
    p.add_argument("--central-report",type=Path,default=Path(
        "results/maids_integrated/central_question_end_to_end_v1/LATEST_REPORT.json"))
    p.add_argument("--output",type=Path)
    p.add_argument("--rounds",type=int,default=8)
    p.add_argument("--repeats",type=int,default=5)
    p.add_argument("--sigma",type=float,default=50.)
    p.add_argument("--clip",type=float,default=1.)
    p.add_argument("--rate",type=float,default=.15)
    p.add_argument("--delta",type=float,default=1e-6)
    p.add_argument("--budget",type=float,default=.01)
    p.add_argument("--max-epsilon",type=float,default=1.)
    a=p.parse_args()
    root=a.root.resolve()
    output=a.output or Path("results/maids_integrated/five_original_dp_central_v1")/(
        "run_"+dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
    run(root,a.central_report,output,a.rounds,a.repeats,a.sigma,a.clip,a.rate,a.delta,a.budget,a.max_epsilon)

if __name__=="__main__":main()
