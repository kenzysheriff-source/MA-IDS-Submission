#!/usr/bin/env python3
"""All FIVE original RL specialists: genuine native-feature supervised/PU FedAvg.

A genuinely two-input shared head learns from:
  (1) frozen RL attack-risk native score, calibrated on train background only;
  (2) an independent train-only IsolationForest anomaly score on original
      source-native feature vectors (never label-replaced or fabricated).

For source-labeled UNSW, ADFA and SILRAD, also train matched NON-RL supervised
LogisticRegression baselines on the ORIGINAL source-native training features.
CERT and LANL join both isolated and federated training through a stated
POSITIVE-UNLABELED (PU) pairwise surrogate. Unknown/unlabeled rows are NEVER
relabeled normal. On PU sources, ONLY known-attack coverage and unlabeled alert
burden are valid; binary FPR is unidentifiable.

Same head architecture, initialization, rounds, optimizer, validation budget,
and test row sets for ISO and FL.  No native RL checkpoint is retrained.
No DP privacy guarantee; no federating incompatible RL policy weights.
No shared cross-dataset incident or TTD attribution. Previously reviewed test
cohorts are EXPLORATORY, never fresh independent confirmatory evidence.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from scripts.maids_personalized_fl_v1 import fit_personalized_heads

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

AGENTS = ("traffic_monitor", "behavior_analyst", "privilege_escalation",
          "file_integrity", "lateral_movement")
BINARY = frozenset(("traffic_monitor", "privilege_escalation", "file_integrity"))
PU = frozenset(("behavior_analyst", "lateral_movement"))
SPLITS = ("train", "validation", "test")


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for part in iter(lambda: f.read(1<<20), b""):
            h.update(part)
    return h.hexdigest()


def source_records(manifest):
    """Read exact SHA256-pinned frozen source rows. No raw cross-dataset joins."""
    segments=manifest["segments"]
    result={}
    for name in AGENTS:
        if name not in segments:
            raise ValueError("Missing original frozen checkpoint-native source segment "+name)
        source=segments[name]
        group_sets={}
        id_sets={}
        splits={}
        for split in SPLITS:
            ref=source["raw_score_files"][split]
            p=Path(ref["path"])
            if not p.is_file() or sha(p)!=ref["sha256"]:
                raise ValueError(f"{name}/{split}: source-score SHA256 lineage mismatch")
            records=[]
            groups=set()
            ids=set()
            with p.open(encoding="utf-8") as f:
                for line in f:
                    if not line.strip():continue
                    row=json.loads(line)
                    identity=row["source_event_id"]
                    group=row["split_group_id"]
                    value=row["native_score"]
                    label=row["label"]
                    if not isinstance(identity,str) or identity in ids or not isinstance(group,str):
                        raise ValueError("Duplicate or malformed original native source event/group")
                    if not isinstance(value,(int,float)) or not np.isfinite(value):
                        raise ValueError("Invalid native RL score")
                    if label is not None and (type(label) is not int or label not in (0,1)):
                        raise ValueError("Invalid true binary label")
                    if name in BINARY and label not in (0,1):
                        raise ValueError("Original binary-labeled source missing genuine ground truth")
                    if name in PU and label==0:
                        raise ValueError("PU unlabeled must not be converted to verified benign")
                    ids.add(identity);groups.add(group)
                    records.append(row)
            if not records:
                raise ValueError(f"{name}/{split}: no source-native observations")
            splits[split]=records;group_sets[split]=groups;id_sets[split]=ids
        for a,b in (("train","validation"),("train","test"),("validation","test")):
            if group_sets[a]&group_sets[b] or id_sets[a]&id_sets[b]:
                raise ValueError(f"{name}: source group/ID leakage across {a}/{b}")
        for attr in ("checkpoint", "encoder_manifest", "native_inference_report"):
            item=source[attr]
            if not Path(item["path"]).is_file() or sha(item["path"])!=item["sha256"]:
                raise ValueError(f"{name}: {attr} source proof SHA256 mismatch")
        result[name]=splits
    return result


def row_index(event, prefix):
    if not event.startswith(prefix):
        raise ValueError("Source-event identity mismatch, expected "+prefix)
    try:
        i=int(event[len(prefix):])
    except ValueError as e:
        raise ValueError("Invalid original source matrix row") from e
    if i<0:raise ValueError("Negative original row index")
    return i


def resolve_original_official_unsw_settings(root, settings):
    """Select the real official UNSW pair for FROZEN original split IDs.

    A selected MA_IDS_CONFIG may point to raw UNSW 4-part data, which is a
    DIFFERENT experiment. Do not mutate user configuration or environment.
    Reconstruct only the original official pre-split adapter for this run,
    validating actual CSV schemas and source labels against every pinned row.
    """
    from scripts.resolve_existing_unsw_official_source_v1 import (
        resolve as find_official_pair, csv_schema,
    )
    cfg=settings.datasets.unsw_nb15
    configured=(cfg.train_path, cfg.test_path)
    if bool(configured[0]) != bool(configured[1]):
        raise ValueError(
            "Partial official UNSW config: both training/testing paths required "
            "(UNSW_NB15_TRAIN_PATH and UNSW_NB15_TEST_PATH). "
            "Refusing to guess an explicit missing split."
        )
    if all(configured):
        pair=[]
        for item in configured:
            p=Path(item).expanduser()
            if not p.is_absolute():p=Path(root)/p
            pair.append(p.resolve())
        provenance="EXPLICIT_CONFIG_OFFICIAL_PAIR"
    else:
        discovered=find_official_pair(Path(root))
        if discovered.get("status") not in (
            "DISCOVERED_PAIR_VALIDATED", "EXPLICIT_PAIR_VALIDATED"
        ):
            raise ValueError(
                "Original UNSW official training/testing pair unavailable: "
                +str(discovered.get("status"))+" — "+str(discovered.get("reason"))
                +". Set both UNSW_NB15_TRAIN_PATH and UNSW_NB15_TEST_PATH "
                "to your EXISTING official UNSW_NB15_training-set.csv and "
                "UNSW_NB15_testing-set.csv, or place a single verified pair "
                "under the project data/ directory. No synthetic substitute."
            )
        pair=[Path(discovered["train_path"]).resolve(),
              Path(discovered["test_path"]).resolve()]
        provenance=discovered["status"]
    for part in pair:
        if not part.is_file():
            raise ValueError("Configured original UNSW official CSV missing: "+str(part))
        ok,reason=csv_schema(part)
        if not ok:
            raise ValueError("Invalid original UNSW official CSV: "+str(part)+" — "+reason)
    selected=cfg.model_copy(update={
        "raw_parts":[],
        "train_path":str(pair[0]),
        "test_path":str(pair[1]),
    })
    nested=settings.datasets.model_copy(update={"unsw_nb15":selected})
    local=settings.model_copy(update={"datasets":nested})
    return local, {
        "status":provenance,
        "train_path":str(pair[0]),
        "test_path":str(pair[1]),
        "note":"Temporary per-run official pre-split override only; "
               "original CSV row labels checked below; encoder byte identity "
               "with original trained checkpoint is not established.",
    }


def source_features(root, agent, splits):
    """Match original source *features* by exporter-assigned source row IDs.

    Existing source score labels are independently cross-checked against
    source metadata. No faked common event IDs or synthetic joins.
    """
    if agent=="traffic_monitor":
        from ma_ids.config.settings import load_settings
        from ma_ids.datasets.unsw_nb15 import UNSWNB15Adapter
        from scipy import sparse
        settings=load_settings()
        settings,official_pair=resolve_original_official_unsw_settings(root,settings)
        bundle=UNSWNB15Adapter(settings).build()
        sources={"train":(bundle.X_train,bundle.y_train),
                 "validation":(bundle.X_val,bundle.y_val),
                 "test":(bundle.X_test,bundle.y_test)}
        arrays={}
        for split,rows in splits.items():
            X,y=sources[split]
            ix=[row_index(r["source_event_id"],f"UNSW:adapter:{split}:") for r in rows]
            if any(i>=X.shape[0] for i in ix):raise ValueError("UNSW source row out of range")
            if any(int(y[i])!=r["label"] for i,r in zip(ix,rows)):
                raise ValueError("UNSW original source truth mismatch")
            subset=X[ix]
            if sparse.issparse(subset):subset=subset.toarray()
            arrays[split]=np.asarray(subset,dtype=np.float32)
        return arrays,("UNSW original official split preprocessor features; "
                       +official_pair["status"]+"; not checkpoint-encoder byte attestation")

    if agent=="file_integrity":
        native=root/"data/silrad_processed_v1/file_focused.npz"
        with np.load(native,allow_pickle=False) as src:
            arrays={}
            for split,rows in splits.items():
                key={"train":"train","validation":"val","test":"test_overlap_excluded"}[split]
                X,y=src["X_"+key],src["y_"+key]
                ix=[row_index(r["source_event_id"],f"SILRAD:NPZ:{key}:") for r in rows]
                if any(i>=len(y) for i in ix):raise ValueError("SILRAD original row out of range")
                if any(int(y[i])!=r["label"] for i,r in zip(ix,rows)):
                    raise ValueError("SILRAD original source label mismatch")
                arrays[split]=np.asarray(X[ix],dtype=np.float32)
        return arrays,"SILRAD original processed native file-event matrix"

    if agent=="behavior_analyst":
        import pandas as pd
        from scripts.train_agent2_cert_ppo import FEATURES,features
        src=root/"data/cert_behavior_v1/behavior_windows.csv"
        frame=pd.read_csv(src,usecols=list(FEATURES)+["label_status"])
        arrays={}
        for split,rows in splits.items():
            ix=[row_index(r["source_event_id"],"CERT:source_row:") for r in rows]
            if any(i>=len(frame) for i in ix):raise ValueError("CERT source row out of range")
            chosen=frame.iloc[ix]
            for row,status in zip(rows,chosen["label_status"]):
                expected=1 if status=="confirmed_positive" else None
                if status not in ("confirmed_positive","unlabeled_background") or row["label"]!=expected:
                    raise ValueError("CERT original positive/unlabeled source truth mismatch")
            arrays[split]=np.asarray(features(chosen),dtype=np.float32)
        return arrays,"CERT original 8 daily behavior indicators (source indices, NOT genuine cross-agent incident IDs)"

    if agent=="privilege_escalation":
        import joblib
        from scripts import train_privilege_sac_ngram as native
        from scripts.prepare_adfa_splits import read_trace,fingerprint
        from scripts.evaluate_privilege_traces import load_vocabulary
        from ma_ids.integration.agent3_detector import MODEL_DIR
        frozen=json.loads((root/"data/processed/adfa_ld_frozen/split_manifest.json").read_text())
        vocab=load_vocabulary(MODEL_DIR/"vocabulary.json")
        scaler=joblib.load(MODEL_DIR/"scaler.joblib")
        lookup={}
        for k,entries in frozen["groups"].items():
            for item in entries:
                lookup["ADFA:trace:"+item["hash"]]=(k,item)
        arrays={}
        for split,rows in splits.items():
            vectors=[]
            for row in rows:
                source_split,meta=lookup[row["source_event_id"]]
                if source_split != ("val" if split=="validation" else split):
                    raise ValueError("ADFA source trace split mismatch")
                file=Path(meta["path"])
                seq=read_trace(file)
                if fingerprint(seq)!=meta["hash"] or int(meta["label"])!=row["label"]:
                    raise ValueError("ADFA native input trace/label provenance mismatch")
                windows=native.trace_windows(seq)
                if not windows:raise ValueError("Previously scored ADFA trace now has no windows")
                native_x=native.transform(windows,vocab)
                encoded=scaler.transform(native_x).astype(np.float32)
                vectors.append(np.mean(encoded,axis=0))
            arrays[split]=np.asarray(vectors,dtype=np.float32)
        return arrays,"ADFA original frozen-vocabulary scaled syscall ngram windows, train-time trace mean summary"

    if agent=="lateral_movement":
        import pandas as pd
        from scripts.train_lanl_a3c import FEATURE_COLUMNS
        src=root/"data/lanl_agent5_v1/a3c_observations.csv"
        targets={}
        for split,rows in splits.items():
            for i,row in enumerate(rows):
                key=row_index(row["source_event_id"],"LANL:csv_row:")
                if key in targets:raise ValueError("LANL source index crossed partitions")
                targets[key]=(split,i,row)
        found={split:[None]*len(rows) for split,rows in splits.items()}
        cursor=0
        cols=list(FEATURE_COLUMNS)+["day","label_status"]
        for block in pd.read_csv(src,usecols=cols,chunksize=25000):
            # Only actual selected source rows; do not reconstruct other source IDs.
            wanted=[k for k in targets if cursor<=k<cursor+len(block)]
            for k in wanted:
                split,index,row=targets.pop(k)
                rec=block.iloc[k-cursor]
                day=int(rec["day"])
                allowed={"train":(8,13),"validation":(14,21),"test":(22,57)}[split]
                if not allowed[0]<=day<=allowed[1]:
                    raise ValueError("LANL source day split changed")
                status=str(rec["label_status"])
                true_label=1 if status=="known_redteam" else None
                if status not in ("known_redteam","unlabeled") or row["label"]!=true_label:
                    raise ValueError("LANL original positive/unlabeled source truth mismatch")
                found[split][index]=rec.loc[list(FEATURE_COLUMNS)].to_numpy(dtype=np.float32)
            cursor+=len(block)
            if not targets:break
        if targets or any(any(v is None for v in found[sp]) for sp in SPLITS):
            raise ValueError("Missing source-native LANL feature rows")
        return {sp:np.asarray(found[sp],dtype=np.float32) for sp in SPLITS},(
            "LANL original 44 GAT-conditioned graph observation features; day-disjoint source partitions")
    raise ValueError("Unknown specialist "+agent)


def risk_rank(train_reference, scores):
    baseline=np.sort(np.asarray(train_reference,dtype=float))
    values=np.asarray(scores,dtype=float)
    if len(baseline)<4 or not np.isfinite(baseline).all() or not np.isfinite(values).all():
        raise ValueError("Need finite TRAIN-only background score distribution")
    return ((np.searchsorted(baseline,values,side="right")+.5)/(len(baseline)+1)).astype(float)


def prepare_client(name,splits,original_features,seed=42):
    """Train original-feature non-RL baseline and unsupervised second FL feature.

    Original RL native scores stay completely frozen; no test labels enter
    training features, cutoffs, quantiles or model hyperparameter selection.
    """
    mode="BINARY" if name in BINARY else "PU"
    y={sp:np.asarray([r["label"] for r in splits[sp]],dtype=object) for sp in SPLITS}
    if mode=="BINARY":
        if any(set(y[sp].tolist())!={0,1} for sp in ("train","validation","test")):
            raise ValueError(f"{name}: true binary source labels incomplete")
        bg=(y["train"]==0)
    else:
        if any(any(k not in (None,1) for k in values) for values in y.values()):
            raise ValueError("Unlabeled PU records cannot be called benign")
        if not np.any(y["train"]==1) or not np.any(y["train"]==None):
            raise ValueError(f"{name}: known positives and unlabeled are required for train PU contrast")
        if not np.any(y["validation"]==None) or not np.any(y["test"]==None):
            raise ValueError(f"{name}: validation and test require original unlabeled observations")
        bg=(y["train"]==None)
    X={}
    for sp in SPLITS:
        values=np.asarray(original_features[sp],dtype=np.float32)
        if values.ndim!=2 or values.shape[0]!=len(y[sp]) or not np.isfinite(values).all():
            raise ValueError(f"{name}: source-native feature vectors invalid or not aligned")
        X[sp]=values
    if len(X["train"][bg])<8:raise ValueError("Insufficient train-only background observations")
    scaler=StandardScaler().fit(X["train"][bg])
    transformed={sp:scaler.transform(X[sp]).astype(np.float32) for sp in SPLITS}
    anomaly=IsolationForest(n_estimators=64,max_samples=min(256,int(bg.sum())),
                            random_state=seed,n_jobs=1)
    anomaly.fit(transformed["train"][bg])
    anomaly_score={sp:-anomaly.decision_function(transformed[sp]) for sp in SPLITS}
    train_bg_anomaly=anomaly_score["train"][bg]
    scores={sp:np.asarray([r["native_score"] for r in splits[sp]],dtype=float)
            for sp in SPLITS}
    native_bg=scores["train"][bg]
    features={}
    for sp in SPLITS:
        features[sp]=np.stack((risk_rank(native_bg,scores[sp]),
                               risk_rank(train_bg_anomaly,anomaly_score[sp])),axis=1)
    if mode=="BINARY":
        nonrl=LogisticRegression(max_iter=600,solver="liblinear",
                                 class_weight="balanced",random_state=seed)
        nonrl.fit(transformed["train"],y["train"].astype(int))
        baseline={sp:nonrl.predict_proba(transformed[sp])[:,1] for sp in SPLITS}
        baseline_name="supervised_train_only_balanced_logistic"
    else:
        baseline={sp:risk_rank(train_bg_anomaly,anomaly_score[sp]) for sp in SPLITS}
        baseline_name="unsupervised_train_only_isolation_forest"
    return {"agent":name,"mode":mode,
            "X":features,"Y":y,"RL":scores,"BASELINE":baseline,
            "baseline_name":baseline_name,
            "source_feature_dimensions":int(X["train"].shape[1]),
            "rl_and_anomaly_dimensions":2,
            "train_positive_count":int((y["train"]==1).sum()),
            "train_verified_benign_count":int((y["train"]==0).sum()),
            "train_unknown_count":int((y["train"]==None).sum())}


def sigmoid(z):
    return 1/(1+np.exp(-np.clip(z,-30,30)))


def predict(w,x):
    x=np.asarray(x,dtype=float)
    return sigmoid(x@w[:2]+w[2])


def client_gradient(w,c):
    x=np.asarray(c["X"]["train"],dtype=float)
    y=c["Y"]["train"]
    if c["mode"]=="BINARY":
        truth=y.astype(float)
        npos=int((truth==1).sum()); nneg=int((truth==0).sum())
        if not npos or not nneg:raise ValueError("Binary train labels missing")
        weights=np.where(truth==1,len(y)/(2*npos),len(y)/(2*nneg))
        grad=np.column_stack((x,np.ones(len(x)))).T@((predict(w,x)-truth)*weights)/len(y)
    else:
        pos=x[y==1];unl=x[y==None]
        if not len(pos) or not len(unl):
            raise ValueError("PU training lacks true positives or unlabeled")
        # Explicit positive-unlabeled CONTRASTIVE surrogate, not binary BCE
        # with unlabeled misclassified as benign. The bias has no gradient.
        difference=np.mean(pos,axis=0)-np.mean(unl,axis=0)
        factor=float(sigmoid(-difference@w[:2]))
        grad=np.array([-factor*difference[0],-factor*difference[1],0.])
    norm=np.linalg.norm(grad)
    if norm>2.:grad*=2./norm # deterministic stabilization; NO differential privacy
    return grad


def fit_heads(clients,rounds=80,rate=.15):
    if len(clients)<2 or rounds<1 or not 0<rate<=1:
        raise ValueError("Need >=2 genuine clients and valid optimizer settings")
    start=np.array([.01,.01,0.],dtype=float)
    global_w=start.copy()
    local={name:start.copy() for name in clients}
    # Avoid allowing a large cohort to swamp the smaller source-native role.
    weights=np.sqrt([len(c["Y"]["train"]) for c in clients.values()])
    weights=weights/weights.sum()
    def descent(w,client):
        updated=w-rate*client_gradient(w,client)
        updated[:2]=np.maximum(updated[:2],0.)
        return updated
    for _ in range(rounds):
        updates=[descent(global_w,client) for client in clients.values()]
        global_w=np.average(np.stack(updates),axis=0,weights=weights)
        for name,client in clients.items():
            local[name]=descent(local[name],client)
    return {"isolated":local,"federated":global_w}


def choose_cutoff(scores,truth,mode,validation_budget=.01):
    """Exact, validation-only ranking decision under FPR/alert-budget cap."""
    scores=np.asarray(scores,dtype=float)
    labels=np.asarray(truth,dtype=object)
    if not len(scores) or not np.isfinite(scores).all() or not 0<=validation_budget<1:
        raise ValueError("Invalid validation scores or budget")
    ordinary=labels==0 if mode=="BINARY" else labels==None
    positive=labels==1
    if not np.any(ordinary):
        raise ValueError("No verified negative or unlabeled validation control")
    order=np.argsort(-scores,kind="stable")
    sorted_scores=scores[order]
    pos=positive[order]
    controls=ordinary[order]
    hits=np.cumsum(pos); alarms=np.cumsum(controls)
    distinct=np.r_[np.flatnonzero(sorted_scores[:-1]!=sorted_scores[1:]),
                   len(scores)-1]
    valid=distinct[alarms[distinct]/int(ordinary.sum())<=validation_budget+1e-12]
    if not len(valid):
        return float(np.inf),{"status":"NO_VALID_NONZERO_ALERT_POLICY",
                              "validation_target":validation_budget}
    best=None
    best_cut=float(np.inf)
    for j in valid:
        tp=int(hits[j]);fp=int(alarms[j]);fn=int(positive.sum())-tp
        if mode=="BINARY":
            utility=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.
        else:
            utility=tp
        rank=(utility,-fp,float(sorted_scores[j]))
        if best is None or rank>best:
            best=rank
            best_cut=float(np.nextafter(sorted_scores[j],-np.inf))
    return best_cut,{"status":"VALIDATION_ONLY_CUTOFF",
                     "validation_target":validation_budget,
                     "validation_known_positive_count":int(positive.sum()),
                     "validation_control_count":int(ordinary.sum()),
                     "control_type":"verified_benign" if mode=="BINARY" else "unlabeled_unknown_not_benign"}


def evaluate_scores(scores,y,cut,mode):
    scores=np.asarray(scores,dtype=float);labels=np.asarray(y,dtype=object)
    alert=scores>cut
    known=labels==1
    normal=labels==0 if mode=="BINARY" else labels==None
    tp=int((alert&known).sum())
    fn=int((~alert&known).sum())
    alerts=int((alert&normal).sum())
    clear=int((~alert&normal).sum())
    if mode=="BINARY":
        return {"status":"SOURCE_LABELED_BINARY",
                "tp":tp,"fn":fn,"fp":alerts,"tn":clear,
                "f1":2*tp/(2*tp+alerts+fn) if 2*tp+alerts+fn else 0.,
                "precision":tp/(tp+alerts) if tp+alerts else None,
                "recall":tp/(tp+fn) if tp+fn else None,
                "fpr":alerts/(alerts+clear) if alerts+clear else None,
                "test_count":len(labels)}
    return {"status":"POSITIVE_UNLABELED_NO_FPR",
            "confirmed_positives":tp+fn,
            "confirmed_detected":tp,
            "confirmed_coverage":tp/(tp+fn) if tp+fn else None,
            "unlabeled_count":alerts+clear,
            "unlabeled_alerts":alerts,
            "unlabeled_alert_fraction_not_fpr":alerts/(alerts+clear) if alerts+clear else None,
            "test_count":len(labels),
            "fpr":None,"f1":None}


def evaluate_client(client,heads,budget=.01,personalized=None):
    y=client["Y"]
    arms={
        "original_frozen_RL":client["RL"],
        "non_RL_source_baseline":client["BASELINE"],
        "isolated_two_feature_head":{sp:predict(heads["isolated"][client["agent"]],client["X"][sp]) for sp in SPLITS},
        "federated_two_feature_head":{sp:predict(heads["federated"],client["X"][sp]) for sp in SPLITS},
    }
    if personalized is not None:
        name=client["agent"]
        arms["isolated_matched_updates_head"]={
            sp:predict(personalized["isolated_matched_updates"][name],client["X"][sp])
            for sp in SPLITS}
        arms["personalized_fedavg_head"]={
            sp:predict(personalized["personalized_fedavg"][name],client["X"][sp])
            for sp in SPLITS}
    result={"agent":client["agent"],"supervision":client["mode"],
            "non_rl_baseline":client["baseline_name"],
            "feature_dimensions":{"original_source":client["source_feature_dimensions"],
                                  "federated_head_input":2},
            "training_counts":{
                "known_positive":client["train_positive_count"],
                "known_benign":client["train_verified_benign_count"],
                "unknown_unlabeled":client["train_unknown_count"]},
            "arms":{}}
    for name,scores in arms.items():
        cutoff,threshold_status=choose_cutoff(scores["validation"],y["validation"],
                                             client["mode"],budget)
        test_metrics=evaluate_scores(scores["test"],y["test"],cutoff,client["mode"])
        if client["mode"]=="BINARY":
            true_binary=y["test"].astype(int)
            test_metrics["roc_auc"]=(float(roc_auc_score(true_binary,scores["test"]))
                                     if len(np.unique(true_binary))==2 else None)
            test_metrics["average_precision"]=(float(average_precision_score(true_binary,scores["test"]))
                                               if len(np.unique(true_binary))==2 else None)
        result["arms"][name]={
            "cutoff_source":"validation_only_original_source",
            "cutoff":float(cutoff) if np.isfinite(cutoff) else "NO_ALERT",
            "threshold_evidence":threshold_status,
            "test":test_metrics}
    isom=result["arms"]["isolated_two_feature_head"]["test"]
    flm=result["arms"]["federated_two_feature_head"]["test"]
    if client["mode"]=="BINARY":
        result["federated_minus_isolated"]={
            "delta_f1":flm["f1"]-isom["f1"],
            "delta_fpr":flm["fpr"]-isom["fpr"],
            "delta_recall":flm["recall"]-isom["recall"],
            "f1_improved_without_fpr_increase":bool(
                flm["f1"]>isom["f1"] and flm["fpr"]<=isom["fpr"])}
    else:
        v1=flm["confirmed_coverage"];v2=isom["confirmed_coverage"]
        result["federated_minus_isolated"]={
            "coverage_change":v1-v2 if v1 is not None and v2 is not None else None,
            "unlabeled_alert_fraction_change":(
                flm["unlabeled_alert_fraction_not_fpr"]-isom["unlabeled_alert_fraction_not_fpr"]),
            "fpr_unmeasurable_due_to_unlabeled_truth":True}
    if personalized is not None:
        control=result["arms"]["isolated_matched_updates_head"]["test"]
        member=result["arms"]["personalized_fedavg_head"]["test"]
        result["personalization_selection"]=personalized["selection"][client["agent"]]
        if client["mode"]=="BINARY":
            result["personalized_minus_matched_isolated"]={
                "delta_f1":member["f1"]-control["f1"],
                "delta_recall":member["recall"]-control["recall"],
                "delta_fpr":member["fpr"]-control["fpr"],
                "fl_improves_f1_without_higher_fpr_or_lower_recall":bool(
                    member["f1"]>control["f1"] and
                    member["fpr"]<=control["fpr"] and
                    member["recall"]>=control["recall"]),
                "claim_confirmed_on_new_holdout":False,
            }
        else:
            result["personalized_minus_matched_isolated"]={
                "delta_confirmed_positive_coverage":(
                    member["confirmed_coverage"]-control["confirmed_coverage"]),
                "delta_unlabeled_alert_fraction_not_fpr":(
                    member["unlabeled_alert_fraction_not_fpr"]-
                    control["unlabeled_alert_fraction_not_fpr"]),
                "verified_benign_fpr_available":False,
                "claim_confirmed_on_new_holdout":False,
            }
    return result


def run(root,export_report,output,rounds=80,budget=.01):
    root=Path(root).resolve()
    export_report=Path(export_report)
    if not export_report.is_absolute():export_report=root/export_report
    output=Path(output)
    if not output.is_absolute():output=root/output
    if output.exists():raise FileExistsError("Refusing to overwrite an original multi-feature experiment")
    if not 0<budget<=.05:raise ValueError("Validation budget must be in (0,0.05]")
    manifest=json.loads(export_report.read_text(encoding="utf-8"))
    if manifest.get("schema")!="maids_five_frozen_native_score_export_v1":
        raise ValueError("Unknown original-five frozen source export schema")
    rows=source_records(manifest)
    prepared={}
    failures={}
    source_provenance={}
    for idx,name in enumerate(AGENTS):
        try:
            print("PREPARE ORIGINAL",name,"binary" if name in BINARY else "positive-unlabeled",flush=True)
            original_features,lineage=source_features(root,name,rows[name])
            prepared[name]=prepare_client(name,rows[name],original_features,seed=700+idx)
            source_provenance[name]={"source_feature_lineage":lineage,
                                      "model":manifest["segments"][name]["checkpoint"],
                                      "native_export_report_sha256":sha(export_report)}
        except Exception as exc:
            failures[name]={"status":"SOURCE_FEATURE_OR_TRAIN_TRUTH_BLOCKED",
                            "exception":type(exc).__name__,"reason":str(exc)}
            print("BLOCKED",name,type(exc).__name__,str(exc),flush=True)
    if len(prepared)<2:
        study={"schema":"maids_all_five_original_multifeature_fl_pu_v1",
               "status":"BLOCKED_INSUFFICIENT_ORIGINAL_CLIENTS",
               "eligible_clients":list(prepared),"failed_clients":failures,
               "five_agent_fl_training_complete":False,
               "central_hypothesis_proven":False}
    else:
        heads=fit_heads(prepared,rounds)
        personal=fit_personalized_heads(prepared,heads,budget,steps=40,rate=.15)
        measured={}
        for name,client in prepared.items():
            measured[name]=evaluate_client(client,heads,budget,personalized=personal)
            iso=measured[name]["arms"]["isolated_two_feature_head"]["test"]
            fed=measured[name]["arms"]["federated_two_feature_head"]["test"]
            control=measured[name]["arms"]["isolated_matched_updates_head"]["test"]
            personalized_test=measured[name]["arms"]["personalized_fedavg_head"]["test"]
            if name in BINARY:
                print(name,"BINARY",f"ISO F1={iso['f1']:.4f} FPR={iso['fpr']:.4f}",
                      f"FL F1={fed['f1']:.4f} FPR={fed['fpr']:.4f}",
                      f"ISO-EQ F1={control['f1']:.4f} FPR={control['fpr']:.4f}",
                      f"pFL F1={personalized_test['f1']:.4f} FPR={personalized_test['fpr']:.4f}",flush=True)
            else:
                print(name,"PU",
                      f"ISO confirmed-coverage={iso['confirmed_coverage']}",
                      f"FL confirmed-coverage={fed['confirmed_coverage']}",
                      f"ISO-EQ coverage={control['confirmed_coverage']}",
                      f"pFL coverage={personalized_test['confirmed_coverage']}",
                      "FPR=NOT_DEFINED_FOR_UNLABELED",flush=True)
        completed=set(prepared)==set(AGENTS)
        study={"schema":"maids_all_five_original_multifeature_fl_pu_v1",
               "status":"ALL_FIVE_ORIGINAL_NONPRIVATE_MULTIFEATURE_FL_EVALUATED"
                  if completed else "PARTIAL_ORIGINAL_MULTIFEATURE_FL",
               "training_method":"shared two-feature nonprivate FedAvg, isolated same-sized two-feature heads",
               "source_mode":"separate original source-native benchmarks; no same-attack identification",
               "eligible_clients":list(prepared),
               "failed_clients":failures,
               "five_agent_fl_training_complete":completed,
               "five_agent_binary_fpr_demonstrated":False,
               "federated_original_rl_policy_weights":False,
               "privacy_status":"NONPRIVATE_NO_DP_CLAIM",
               "original_rl_vs_non_rl_training_budget_matched":False,
               "original_rl_vs_non_rl_causal_algorithm_attribution_proven":False,
               "matched_test_events_within_agent":True,
               "head_coefficients":{"federated":heads["federated"].tolist(),
                                    "isolated":{name:w.tolist() for name,w in heads["isolated"].items()}},
               "global_training_rounds":rounds,
               "personalized_training_complete":True,
               "personalized_selection_source":"validation_only",
               "personalized_control_same_extra_local_steps":40,
               "personalized_model_hyperparameters_selected_on_test":False,
               "personalization_details":personal["selection"],
               "personalized_coefficients":{
                   name:personal["personalized_fedavg"][name].tolist() for name in prepared},
               "isolated_equal_budget_coefficients":{
                   name:personal["isolated_matched_updates"][name].tolist() for name in prepared},
               "target_validation_control_alert_fraction":budget,
               "original_source_lineage":source_provenance,
               "per_agent":measured,
               "central_hypothesis_proven":False,
               "scientific_conclusion":"EXPLORATORY_ONLY_NOT_CONFIRMED",
               "test_outcomes_previously_inspected":True,
               "limitations":[
                 "Frozen RL scores and independent train-background anomaly scores are the only global head inputs",
                 "Non-RL supervised comparators use original TRAIN source labels for the three binary clients only",
                 "Non-RL comparators train on capped selected original TRAIN records; pretrained native RL checkpoint training budgets differ, so causal RL algorithm superiority is not established",
                 "CERT and LANL participate with confirmed-positive vs unlabeled PU contrast; unlabeled never means verified benign",
                 "CERT and LANL FPR and F1 are UNDEFINED; compare known-positive coverage and unlabeled alert burden",
                 "Case-control source subsampling cannot estimate deployment prevalence or total alert volume",
                 "Source-derived UNSW/CERT encoders are not proven byte-identical to the original training encoders",
                 "Earlier test cohorts were inspected before this experiment; fresh independent holdout required for scientific confirmation",
                 "FedAvg shares only scalar-head updates, not DQN/PPO/SAC/actor-critic native checkpoint weights",
                 "Personalized FedAvg shares a two-feature head, locally refines under FedProx and chooses proximal strength using validation, versus isolated with equal local steps",
                 "Personalized head validation choices on already reviewed cohorts are exploratory; no genuinely new independent cohort supplied",
                 "No DP privacy release or shared original attack episode timing is demonstrated",
               ]}
    output.mkdir(parents=True,exist_ok=False)
    dest=output/"FINAL_FIVE_ORIGINAL_MULTIFEATURE_FL_PU.json"
    dest.write_text(json.dumps(study,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print("FIVE ORIGINAL MULTIFEATURE FL:",study["status"],flush=True)
    print("ELIGIBLE AGENTS:",",".join(study["eligible_clients"]),flush=True)
    print("FIVE-AGENT CENTRAL HYPOTHESIS PROVEN: False",flush=True)
    print("REPORT:",dest,flush=True)
    return study


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=ROOT)
    parser.add_argument("--source-report",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--rounds",type=int,default=80)
    parser.add_argument("--validation-control-budget",type=float,default=.01)
    a=parser.parse_args()
    run(a.root,a.source_report,a.output,a.rounds,a.validation_control_budget)


if __name__=="__main__":
    main()
