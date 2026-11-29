"""Five-segment DP-FedAvg shared-head experiment for *real native* source exports.

Native DQN/PPO/DQN/SAC/GAT weights NEVER enter the aggregator. Five
locally held [0,1]^8 semantic risk vectors train identical logistic heads.
Primary arms: ISO_DP locally trained privately, FL_DP shared global head.

Privacy: full-batch, fixed-size, replace-one RECORD adjacency for each
segment's training matrix, L2 per-example clipping C. Mean sensitivity
<=2C/n. One Gaussian-noised private gradient / segment / round / arm.
Conservative *sequential* composition over ALL five sites and BOTH
experimental arms: rho=2 * 5 * R/(2 sigma^2), then
epsilon=rho+2sqrt(rho log(1/delta)). Does not assume disjoint populations.
Native expert training, feature encoders, validation/test labels, public n
and any unrelated releases are OUTSIDE this scoped guarantee.

This source-local in-process simulator is not five production network
segments, secure aggregation, client-level DP, or private raw-model training.
"""
from __future__ import annotations
import math
import secrets
from dataclasses import dataclass
import numpy as np

AGENTS=("traffic_monitor","behavior_analyst","file_integrity",
        "privilege_escalation","lateral_movement")
INPUT_DIM=8
RISK_ONLY_FIELDS=("local_calibrated_risk",)
FIELDS=("local_calibrated_risk","short_risk_trend","long_risk_trend",
        "uncertainty","prior_alert_rate","recent_alert_count",
        "relative_activity_deviation","eligible_observation_mask")

def ledger(rounds:int,sigma:float,delta:float=.00001,client_count:int=5,
           arms:int=2,prior_rho:float=0.) -> dict:
    if (not isinstance(rounds,int) or rounds<1 or
        not isinstance(client_count,int) or client_count!=5 or
        not isinstance(arms,int) or arms!=2 or
        not math.isfinite(sigma) or sigma<=0 or
        not 0<delta<1 or not math.isfinite(prior_rho) or prior_rho<0):
        raise ValueError("Invalid conservative five-segment DP parameters")
    releases=client_count*arms*rounds
    # Every noised update is an individual externally visible release.
    rho_new=releases/(2*sigma**2)
    rho_total=prior_rho+rho_new
    eps=rho_total+2*math.sqrt(rho_total*math.log(1/delta))
    return {"schema":"maids_five_segment_full_batch_zcdp_ledger_v1",
        "privacy_status":"WITHIN_TARGET" if eps<=1 else "OVER_BUDGET",
        "record_adjacency":"replace-one training observation in fixed-size segment",
        "client_count":client_count,"arm_count":arms,"rounds":rounds,
        "private_gradient_releases_total":releases,
        "sigma":sigma,"delta":delta,
        "rho_prior_named_releases":prior_rho,
        "rho_this_trial":rho_new,"rho_total_named_releases":rho_total,
        "epsilon_total":eps,"epsilon_target_max":1.,
        "accountant":"full-batch Gaussian zCDP; conservative sequential across sites and arms",
        "sensitivity":"2*C/n for clipped mean gradient",
        "nonprivate_scope":"original native model/encoder training, validation and test-label disclosures, and other prior mechanisms NOT included",
        "uses_secure_aggregation":False}

def sigmoid(logit):
    return 1./(1.+np.exp(-np.clip(logit,-40.,40.)))

def validated_matrix(features,labels):
    x=np.asarray(features,dtype=np.float64)
    y=np.asarray(labels,dtype=np.int64)
    if (x.ndim!=2 or x.shape[1] not in (1,INPUT_DIM) or len(x)!=len(y)
        or len(y)<2 or not np.isfinite(x).all()
        or np.any(x<0) or np.any(x>1)
        or not np.isin(y,[0,1]).all()):
        raise ValueError("Noncanonical or invalid local native-source training rows")
    if not (set(y)=={0,1}):
        raise ValueError("Local training must contain labeled benign and attack cases")
    return np.column_stack((x,np.ones(len(x)))),y.astype(float)

@dataclass
class LocalSegment:
    name:str
    _x:np.ndarray
    _y:np.ndarray
    def __init__(self,name,features,labels):
        if name not in AGENTS:raise ValueError("Unknown native specialist")
        self.name=name
        self._x,self._y=validated_matrix(features,labels)
    @property
    def count(self):
        return len(self._y)
    def private_gradient_update(self,w,clip,sigma,rate,rng):
        if clip<=0 or sigma<=0 or rate<=0:
            raise ValueError("Invalid private training operation")
        p=sigmoid(self._x@w)
        g=(p-self._y)[:,None]*self._x
        length=np.linalg.norm(g,axis=1)
        f=np.minimum(1.,clip/np.maximum(length,1e-15))
        avg=(g*f[:,None]).mean(axis=0)
        sd=2*clip*sigma/self.count
        noise=np.array([rng.gauss(0,sd) for _ in range(len(w))])
        return w-rate*(avg+noise)

def experiment(clients:dict,rounds:int=8,sigma:float=60.,
               clip:float=1.,rate:float=.1,delta:float=.00001,
               prior_rho:float=0.,rng=None):
    if set(clients)!=set(AGENTS):
        raise ValueError("Five original specialized client roles required")
    if not (math.isfinite(clip) and clip>0 and
        math.isfinite(rate) and 0<rate<=1):
        raise ValueError("Invalid clipping or learning rate")
    privacy=ledger(rounds,sigma,delta,len(clients),2,prior_rho)
    if privacy["privacy_status"]!="WITHIN_TARGET":
        raise ValueError(f"Total named DP releases exceed epsilon=1: {privacy['epsilon_total']:.6f}")
    clients=[clients[k] for k in AGENTS]
    if any(c.name!=a for c,a in zip(clients,AGENTS)):
        raise ValueError("Client identity/inference source mismatch")
    rng=secrets.SystemRandom() if rng is None else rng
    d=clients[0]._x.shape[1]
    if any(c._x.shape[1]!=d for c in clients):
        raise ValueError("Federated clients lack a compatible shared risk interface")
    global_w=np.zeros(d,dtype=float)
    isolated={c.name:np.zeros(d,dtype=float) for c in clients}
    weights=np.array([c.count for c in clients],dtype=float)
    weights/=weights.sum()
    rounds_out=[]
    for r in range(rounds):
        updates=[]
        for c in clients:
            # The FL coordinator receives only DP-private vectors.
            updates.append(c.private_gradient_update(global_w,clip,sigma,rate,rng))
        global_w=np.average(np.stack(updates),axis=0,weights=weights)
        for c in clients:
            # Each local head takes the SAME one-step private update per round.
            isolated[c.name]=c.private_gradient_update(
                isolated[c.name],clip,sigma,rate,rng)
        if not (np.isfinite(global_w).all() and
                all(np.isfinite(z).all() for z in isolated.values())):
            raise ValueError("Private training produced nonfinite model weights")
        rounds_out.append({"round":r+1,
            "fl_noised_update_count":len(clients),
            "isolated_noised_local_update_count":len(clients),
            "federated_head_parameter_count":d,
            "public_client_weights":weights.tolist(),
            "global_weight_l2":float(np.linalg.norm(global_w)),
            "epsilon_conservative_composed_to_round":ledger(
               r+1,sigma,delta,len(clients),2,prior_rho)["epsilon_total"]})
    return {"global":global_w,"isolated":isolated,
       "privacy":privacy,"rounds":rounds_out,
       "raw_client_telemetry_sent_to_coordinator":False,
       "communication":"only per-client clipped-and-noised compatible head weights",
       "limitations":["One-process simulation; not verified network-isolated edge deployments",
         "Native DQN/PPO/DQN/SAC/GAT checkpoints and their encoders are frozen, not Federated Averaged",
         "DP only on the named logistic-head training channels, plus any explicitly supplied prior rho",
         "Native model training, labels, local risk vectors and historic releases are not covered",
         "No secure aggregation. Server sees individual DP updates; not raw source records."]}

def score(w,features):
    x=np.asarray(features,dtype=np.float64)
    if x.ndim!=2 or x.shape[1]!=len(w)-1 or x.shape[1] not in (1,INPUT_DIM) or not np.isfinite(x).all() or (
        np.any(x<0) or np.any(x>1)):
        raise ValueError("Invalid native risk inputs for inference")
    return sigmoid(np.column_stack((x,np.ones(len(x))))@np.asarray(w))

def threshold(scores,truth,target_fpr=.01):
    """Conservative validation-negative threshold; NEVER read test labels."""
    s=np.asarray(scores,dtype=float)
    y=np.asarray(truth,dtype=int)
    if not 0<target_fpr<.5 or len(s)!=len(y) or not np.isin(y,[0,1]).all():
        raise ValueError("Invalid validation cut request")
    negatives=np.sort(s[y==0])
    if len(negatives)<2:raise ValueError("Insufficient benign validation records")
    # Strict > cut. For FPR<=target use at most floor(target*n) positives.
    allowed=math.floor(len(negatives)*target_fpr)
    if allowed==0:cut=float(negatives[-1])
    else:cut=float(negatives[-allowed-1])
    return cut

def confusion(scores,y,cut):
    pred=np.asarray(scores)>cut
    truth=np.asarray(y,dtype=int)
    if len(pred)!=len(truth) or not np.isin(truth,[0,1]).all():
        raise ValueError("Unknown evaluation truth")
    tp=int(np.sum(pred & (truth==1)))
    fp=int(np.sum(pred & (truth==0)))
    fn=int(np.sum((~pred)&(truth==1)))
    tn=int(np.sum((~pred)&(truth==0)))
    return {"tp":tp,"fp":fp,"fn":fn,"tn":tn,
       "n":len(truth),"positives":int(np.sum(truth)),
       "predicted_positives":int(np.sum(pred)),
       "f1":2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.,
       "recall":tp/(tp+fn) if tp+fn else None,
       "precision":tp/(tp+fp) if tp+fp else None,
       "fpr":fp/(fp+tn) if fp+tn else None}

def evaluate(models,validation,test,target_fpr=.01):
    result={}
    for agent in AGENTS:
        v=validation[agent]
        t=test[agent]
        per={}
        for arm,weights in (("isolated_dp",models["isolated"][agent]),
                            ("federated_dp",models["global"])):
            vs=score(weights,v["x"])
            cut=threshold(vs,v["y"],target_fpr)
            ts=score(weights,t["x"])
            metric=confusion(ts,t["y"],cut)
            per[arm]={"threshold_validation_only":cut,
                      "validation":confusion(vs,v["y"],cut),
                      "test":metric,
                      "test_scores":ts.tolist(),
                      "test_predictions":[int(v>cut) for v in ts]}
        f,i=per["federated_dp"]["test"],per["isolated_dp"]["test"]
        result[agent]={"isolated_dp":per["isolated_dp"],
            "federated_dp":per["federated_dp"],
            "delta_f1":f["f1"]-i["f1"],
            "delta_fpr":f["fpr"]-i["fpr"] if f["fpr"] is not None and i["fpr"] is not None else None,
            "delta_recall":f["recall"]-i["recall"] if f["recall"] is not None and i["recall"] is not None else None,
            "paired_test_events_verified_by_caller":True}
    return result
