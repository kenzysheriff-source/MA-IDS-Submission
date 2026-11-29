"""Simulated two-client, record-level DP federated training for AIT-LDS.

A real DP Gaussian mechanism is applied to *each client's*
full-batch per-example-clipped logistic gradients before any client
update is visible to the coordinator. No train rows are returned by
the client API. The Gaussian noise is drawn from SystemRandom.
Adjacency: REPLACE ONE record within a public fixed-size client.
For an L2-clipped per-example gradient C, average sensitivity is
2*C/n; noise std is sigma*(2*C/n).
Full participation, one noisy update/client/round: zCDP rho per
client round=1/(2 sigma**2), composed over R rounds. Converting
zCDP to (eps,delta)-DP gives eps=rho+2*sqrt(rho*ln(1/delta)).
This bound is deliberately conservative (no privacy amplification).
Client sizes, client identities and labels of held-out validation
and test sets are considered public in this experimental analysis.

This trains a NEW logistic model on log-window features; it is NOT
federated RL, not native MA-IDS five-specialist training, not secure
aggregation or client-level DP.
"""
from __future__ import annotations
import math
import secrets
import numpy as np
from ma_ids.experiments.ait_lds_rl_views_v1 import NAMES,KEYS

def vectorize(rows):
    x=[]
    for row in rows:
        vals=[]
        for name in NAMES:
            if name not in row["features"] or name not in row["available"]:
                raise ValueError("Missing actual AIT log-observation perspective")
            feats=row["features"][name]
            if len(feats)!=len(KEYS[name]):raise ValueError("Wrong feature schema")
            if not row["available"][name] and any(v!=0 for v in feats):
                raise ValueError("Unavailable perspectives must abstain")
            vals.extend(float(v) for v in feats)
            vals.append(float(row["available"][name]))
        x.append(vals+[1.])  # bias is a trainable coefficient
    a=np.asarray(x,dtype=np.float64)
    if a.ndim!=2 or a.shape[1]!=sum(len(KEYS[n])+1 for n in NAMES)+1:
        raise ValueError("Invalid centralized or local matrix")
    if not np.isfinite(a).all():raise ValueError("Nonfinite feature")
    return a

def labels(rows):
    y=np.asarray([r["y"] for r in rows],dtype=np.float64)
    if not np.isin(y,[0.,1.]).all():raise ValueError("Nonbinary label")
    return y

def sigmoid(z):
    return 1./(1.+np.exp(-np.clip(z,-40.,40.)))

def gradients(w,x,y,positive_weight=10.):
    if x.ndim!=2 or len(x)!=len(y):raise ValueError("Invalid client data")
    p=sigmoid(x@w)
    weight=np.where(y==1.,positive_weight,1.)
    return (p-y)[:,None]*x*weight[:,None]

def clipped_mean(g,clip):
    if clip<=0:raise ValueError("Clipping must be positive")
    lengths=np.linalg.norm(g,axis=1)
    factor=np.minimum(1.,clip/np.maximum(lengths,1.e-15))
    return np.mean(g*factor[:,None],axis=0)

def epsilon_zcdp(rounds,sigma,delta,release_count=1):
    if rounds<1 or release_count<1 or sigma<=0 or not 0<delta<1:
        raise ValueError("Invalid privacy parameters")
    rho=rounds*release_count/(2.*sigma*sigma)
    return {"rho":rho,"epsilon":rho+2*math.sqrt(rho*math.log(1/delta)),
        "delta":delta,"rounds":rounds,"releases":release_count,
        "sigma":sigma,
        "adjacency":"replace-one record in a fixed-size client",
        "privacy":"record-level per client; not user/client level",
        "accountant":"zCDP Gaussian mechanism, full-batch, no subsampling amplification"}

class LocalClient:
    """Actual client-side matrix is encapsulated; coordinator sees only updates."""
    def __init__(self,rows):
        self._x=vectorize(rows)
        self._y=labels(rows)
        self.n=len(rows)
        if self.n<2:raise ValueError("Client with insufficient records")
    def noisy_update(self,w,clip,sigma,rate,private_rng):
        g=gradients(w,self._x,self._y)
        avg=clipped_mean(g,clip)
        # With replacement adjacency, sensitivity of average clipped
        # gradient is <= 2C/n, regardless of label/feature values.
        noise_std=sigma*2.*clip/self.n
        noise=np.asarray([private_rng.gauss(0.,noise_std)
                          for _ in range(len(w))],dtype=float)
        # The server sees ONLY this noised model update, never g or avg.
        return w-rate*(avg+noise)
    def non_private_update(self,w,clip,rate):
        return w-rate*clipped_mean(
            gradients(w,self._x,self._y),clip)

def fedavg(clients,rounds=8,clip=1.,sigma=30.,rate=.2,private=True):
    if len(clients)<2:raise ValueError("Federation needs >=2 separate clients")
    if not 0<rate<5 or clip<=0 or sigma<=0 or rounds<1:
        raise ValueError("Invalid FL parameters")
    dim=clients[0]._x.shape[1]
    if any(c._x.shape[1]!=dim for c in clients):
        raise ValueError("Incompatible client feature schema")
    weights=np.asarray([c.n for c in clients],dtype=float)
    weights/=weights.sum()
    w=np.zeros(dim,dtype=float)
    secure_random=secrets.SystemRandom()
    transcript=[]
    for r in range(rounds):
        old=w.copy()
        updates=[]
        for c in clients:
            updated=(c.noisy_update(old,clip,sigma,rate,secure_random) if private
                     else c.non_private_update(old,clip,rate))
            updates.append(updated)
        w=np.average(np.asarray(updates),axis=0,weights=weights)
        if not np.isfinite(w).all():raise ValueError("Federation diverged")
        transcript.append({"round":r+1,
            "submitted_model_updates":len(updates),
            "client_to_coordinator_bytes":len(updates)*dim*8,
            "coordinator_to_clients_bytes":len(updates)*dim*8,
            "global_update_l2_norm":float(np.linalg.norm(w-old))})
    return w,transcript

def centralized_nonprivate(rows,rounds=8,clip=1.,rate=.2):
    x=vectorize(rows)
    y=labels(rows)
    w=np.zeros(x.shape[1],dtype=float)
    for _ in range(rounds):
        w-=rate*clipped_mean(gradients(w,x,y),clip)
    return w

def evaluate(w,validation,test,target_fpr=.01):
    from ma_ids.experiments.ait_lds_centralized_matched_v1 import (
        conservative_threshold,confusion)
    if not 0<target_fpr<.5:raise ValueError("Invalid target FPR")
    v=sigmoid(vectorize(validation)@w)
    t=sigmoid(vectorize(test)@w)
    yv=labels(validation).astype(int)
    yt=labels(test).astype(int)
    cut=conservative_threshold(v[yv==0],target_fpr)
    return {"threshold_validation_only":cut,
        "validation":confusion(yv,v,cut),
        "test":confusion(yt,t,cut),
        "test_windows":len(test),
        "test_positive_windows":int(yt.sum()),
        "test_negative_windows":int((1-yt).sum())}

def study(train_by_host,validation,test,rounds=8,clip=1.,sigma=30.,
          rate=.2,delta=1e-5,target_fpr=.01,release_count=1):
    if len(train_by_host)<2:
        raise ValueError("Need at least two independent training hosts")
    clients=[LocalClient(train_by_host[h]) for h in sorted(train_by_host)]
    if not {0.,1.}.issubset(set(np.concatenate([c._y for c in clients]))):
        raise ValueError("Federated training population needs both real attack and benign windows")
    if not all(0. in set(c._y) for c in clients):
        raise ValueError("Each training host needs real benign windows")
    privacy=epsilon_zcdp(rounds,sigma,delta,release_count)
    baseline,baseline_trace=fedavg(clients,rounds,clip,sigma,rate,private=False)
    private,dp_trace=fedavg(clients,rounds,clip,sigma,rate,private=True)
    central=centralized_nonprivate(
        [r for h in sorted(train_by_host) for r in train_by_host[h]],
        rounds,clip,rate)
    output={
      "schema":"maids_ait_real_gaussian_record_dp_fedavg_logistic_v1",
      "status":"ACTUAL_NOISY_CLIENT_GRADIENTS_WITH_CONSERVATIVE_ZCDP_ACCOUNTANT",
      "training_method":"supervised full-batch logistic SGD, not federated RL",
      "training_clients":len(clients),
      "training_client_rows_public_sizes":[c.n for c in clients],
      "train_features":"Five NEW DQN perspective feature families and source masks",
      "telemetry_families_independent":3,
      "noise_rng":"secrets.SystemRandom (unseeded OS-derived entropy)",
      "privacy_guarantee_scope":"Only DP FedAvg client gradients and weights; not nondp experimental controls or metadata.",
      "private_per_round_sensitivity":"replace-one: 2*clip/client_n",
      "privacy_accounting":privacy,
      "privacy_target_epsilon_leq_one":privacy["epsilon"]<=1.,
      "coordinator_raw_training_records_received":0,
      "coordinator_receives":"Only noised per-client model updates (DP arm); local-only feature matrices never submitted.",
      "dp_federated":evaluate(private,validation,test,target_fpr),
      "nondp_federated":evaluate(baseline,validation,test,target_fpr),
      "nondp_centralized_logistic":evaluate(central,validation,test,target_fpr),
      "dp_trace":dp_trace,
      "nondp_federated_trace":baseline_trace,
      "limitations":[
        "Simulated client isolation inside one process; not deployed distributed federation.",
        "No secure aggregation, client-level DP, user-level DP or privacy of public client sizes.",
        "Differential privacy applies to training updates; centralized control is deliberately non-private.",
        "Two training hosts, extremely few attack-positive test windows, preinspected campaign.",
        "No RL training in this study and not the original five native MA-IDS policies.",
        "Single unseeded cryptographically randomized DP run per label; DP variance not characterized.",
        "No proof DP preserves detection performance until real held-out results are examined.",
      ]
    }
    return output
