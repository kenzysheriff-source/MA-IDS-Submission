"""Record-DP private scaler plus supervised DP-FedAvg on AIT-LDS windows.

Training records remain inside each simulated client. Two independent
Gaussian vector queries/client release bounded feature sums and squared
sums; one scaler is shared across both labels. Each subsequent
full-batch client gradient is per-record L2 clipped BEFORE adding noise.
Adjacency: replace one fixed-size client row, public client sizes.
No pooled nonprivate training statistics are released.
Not native RL federation, secure aggregation, or user-level DP.
"""
from __future__ import annotations
import math
import secrets
import numpy as np
from ma_ids.experiments.ait_lds_dp_federated_v1 import (
    vectorize,labels,gradients,clipped_mean,sigmoid)


def bounded(raw):
    a=np.asarray(raw,dtype=np.float64)
    if a.ndim!=2 or a.shape[1]<2 or not np.isfinite(a).all():
        raise ValueError("Invalid raw features")
    # Public deterministic transform: all dimensions except bias in [-1,1].
    x=np.tanh(np.arcsinh(a[:,:-1])/3.0)
    if not np.isfinite(x).all() or np.abs(x).max()>1.:
        raise ValueError("Invalid bounded matrix")
    return x


def privacy_ledger(rounds,sigma_scaler,sigma_gradient,delta,n_labels):
    if (rounds<1 or n_labels<1 or sigma_scaler<=0 or
            sigma_gradient<=0 or not 0<delta<1):
        raise ValueError("Invalid privacy values")
    # A per-client Gaussian SUM vector [-1,1]^d has replace-one
    # L2 sensitivity <=2sqrt(d). A squared-sum in [0,1]^d: <=sqrt(d).
    # Both use Gaussian noise= sigma_scaler * respective sensitivity.
    # Two such releases per client: rho=1/sigma_scaler^2.
    # Per-client gradient sensitivity 2C/n with Gaussian multiplier
    # sigma_gradient, per round per label: rho=1/(2*sigma_gradient^2).
    # Disjoint clients compose in parallel; labels/rounds sequentially.
    stats=1./(sigma_scaler**2)
    updates=n_labels*rounds/(2.*sigma_gradient**2)
    rho=stats+updates
    return {
        "rho_scaler":stats,"rho_gradients":updates,"rho_total":rho,
        "epsilon":rho+2.*math.sqrt(rho*math.log(1./delta)),
        "delta":delta,"rounds_per_label":rounds,
        "number_of_label_models":n_labels,
        "sigma_scaler":sigma_scaler,"sigma_gradient":sigma_gradient,
        "adjacency":"replace-one 5min window in fixed-size client",
        "client_composition":"parallel across disjoint training hosts",
        "release_composition":"sequential scaler and all model updates",
        "accountant":"Gaussian zCDP without subsampling amplification"}


def gaussian(rng,d,sd):
    return np.array([rng.gauss(0.,sd) for _ in range(d)],dtype=float)


class PrivateClient:
    def __init__(self,rows_by_label):
        if not rows_by_label:raise ValueError("No client rows")
        self._features={}
        self._labels={}
        for label,rows in rows_by_label.items():
            self._features[label]=bounded(vectorize(rows))
            self._labels[label]=labels(rows)
        features=list(self._features.values())
        if any(x.shape!=features[0].shape or
               not np.array_equal(x,features[0]) for x in features[1:]):
            raise ValueError("Labels cannot share DP scaler: distinct source windows")
        if len(features[0])<2:raise ValueError("Too few client windows")
        self.x=features[0]
        self.n=len(self.x)
        self.d=self.x.shape[1]
    def private_stats(self,sigma,rng):
        d=self.d
        # Each client returns TWO noised vectors, not raw sums.
        return (
            self.x.sum(axis=0)+gaussian(rng,d,sigma*2.*math.sqrt(d)),
            (self.x**2).sum(axis=0)+gaussian(rng,d,sigma*math.sqrt(d)))
    def private_step(self,label,w,mean,scale,clip,sigma,rate,rng):
        if label not in self._labels or clip<=0 or sigma<=0:
            raise ValueError("Invalid private update")
        x=np.column_stack(((self.x-mean)/scale,np.ones(self.n)))
        g=gradients(w,x,self._labels[label])
        avg=clipped_mean(g,clip)
        noised=avg+gaussian(rng,len(w),sigma*2.*clip/self.n)
        return w-rate*noised


def private_scaler(clients,sigma,rng,scale_floor=.2):
    if (len(clients)<2 or sigma<=0 or not 0<scale_floor<=1 or
            any(c.d!=clients[0].d for c in clients)):
        raise ValueError("Invalid DP scaler clients")
    observations=[c.private_stats(sigma,rng) for c in clients]
    n=sum(c.n for c in clients)
    mean=np.clip(sum((a for a,_ in observations),np.zeros(clients[0].d))/n,-1.,1.)
    second=np.clip(sum((b for _,b in observations),np.zeros(clients[0].d))/n,0.,1.)
    # Everything after private_stats is DP post-processing.
    variance=np.maximum(second-mean**2,scale_floor**2)
    return mean,np.sqrt(variance)


def confusion(truth,score,cut):
    predicted=score>cut
    y=np.asarray(truth,dtype=int)
    tp=int(np.sum(predicted&(y==1)));fp=int(np.sum(predicted&(y==0)))
    fn=int(np.sum((~predicted)&(y==1)));tn=int(np.sum((~predicted)&(y==0)))
    return {"tp":tp,"fp":fp,"fn":fn,"tn":tn,
        "f1":2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.,
        "recall":tp/(tp+fn) if tp+fn else 0.,
        "fpr":fp/(fp+tn) if fp+tn else None}


def study(train,validation,rounds=80,sigma_scaler=14.,
          sigma_gradient=160.,delta=1e-5,clip=1.,rate=.05,
          target_fpr=.01,scale_floor=.2):
    """PRIVATE arm only, validation only. Test data never loaded here."""
    if len(train)<2 or not validation or clip<=0 or not 0<rate<5 or not 0<target_fpr<.5:
        raise ValueError("Invalid study design")
    names=sorted(validation)
    if any(sorted(rows)!=names for rows in train.values()):
        raise ValueError("Label releases mismatch")
    ledger=privacy_ledger(rounds,sigma_scaler,sigma_gradient,delta,len(names))
    if ledger["epsilon"]>1.:raise ValueError("Private training epsilon exceeds 1")
    clients=[PrivateClient(train[h]) for h in sorted(train)]
    if any(c.d!=clients[0].d for c in clients):
        raise ValueError("Incompatible host feature dimensions")
    rng=secrets.SystemRandom()
    center,scale=private_scaler(clients,sigma_scaler,rng,scale_floor)
    mix=np.array([c.n for c in clients],dtype=float)
    mix/=mix.sum()
    report={}
    from ma_ids.experiments.ait_lds_centralized_matched_v1 import conservative_threshold
    for label in names:
        if set(np.concatenate([c._labels[label] for c in clients]))!={0.,1.}:
            raise ValueError("Require both training classes")
        w=np.zeros(clients[0].d+1)
        for _ in range(rounds):
            updates=[c.private_step(label,w,center,scale,clip,
                        sigma_gradient,rate,rng) for c in clients]
            w=np.average(np.stack(updates),axis=0,weights=mix)
            if not np.isfinite(w).all():raise ValueError("Divergent private training")
        y=labels(validation[label]).astype(int)
        x=bounded(vectorize(validation[label]))
        scores=sigmoid(np.column_stack(((x-center)/scale,np.ones(len(y))))@w)
        cut=conservative_threshold(scores[y==0],target_fpr)
        report[label]={
            "validation":confusion(y,scores,cut),
            "validation_windows":len(y),
            "validation_positives":int(y.sum()),
            "threshold_validation_negatives_only":float(cut)}
    return {
        "schema":"maids_rq3_dp_private_scaler_validation_v1",
        "status":"DP_SCALER_AND_SUPERVISED_DP_FEDAVG_VALIDATION_ONLY",
        "privacy_ledger":ledger,
        "training_host_names_public":sorted(train),
        "client_row_counts_public":[c.n for c in clients],
        "validation_reports":report,
        "private_preprocessing":"two Gaussian bounded-vector releases/client, reused by labels",
        "feature_transform":"tanh(asinh(x)/3), fixed before any training",
        "variance_floor_public":scale_floor,
        "trainable_model":"supervised logistic, NOT original RL agents",
        "limitations":[
            "Privacy applies to training rows/DP messages only; eval host is public.",
            "Client IDs/sizes are public and clients are simulated in one process.",
            "No secure aggregation; coordinator sees noisy individual client updates.",
            "No nonprivate pooled scaler or nonprivate model released here.",
            "Not event-level, user-level, client-level, or whole-project DP.",
            "Previously inspected validation host; no independent efficacy claim."]}
