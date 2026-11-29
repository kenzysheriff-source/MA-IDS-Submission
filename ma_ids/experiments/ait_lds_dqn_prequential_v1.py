"""Sequential, delayed-label online adaptation protocol for NEW AIT DQN.

Model emits each time-window decision BEFORE its ground-truth label
may become available. A previously queued event may contribute to
online terminal-transition Q-learning only after a fixed delay.
OFF has frozen checkpoint weights; ON starts from the SAME checkpoint
and changes only through delayed revealed rewards.

The original dataset is an exploratory previously inspected host split.
Delayed oracle annotations are simulated, not a real analyst workflow.
No verified concept-drift boundary or improved performance is assumed.
"""
from __future__ import annotations
from collections import deque
from bisect import bisect_right
import math
import numpy as np

def confusion(y,p):
    if len(y)!=len(p):raise ValueError("Unequal truth/predictions")
    tp=sum(int(a==1 and b==1) for a,b in zip(y,p))
    fp=sum(int(a==0 and b==1) for a,b in zip(y,p))
    fn=sum(int(a==1 and b==0) for a,b in zip(y,p))
    tn=sum(int(a==0 and b==0) for a,b in zip(y,p))
    return {"tp":tp,"fp":fp,"fn":fn,"tn":tn,
        "precision":tp/(tp+fp) if tp+fp else 0.,
        "recall":tp/(tp+fn) if tp+fn else 0.,
        "f1":2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.,
        "fpr":fp/(fp+tn) if fp+tn else None}

def percentile(raw_margin,ref):
    value=float(raw_margin)
    if not math.isfinite(value):raise ValueError("Nonfinite frozen/online Q margin")
    return bisect_right(ref,value)/len(ref)

def fixed_threshold(validation,raw_val,agent,fpr):
    if not .0<fpr<.5:raise ValueError("Invalid FPR")
    neg=[float(q) for w,q in zip(validation,raw_val)
         if w["available"][agent] and w["y"]==0 and q is not None]
    if len(neg)<10 or not all(math.isfinite(x) for x in neg):
        raise ValueError("Too few valid original validation negatives")
    neg=sorted(neg)
    import math as _math
    rank=[percentile(q,neg) for q in neg]
    cut=rank[min(len(rank)-1,_math.ceil((1-fpr)*len(rank))-1)]
    return neg,cut

def prequential(rows,available,initial_predict,adaptive_predict,
                delayed_update,ref,cut,label_delay=12):
    """Callbacks may NOT consume truth before their delayed update.

    delayed_update(x, action, y) is only called for an observation from
    label_delay previously scored windows. Availability is explicit.
    """
    if len(rows)!=len(available):raise ValueError("Mask/window mismatch")
    if label_delay<1:raise ValueError("Require positive label latency")
    queue=deque()
    predictions=[]
    total_updates=0
    last=None
    for index,(row,enabled) in enumerate(zip(rows,available)):
        key=row["window"]
        if last is not None and key<=last:
            raise ValueError("Non-monotonic or repeated time windows")
        last=key
        # Reveal only events >= label_delay windows in the past.
        # Never reveal an observation's own label before its prediction.
        while queue and queue[0][0]+label_delay<=index:
            _,obs,action,hidden_y=queue.popleft()
            delayed_update(obs,action,hidden_y)
            total_updates+=1
        if not enabled:
            predictions.append({
                "window":key,"available":False,"truth_for_evaluation_only":row["y"],
                "frozen_decision":None,"adaptive_decision":None})
            continue
        x=row["input"]
        f_action,f_margin=initial_predict(x)
        a_action,a_margin=adaptive_predict(x)
        frozen=int(percentile(f_margin,ref)>cut)
        adaptive=int(percentile(a_margin,ref)>cut)
        # The hidden label is stored but cannot be used until it matures.
        queue.append((index,x,int(a_action),int(row["y"])))
        predictions.append({
            "window":key,"available":True,"truth_for_evaluation_only":int(row["y"]),
            "frozen_decision":frozen,"adaptive_decision":adaptive,
            "frozen_greedy_action":int(f_action),
            "adaptive_greedy_action":int(a_action),
            "frozen_raw_q_margin":float(f_margin),
            "adaptive_raw_q_margin":float(a_margin),
            "revealed_feedback_updates_before_this_score":total_updates,
        })
    # Do not train on remaining labels after final scoring and imply benefit.
    paired=[r for r in predictions if r["available"]]
    truth=[r["truth_for_evaluation_only"] for r in paired]
    frozen=confusion(truth,[r["frozen_decision"] for r in paired])
    adaptive=confusion(truth,[r["adaptive_decision"] for r in paired])
    return {
        "schema":"maids_ait_new_dqn_delayed_feedback_prequential_v1",
        "label_delay_windows":label_delay,
        "scored_windows":len(rows),
        "agent_available_scored_windows":len(paired),
        "positive_scored_windows":sum(truth),
        "revealed_updates_before_last_prediction":total_updates,
        "unrevealed_queue_at_end":len(queue),
        "frozen":frozen,"adaptive":adaptive,
        "adaptive_minus_frozen":{
            k:adaptive[k]-frozen[k] for k in ("precision","recall","f1","fpr")
            if adaptive[k] is not None and frozen[k] is not None},
        "window_trace":predictions,
        "limitations":[
            "Delayed label oracle simulation, not real-time verified analyst rewards.",
            "Terminal one-step TD update on a pretrained DQN Q network, not the original long-horizon training objective.",
            "No independent real drift onset is known; this is online adaptation not established concept-drift recovery.",
            "Source and test host were previously investigated; results remain exploratory.",
            "Threshold fixed on original validation negatives, not adapted to the test labels.",
        ],
    }

class DQNAdapter:
    def __init__(self,checkpoint,mean,std,rate=1e-4):
        import torch
        from stable_baselines3 import DQN
        self.torch=torch
        self.model=DQN.load(str(checkpoint),device="cpu")
        self.net=self.model.policy.q_net
        self.net.eval()
        self.mean=np.asarray(mean,dtype=np.float32)
        self.std=np.asarray(std,dtype=np.float32)
        if self.mean.ndim!=1 or self.mean.shape!=self.std.shape or np.any(self.std<=0):
            raise ValueError("Invalid frozen training-only normalization")
        self.opt=torch.optim.Adam(self.net.parameters(),lr=rate)
    def raw(self,features):
        obs=(np.asarray(features,dtype=np.float32)-self.mean)/self.std
        if obs.shape!=self.mean.shape or not np.isfinite(obs).all():
            raise ValueError("Incompatible original DQN feature schema")
        return obs
    def predict(self,features):
        torch=self.torch
        obs=torch.as_tensor(self.raw(features)[None,:],dtype=torch.float32)
        with torch.no_grad():
            q=self.net(obs)[0]
        action=int(q.argmax().item())
        return action,float((q[1]-q[0]).item())
    def delayed_td_update(self,features,action,y):
        torch=self.torch
        if action not in (0,1) or y not in (0,1):
            raise ValueError("Invalid historical decision or label")
        obs=torch.as_tensor(self.raw(features)[None,:],dtype=torch.float32)
        # Terminal one-step detection-reward Q target. No future transition.
        reward=(5. if y else 1.) if action==y else (-5. if y else -1.)
        self.net.train()
        q=self.net(obs)[0,action]
        objective=torch.nn.functional.smooth_l1_loss(
            q,torch.as_tensor(reward,dtype=torch.float32))
        self.opt.zero_grad()
        objective.backward()
        torch.nn.utils.clip_grad_norm_(self.net.parameters(),1.0)
        self.opt.step()
        self.net.eval()
