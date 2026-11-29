"""Agent 5 v3: reproducible offline GAT-conditioned actor-critic experiment.

Reward is observed only for known red-team hits; unlabeled alert incurs a COST,
not a false-positive label. Offline authentication actions cannot affect future
transitions: this is an A3C-style contextual bandit, NOT causal online RL.
Worker rollouts are asynchronous in data collection, but updates synchronized.
Validation days 14-21 only; test days 22-57 never read in training.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import random
import sys
import torch
import numpy as np
from torch.distributions import Categorical
from scripts.train_lanl_a3c import Agent5ActorCritic, FEATURE_COLUMNS

TRAIN = (8,13)
VAL = (14,21)
TEST = (22,57)
DIM = len(FEATURE_COLUMNS)


def read_splits(path, needed=("train","validation")):
    ranges={"train":TRAIN,"validation":VAL,"test":TEST}
    selected={k:([],[]) for k in needed}
    with Path(path).open(newline="",encoding="utf8") as fh:
        reader=csv.DictReader(fh)
        required=set(FEATURE_COLUMNS)|{"day","label_status"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError(f"Missing CSV columns {sorted(required-set(reader.fieldnames or []))}")
        for row in reader:
            day=int(row['day'])
            target=next((k for k in needed if ranges[k][0]<=day<=ranges[k][1]),None)
            if target is None: continue
            if row['label_status'] not in ('known_redteam','unlabeled'):
                raise ValueError('Unexpected label')
            vec=np.array([float(row[c]) for c in FEATURE_COLUMNS],dtype=np.float32)
            if not np.isfinite(vec).all(): raise ValueError('Nonfinite feature')
            selected[target][0].append(vec)
            selected[target][1].append(row['label_status'])
    result={}
    for key,(xs,ys) in selected.items():
        if not xs or len(set(ys))!=2: raise ValueError(f"Missing required labels or rows in {key}")
        result[key]=(np.stack(xs),np.array(ys))
    return result


def fit_transform(x):
    # Winsorized empirical scaling on TRAIN ONLY. Avoid extreme skew from counts.
    center=np.median(x,axis=0).astype(np.float32)
    q1=np.percentile(x,25,axis=0).astype(np.float32)
    q3=np.percentile(x,75,axis=0).astype(np.float32)
    scale=(q3-q1).astype(np.float32)
    scale=np.where(scale>1e-5,scale,1.0).astype(np.float32)
    return center,scale


def transform(x,center,scale):
    return np.clip((x-center)/scale,-8.0,8.0).astype(np.float32)


def score_model(model,x,batch=4096):
    model.eval(); out=[]
    with torch.inference_mode():
        for start in range(0,len(x),batch):
            logits,_=model(torch.from_numpy(x[start:start+batch]))
            out.append(torch.softmax(logits,dim=-1)[:,1].numpy())
    return np.concatenate(out).astype(np.float64)


def choose_threshold(scores,labels,max_alert_fraction):
    if not (0<=max_alert_fraction<=1):raise ValueError('Invalid alert fraction')
    pos=(labels=='known_redteam'); other=(labels=='unlabeled')
    if not pos.any() or not other.any(): raise ValueError('Both labels required')
    order=np.argsort(-scores,kind='stable'); s=scores[order]
    hits=np.cumsum(pos[order]); alerts=np.cumsum(other[order])
    ends=np.r_[np.where(s[:-1]!=s[1:])[0],len(s)-1]
    eligible=ends[alerts[ends]/int(other.sum()) <= max_alert_fraction+1e-12]
    # All-zero alerts allowed as a fallback, but not a success.
    best=(0,0,float(np.nextafter(1.0,np.inf)))
    for j in eligible:
        cand=(int(hits[j]),int(alerts[j]),float(s[j]))
        if (cand[0],-cand[1],cand[2])>(best[0],-best[1],best[2]):best=cand
    return {'known_redteam_detected':best[0], 'known_redteam_total':int(pos.sum()),
            'known_redteam_recall':best[0]/int(pos.sum()),'unlabeled_alerts':best[1],
            'unlabeled_total':int(other.sum()), 'unlabeled_alert_fraction_not_fpr':best[1]/int(other.sum()),
            'threshold':best[2]}


def worker(worker_id,stage,shared,x,labels,lock,counter,updates,rollout,positive_fraction,lr,unlabeled_alert_cost):
    torch.set_num_threads(1)
    seed=8723+stage*1021+worker_id*31
    torch.manual_seed(seed); rng=random.Random(seed)
    local=Agent5ActorCritic()
    pos=np.flatnonzero(labels=='known_redteam')
    if len(pos)==0: raise RuntimeError('No positives')
    for _ in range(updates):
        # Sample independent state-action-reward steps: action does not affect next LANL event.
        inds=[int(rng.choice(pos)) if rng.random()<positive_fraction else rng.randrange(len(x)) for _ in range(rollout)]
        batch=torch.from_numpy(x[inds])
        y=(labels[inds]=='known_redteam')
        # Safely obtain a snapshot under the same update lock.
        with lock: local.load_state_dict(shared.state_dict())
        logits,values=local(batch)
        d=Categorical(logits=logits)
        actions=d.sample()
        ya=torch.from_numpy(y.astype(np.bool_))
        rewards=torch.where(ya, torch.where(actions==1,5.,-5.),
                            torch.where(actions==1,-unlabeled_alert_cost,0.)).float()
        advantages=rewards-values
        actor_loss=-(d.log_prob(actions)*advantages.detach()).mean()
        critic_loss=0.5*advantages.square().mean()
        entropy=d.entropy().mean()
        loss=actor_loss+0.25*critic_loss-0.005*entropy
        if not torch.isfinite(loss): raise RuntimeError('Nonfinite actor-critic loss')
        local.zero_grad();loss.backward()
        torch.nn.utils.clip_grad_norm_(local.parameters(),1.0)
        with lock:
            with torch.no_grad():
                for gp,lp in zip(shared.parameters(),local.parameters()):
                    if lp.grad is not None: gp.add_(lp.grad,alpha=-lr)
            with counter.get_lock():counter.value+=1


def train(args):
    if args.output.exists():raise FileExistsError(f'Output exists: {args.output}')
    if not 1<=args.workers<=4 or args.updates_per_worker<1 or args.eval_every<1 or args.patience<1:raise ValueError('Invalid budgets')
    if not 0<=args.positive_fraction<=1:raise ValueError('Invalid positive fraction')
    torch.set_num_threads(2); torch.manual_seed(args.seed)
    splits=read_splits(args.data,('train','validation'))
    tr,yl=splits['train'];va,yv=splits['validation']
    center,scale=fit_transform(tr)
    x=transform(tr,center,scale);vx=transform(va,center,scale)
    model=Agent5ActorCritic(); initial={k:v.detach().clone() for k,v in model.state_dict().items()}
    model.share_memory();ctx=mp.get_context('spawn'); lock=ctx.Lock();counter=ctx.Value('i',0)
    history=[];best_state=None;best_key=None;stale=0;completed=0
    for stage,start in enumerate(range(0,args.updates_per_worker,args.eval_every)):
        steps=min(args.eval_every,args.updates_per_worker-start)
        ps=[ctx.Process(target=worker,args=(i,stage,model,x,yl,lock,counter,steps,args.rollout,args.positive_fraction,args.lr,args.unlabeled_alert_cost)) for i in range(args.workers)]
        for p in ps:p.start()
        try:
            for p in ps:p.join()
        except KeyboardInterrupt:
            for p in ps:
                if p.is_alive():p.terminate()
            for p in ps:p.join()
            print('[STOPPED] A5 interrupted. Existing checkpoints unchanged.',file=sys.stderr)
            raise SystemExit(130)
        if any(p.exitcode!=0 for p in ps): raise RuntimeError(f'Worker failed: {[p.exitcode for p in ps]}')
        completed+=steps
        if counter.value!=completed*args.workers:raise RuntimeError('Worker count mismatch')
        metrics=choose_threshold(score_model(model,vx),yv,args.max_unlabeled_alert_fraction)
        metrics['updates_per_worker']=completed
        history.append(metrics)
        key=(metrics['known_redteam_detected'],-metrics['unlabeled_alerts'])
        if best_key is None or key>best_key:
            best_key=key;best_state={k:v.detach().clone() for k,v in model.state_dict().items()};best=metrics;stale=0
        else:stale+=1
        print(f"Validation {completed}/{args.updates_per_worker}: known hits {metrics['known_redteam_detected']}/{metrics['known_redteam_total']}; "
              f"unlabeled alerts {metrics['unlabeled_alerts']}/{metrics['unlabeled_total']}; stale {stale}/{args.patience}",flush=True)
        if stale>=args.patience:break
    if best_state is None:raise RuntimeError('No checkpoint selected')
    delta=sum(int(torch.count_nonzero(best_state[k]!=initial[k]).item()) for k in initial)
    if delta==0:raise RuntimeError('Learning audit failed: no parameter change')
    args.output.mkdir(parents=True,exist_ok=False)
    # Emit model + preprocessing + detailed training audit; never overwrite previous models.
    torch.save(best_state,args.output/'a3c_model.pt')
    np.savez(args.output/'feature_scaler.npz',center=center,scale=scale,features=np.array(FEATURE_COLUMNS))
    report={'status':'validation_detected_attack' if best['known_redteam_detected'] else 'validation_no_attack_detection',
            'algorithm':'multiprocess_synchronized_actor_critic_offline_contextual_bandit',
            'training_days':list(TRAIN),'validation_days':list(VAL),'test_days_reserved':list(TEST),
            'observation_dimension':DIM,'workers':args.workers,'total_worker_updates':counter.value,
            'best_validation':best,'history':history,'model_parameters_changed_from_initialization':delta,
            'validation_unlabeled_alert_budget':args.max_unlabeled_alert_fraction,
            'sampling_positive_fraction':args.positive_fraction,'unlabeled_alert_cost':args.unlabeled_alert_cost,
            'rollout':args.rollout,'reward_known_alert':5,'penalty_known_miss':-5,
            'limitations':['Offline actions do not alter subsequent LANL observations',
                           'Unlabeled is unknown, not verified benign',
                           'Synchronized parameter updates, not lock-free A3C',
                           'Validation selection only; test days never used in this train command'],
            'data_sha256':hashlib.sha256(args.data.read_bytes()).hexdigest()}
    (args.output/'training_manifest.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({'status':report['status'],'best_validation':best,'parameters_changed':delta,'output':str(args.output)},indent=2))


def main():
    p=argparse.ArgumentParser(description=__doc__.splitlines()[0]);p.add_argument('--data',type=Path,default=Path('data/lanl_agent5_v1/a3c_observations.csv'))
    p.add_argument('--output',type=Path,default=Path('results/lanl_agent5_a3c_v3'))
    p.add_argument('--workers',type=int,default=2);p.add_argument('--updates-per-worker',type=int,default=800)
    p.add_argument('--eval-every',type=int,default=100);p.add_argument('--patience',type=int,default=4)
    p.add_argument('--rollout',type=int,default=64);p.add_argument('--positive-fraction',type=float,default=0.20)
    p.add_argument('--unlabeled-alert-cost',type=float,default=1.0);p.add_argument('--lr',type=float,default=0.0003)
    p.add_argument('--max-unlabeled-alert-fraction',type=float,default=0.01);p.add_argument('--seed',type=int,default=42)
    args=p.parse_args()
    try:train(args)
    except KeyboardInterrupt: print('[STOPPED] A5 training cancelled.',file=sys.stderr);raise SystemExit(130)
if __name__=='__main__':main()
