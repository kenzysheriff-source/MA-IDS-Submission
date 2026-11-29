"""Evidence-linked, applicability-aware multi-agent campaign correlation.

Offline experimental layer. Does not execute original checkpoints, perform federated
training, certify provenance, or infer malicious ground truth from predictions.
"""
from __future__ import annotations
from collections import defaultdict
from datetime import datetime, timezone
from typing import Any
import hashlib
import hmac
import json

AGENTS = frozenset({'traffic_monitor','behavior_analyst','privilege_escalation','file_integrity','lateral_movement'})
TYPES = frozenset({'network_flow','session','process','file_change','authentication','host_relationship'})
INDICATORS = frozenset({'source_ip','destination_ip','host_id','user_id','file_hash'})


def _time(x: str) -> datetime:
    if not isinstance(x, str):
        raise ValueError('timestamp must be ISO-8601 string with timezone')
    try:
        dt = datetime.fromisoformat(x.replace('Z','+00:00'))
    except ValueError as exc:
        raise ValueError('invalid timestamp') from exc
    if dt.tzinfo is None or dt.utcoffset() is None:
        raise ValueError('timezone required')
    return dt.astimezone(timezone.utc)


def _nonempty_str(x: Any, field: str) -> str:
    if not isinstance(x,str) or not x.strip():
        raise ValueError(f'{field} must be a nonempty string')
    return x.strip()


def _indicator_pairs(o: dict, secret: bytes):
    """HMAC pseudonymization scoped by site; not differential privacy."""
    vals = o.get('indicators', {})
    if not isinstance(vals, dict) or set(vals)-INDICATORS:
        raise ValueError('invalid indicator fields')
    out = set()
    for key, raw in vals.items():
        value = _nonempty_str(raw,key).lower()
        family = 'ip' if key in {'source_ip','destination_ip'} else key
        message = f"v2|{o['site_id']}|{family}|{value}".encode()
        out.add((family,hmac.new(secret,message,hashlib.sha256).hexdigest()))
    return out


def _capabilities(data):
    if not isinstance(data,dict) or set(data)-AGENTS:
        raise ValueError('capabilities must map known agent names')
    out={}
    for name,config in data.items():
        if not isinstance(config,dict):
            raise ValueError(f'bad capability for {name}')
        kinds=config.get('event_kinds',[])
        required=config.get('required_features',[])
        enabled=config.get('enabled',True)
        if (not isinstance(kinds,list) or not kinds or set(kinds)-TYPES or
            not isinstance(required,list) or len(required)!=len(set(required)) or
            not all(isinstance(v,str) and v for v in required) or type(enabled) is not bool):
            raise ValueError(f'invalid capability for {name}')
        out[name]={'event_kinds':set(kinds),'required_features':set(required),'enabled':enabled}
    return out


def _validate_observations(observations, capabilities, secret, empirical):
    if not isinstance(observations,list):
        raise ValueError('observations must be JSON array')
    seen=set(); output=[]
    for idx, row in enumerate(observations):
        if not isinstance(row,dict): raise ValueError('invalid observation')
        site=_nonempty_str(row.get('site_id'),'site_id')
        event=_nonempty_str(row.get('event_id'),'event_id')
        dataset=_nonempty_str(row.get('dataset_id'),'dataset_id')
        agent=_nonempty_str(row.get('agent'),'agent')
        if agent not in capabilities:raise ValueError(f'unknown capability: {agent}')
        kind=row.get('event_kind')
        if kind not in TYPES:raise ValueError('unknown event_kind')
        instant=_time(row.get('observed_at'))
        features=row.get('available_features')
        if not isinstance(features,list) or any(not isinstance(v,str) for v in features):
            raise ValueError('available_features must be a list of real native feature names')
        key=(site,dataset,event,agent)
        if key in seen:raise ValueError('duplicate source event/agent')
        seen.add(key)
        config=capabilities[agent]
        missing=sorted(config['required_features']-set(features))
        applicable=bool(config['enabled'] and kind in config['event_kinds'] and not missing)
        decision=row.get('prediction')
        if decision is not None and (type(decision) is not int or decision not in (0,1)):
            raise ValueError('prediction must be 0/1 or null')
        provenance=row.get('provenance')
        if provenance not in {'native_replayed','fixture','not_verified'}:
            raise ValueError('provenance must be native_replayed, fixture or not_verified')
        if decision is not None:
            _nonempty_str(row.get('checkpoint_sha256'),'checkpoint_sha256')
            if len(row['checkpoint_sha256'])!=64 or any(c not in '0123456789abcdef' for c in row['checkpoint_sha256']):
                raise ValueError('invalid sha256')
            _nonempty_str(row.get('raw_output_reference'),'raw_output_reference')
        verified=(provenance=='native_replayed' and row.get('source_join_verified') is True and
                  row.get('checkpoint_verified') is True and row.get('native_feature_schema_verified') is True)
        if empirical and decision is not None and not verified:
            raise ValueError(f'empirical result rejected: unverified prediction at observation {idx}')
        if decision is not None and not applicable:
            raise ValueError(f'agent {agent} has prediction for incompatible features or event_kind')
        output.append({'site_id':site,'dataset_id':dataset,'event_id':event,'agent':agent,
             'event_kind':kind,'observed_at':instant,'tokens':_indicator_pairs(row,secret),
             'applicable':applicable,'missing_features':missing,'prediction':decision,
             'verified':verified,'provenance':provenance, 'source_ref':row.get('raw_output_reference'),
             'ground_truth':row.get('independent_ground_truth'),
             'ground_truth_source':row.get('independent_ground_truth_source')})
    return output


def run_workflow(observations, capabilities, *, secret: bytes, window_seconds=300,
                 max_campaign_seconds=1800, empirical=True):
    """Link related events and evaluate participating, applicable specialists.

    An edge requires identical typed site-scoped indicators and timestamps within
    the window. Campaign span stays bounded. Different event IDs are permitted.
    """
    if not isinstance(secret,bytes) or len(secret)<16:
        raise ValueError('HMAC key must be at least 16 bytes')
    if (type(window_seconds) is not int or type(max_campaign_seconds) is not int or
        window_seconds<0 or max_campaign_seconds<window_seconds):
        raise ValueError('invalid time windows')
    caps=_capabilities(capabilities)
    rows=_validate_observations(observations,caps,secret,empirical)
    n=len(rows); parent=list(range(n)); mins=[r['observed_at'] for r in rows]; maxs=mins[:]
    def find(i):
        while i!=parent[i]:
            parent[i]=parent[parent[i]];i=parent[i]
        return i
    def union(i,j):
        a,b=find(i),find(j)
        if a==b:return
        lo=min(mins[a],mins[b]); hi=max(maxs[a],maxs[b])
        if (hi-lo).total_seconds()>max_campaign_seconds:return
        parent[b]=a;mins[a]=lo;maxs[a]=hi
    edges=[]
    for i,a in enumerate(rows):
        for j in range(i+1,n):
            b=rows[j]
            if a['site_id']!=b['site_id']:continue
            if abs((a['observed_at']-b['observed_at']).total_seconds())>window_seconds:continue
            common=a['tokens'] & b['tokens']
            if not common:continue
            edges.append((i,j,sorted({family for family,_ in common})))
    priority={'host_id':0,'user_id':1,'file_hash':2,'ip':3}
    edges.sort(key=lambda x:(min(priority[t] for t in x[2]),abs((rows[x[0]]['observed_at']-rows[x[1]]['observed_at']).total_seconds()),x[0],x[1]))
    for i,j,_ in edges: union(i,j)
    groups=defaultdict(list)
    for i in range(n):groups[find(i)].append(i)
    campaigns=[]
    for _,members in sorted(groups.items(),key=lambda kv:min(kv[1])):
        group=[rows[i] for i in members]
        site=group[0]['site_id']
        participating={r['agent'] for r in group if r['applicable'] and r['prediction'] is not None and r['verified']}
        applicable={r['agent'] for r in group if r['applicable']}
        positives={r['agent'] for r in group if r['verified'] and r['prediction']==1}
        missing=applicable-participating
        distinct_provenance={(r['dataset_id'],r['event_id'],r['agent']) for r in group if r['verified'] and r['prediction']==1}
        corroborated=len(positives)>=2 and len(distinct_provenance)>=2
        status=('corroborated_suspicious' if corroborated else
                'single_agent_suspicious' if positives else
                'no_verified_alert' if participating else 'insufficient_verified_evidence')
        labels={r['ground_truth'] for r in group if r['ground_truth'] is not None}
        truth_sources={r['ground_truth_source'] for r in group if r['ground_truth'] is not None}
        if any(type(v) is not int or v not in (0,1) for v in labels):raise ValueError('ground truth must be integer 0/1')
        if labels and (len(labels)!=1 or None in truth_sources or '' in truth_sources):
            raise ValueError('ambiguous or unsupported independent ground truth for linked campaign')
        raw_ids=sorted((r['dataset_id'],r['event_id'],r['agent']) for r in group)
        identity=json.dumps([site,raw_ids],separators=(',',':'))
        cid='corr_'+hashlib.sha256(identity.encode()).hexdigest()[:16]
        correlated_edges=[{'a':rows[i]['event_id'],'b':rows[j]['event_id'],'matched_indicator_types':types}
                           for i,j,types in edges if i in members and j in members]
        campaigns.append({'correlation_id':cid,'site_id':site,
          'start_at':min(r['observed_at'] for r in group).isoformat(),
          'end_at':max(r['observed_at'] for r in group).isoformat(),
          'member_event_ids':sorted({r['event_id'] for r in group}),
          'event_count':len({(r['dataset_id'],r['event_id']) for r in group}),
          'applicable_specialists':sorted(applicable), 'participating_specialists':sorted(participating),
          'missing_applicable_specialists':sorted(missing),
          'participation_rate':len(participating)/len(applicable) if applicable else None,
          'independent_positive_specialists':sorted(positives),
          'independent_corroboration_count':len(positives),
          'status':status,'links':correlated_edges,
          'independent_ground_truth':next(iter(labels)) if labels else None,
          'independent_ground_truth_source':next(iter(truth_sources)) if truth_sources else None})
    metric=None
    if empirical and campaigns and all(c['independent_ground_truth'] is not None for c in campaigns):
        if {c['independent_ground_truth'] for c in campaigns}=={0,1}:
            def score(on):
                tp=fp=tn=fn=0
                for c in campaigns:
                    positive=(c['status'] in ('single_agent_suspicious','corroborated_suspicious') if not on else c['status']=='corroborated_suspicious')
                    truth=c['independent_ground_truth']==1
                    if positive and truth:tp+=1
                    elif positive:fp+=1
                    elif truth:fn+=1
                    else:tn+=1
                return {'tp':tp,'fp':fp,'fn':fn,'tn':tn,'recall':tp/(tp+fn) if tp+fn else None,
                        'fpr':fp/(fp+tn) if fp+tn else None,
                        'precision':tp/(tp+fp) if tp+fp else None,
                        'f1':2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None}
            metric={'isolated_any_specialist':score(False),'collaboration_requires_corroboration':score(True),
                    'paired_campaign_count':len(campaigns),
                    'warning':'Different decision thresholds are compared; no causality, temporal advantage, or statistical significance is implied.'}
    return {'schema':'maids_evidence_campaign_workflow_v2','empirical_mode':empirical,
      'observations':len(rows),'campaign_count':len(campaigns),'campaigns':campaigns,
      'rq5_paired_metrics':metric,
      'limitations':['Matching independently supplied identifiers establishes candidate links, not human-verified attack attribution.',
         'Corroboration is not proof of maliciousness or a demonstrated improvement.',
         'No native checkpoints are executed by this module; caller must run original-model adapters.',
         'Missing modalities never become benign votes; GAT link prediction must not be mapped to malicious binary labels without task validation.',
         'These are offline alert decisions; FL and DP claims require separate training/accounting evidence.']}
