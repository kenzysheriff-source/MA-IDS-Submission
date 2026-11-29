"""Consolidate MA-IDS run evidence without inventing model/incident successes.

Run: python -m ma_ids.pipeline.finalize --run results/experiments/RUN
"""
from __future__ import annotations
import argparse
import hashlib
import html
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


def read_json(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))


def atomic_json(p, data):
    p = Path(p)
    temp = p.with_suffix(p.suffix + '.tmp')
    temp.write_text(json.dumps(data, indent=2, default=str, ensure_ascii=False) + '\n', encoding='utf-8')
    temp.replace(p)


def digest(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for chunk in iter(lambda: f.read(1048576), b''):
            h.update(chunk)
    return h.hexdigest()


def scan_jsonl(path, sample_limit=100):
    counts=Counter(); sample=[]; count=0
    if not path.is_file():
        return None
    with path.open(encoding='utf-8') as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip(): continue
            try: row=json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f'Invalid JSONL {path}:{line_no}') from exc
            count += 1
            counts[str(row.get('agent', 'unknown'))] += 1
            if len(sample)<sample_limit:
                sample.append({key:row.get(key) for key in ('event_id','agent','timestamp','decision','score','model','score_kind')})
    return {'count':count, 'per_agent':dict(counts), 'first_records':sample}


def check_federated(fed_dir, *, required=False):
    if not fed_dir or not (Path(fed_dir)/'evaluation.json').is_file():
        if required:
            raise FileNotFoundError(f'Federated evaluation missing: {fed_dir}')
        return None
    fed_dir=Path(fed_dir)
    e=read_json(fed_dir/'evaluation.json')
    checkpoint=Path(e['checkpoint'])
    if not checkpoint.is_file():
        raise FileNotFoundError(f'Federated checkpoint missing: {checkpoint}')
    sha=digest(checkpoint)
    if sha != e.get('checkpoint_sha256'):
        raise ValueError('Federated checkpoint SHA256 differs from the checkpoint evaluated')
    pred=scan_jsonl(fed_dir/'predictions.jsonl',0)
    alerts=scan_jsonl(fed_dir/'alerts.jsonl',0)
    if pred is None or alerts is None:
        raise FileNotFoundError('Federated prediction/alert JSONL absent')
    if pred['count'] != e.get('predictions') or alerts['count'] != e.get('alerts'):
        raise ValueError('Federated inference report counts do not match JSONL')
    if e.get('dataset') != 'unsw_nb15' or e.get('agent') != 'traffic_monitor':
        raise ValueError('Unsupported federated deployment contract')
    return {'status':'verified_inference_checkpoint', 'checkpoint':str(checkpoint),
            'checkpoint_sha256':sha, 'dataset':e['dataset'], 'agent':e['agent'],
            'metrics':{k:e.get(k) for k in ('test_records','predictions','alerts','tp','fp','tn','fn','precision','recall','f1','fpr','mcc')},
            'preprocessing_equivalence_independently_verified':e.get('preprocessing_equivalence_independently_verified',False),
            'artifact_directory':str(fed_dir)}


def render_html(report):
    payload=json.dumps(report, ensure_ascii=False).replace('<','\\u003c').replace('>','\\u003e').replace('&','\\u0026')
    template='''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>MA-IDS Experiment Dashboard</title><style>
:root{color-scheme:light dark}body{font:15px/1.5 system-ui,-apple-system,sans-serif;max-width:1200px;margin:auto;padding:28px}header{margin-bottom:20px}h1{margin:0}small,.muted{color:gray}.stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(165px,1fr));gap:12px}.tile{border:1px solid #8887;border-radius:10px;padding:15px}.tile strong{display:block;font-size:25px}.section{margin-top:30px}table{border-collapse:collapse;width:100%;font-size:13px}th,td{text-align:left;padding:8px;border-bottom:1px solid #8885;vertical-align:top;overflow-wrap:anywhere}th{font-weight:650}.warn{font-weight:650}.mono{font-family:ui-monospace,monospace;font-size:12px}input,select{font:inherit;padding:8px;border-radius:7px;border:1px solid gray}#alert-table{max-height:500px;overflow:auto}p{max-width:80ch}</style></head><body>
<header><h1>MA-IDS Experiment Dashboard</h1><small>Audit display of actual saved artifacts • not a real-time network monitor</small></header><div id="content"></div><script id="run-data" type="application/json">__DATA__</script><script>
const r=JSON.parse(document.getElementById('run-data').textContent);
const esc=x=>String(x??'—').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const el=document.getElementById('content');let out='';
const stat=(label,num)=>`<div class="tile"><small>${esc(label)}</small><strong>${esc(num)}</strong></div>`;
out+=`<div class="stats">${stat('Routed input events',r.detection.input_events??'N/A')}${stat('Detection predictions',r.detection.predictions.count)}${stat('Detection alerts',r.detection.alerts.count)}${stat('Independent verified incidents',r.detection.verified_incidents??'Not established')}</div>`;
out+=`<section class="section"><h2>Detection readiness</h2><p class="warn">${esc(r.detection.pipeline_state)} — this is not proof all five agents detected the same attack.</p><table><thead><tr><th>Agent</th><th>Status</th><th>Predictions</th><th>Alerts</th></tr></thead><tbody>`;
for(const [name,s] of Object.entries(r.detection.agents||{})){out+=`<tr><td>${esc(name)}</td><td>${esc(s.status)}</td><td>${esc(s.predictions??0)}</td><td>${esc(s.alerts??0)}</td></tr>`}out+='</tbody></table></section>';
out+='<section class="section"><h2>Federated training → inference</h2>';
if(r.federated){const f=r.federated,m=f.metrics;out+=`<p>Checkpoint SHA256 verified against the inference evaluation. <strong>UNSW-NB15 Traffic Monitor only.</strong></p><div class="stats">${stat('Fed test F1',m.f1==null?'N/A':(m.f1*100).toFixed(2)+'%')}${stat('Fed test recall',m.recall==null?'N/A':(m.recall*100).toFixed(2)+'%')}${stat('Fed test FPR',m.fpr==null?'N/A':(m.fpr*100).toFixed(2)+'%')}${stat('Fed model alerts',m.alerts)}</div><p class="mono">${esc(f.checkpoint)}<br>SHA256: ${esc(f.checkpoint_sha256)}</p><p class="muted">Preprocessor equivalence independently verified: ${esc(f.preprocessing_equivalence_independently_verified)}</p>`}
else{out+='<p>Federated inference not linked to this experiment. RussellMitchell detection is independent of UNSW-NB15 federated checkpoints.</p>'}out+='</section>';
out+=`<section class="section"><h2>Label evaluation caveat</h2><p>${esc(r.evaluation.warning)}</p><p>Annotated-alert overlap: ${esc(r.evaluation.annotated_alerts??'Not reported')}. Stage categories associated with those alerts must not be counted as independent attack-stage detections.</p></section>`;
out+='<section class="section"><h2>Saved detection alerts (first 100)</h2><label>Agent filter: <select id="agent-filter"><option value="">All</option></select></label><div id="alert-table"></div></section>';
el.innerHTML=out;
const rows=r.detection.alerts.first_records||[];const sel=document.getElementById('agent-filter');[...new Set(rows.map(x=>x.agent))].sort().forEach(a=>{const opt=document.createElement('option');opt.value=a;opt.textContent=a;sel.appendChild(opt)});
function display(){const selected=sel.value;const filtered=rows.filter(x=>!selected||x.agent===selected);document.getElementById('alert-table').innerHTML='<table><thead><tr><th>Agent</th><th>Dataset time</th><th>Event ID</th><th>Score</th></tr></thead><tbody>'+filtered.map(a=>`<tr><td>${esc(a.agent)}</td><td>${esc(a.timestamp)}</td><td class="mono">${esc(a.event_id)}</td><td>${esc(a.score)}</td></tr>`).join('')+'</tbody></table>'}sel.addEventListener('change',display);display();
</script></body></html>'''
    return template.replace('__DATA__',payload)


def finalize_run(run_dir, federated_inference=None, require_federated=False):
    root=Path(run_dir)
    summary_path=root/'summary.json'
    if not summary_path.is_file(): raise FileNotFoundError(summary_path)
    summary=read_json(summary_path)
    preds=scan_jsonl(root/'logs'/'agent_events.jsonl',0)
    alerts=scan_jsonl(root/'logs'/'all_alerts.jsonl',100)
    if preds is None or alerts is None: raise FileNotFoundError('Detection JSONL missing')
    if preds['count']!=summary.get('total_predictions') or alerts['count']!=summary.get('model_alerts'):
        raise ValueError('Detection summary disagrees with the actual prediction/alert files')
    fed_dir=Path(federated_inference) if federated_inference else root.parent/(root.name+'_federated_inference')
    fed=check_federated(fed_dir,required=require_federated)
    evaluation_path=root/'stage_detection_evaluation.json'
    evaluation=read_json(evaluation_path) if evaluation_path.exists() else {}
    maybe_overlap=evaluation.get('model_alerts_with_attack_labels')
    existing=root/'end_to_end_report.json'
    existing_report=read_json(existing) if existing.exists() else {}
    if existing_report.get('federated_training_executed') and not fed:
        raise ValueError('Run records federated training, but no matching federated inference artifact was found')
    report={'schema_version':1,'generated_at_utc':datetime.now(timezone.utc).isoformat(),
        'run_directory':str(root.resolve()),
        'detection':{'dataset':summary.get('dataset_id'), 'site_id':summary.get('site_id'),
          'input_events':summary.get('routing_events'), 'pipeline_state':summary.get('pipeline_state'),
          'coordination_state':summary.get('coordination_state'), 'agents':summary.get('agents',{}),
          'predictions':{'count':preds['count'],'per_agent':preds['per_agent']}, 'alerts':alerts,
          'verified_incidents':summary.get('verified_incidents')},
        'federated':fed,
        'evaluation':{'present':bool(evaluation),
          'annotated_alerts':len(maybe_overlap) if isinstance(maybe_overlap,list) else None,
          'warning':'Broad source-event windows may overlap thousands of labels; overlap is not event-level detection, and unmatched alerts are not automatically false positives.'},
        'pipeline_report_present':bool(existing_report),
        'limitations':['Original specialist checkpoints are not interchangeable across UNSW-NB15 and RussellMitchell.',
                       'Federated model sharing across sites is distinct from incident coordination across specialists.']}
    atomic_json(root/'dashboard_data.json',report)
    (root/'dashboard.html').write_text(render_html(report),encoding='utf-8')
    if existing_report:
        existing_report['dashboard']={'html':str(root/'dashboard.html'),'data':str(root/'dashboard_data.json')}
        existing_report['federated_checkpoint_handoff_verified']=bool(fed)
        if fed:
            existing_report['federated_inference']=fed['metrics']
            existing_report['federated_checkpoint_sha256']=fed['checkpoint_sha256']
        atomic_json(existing,existing_report)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--federated-inference',type=Path)
    p.add_argument('--require-federated',action='store_true')
    a=p.parse_args()
    r=finalize_run(a.run,a.federated_inference,a.require_federated)
    print('PASS dashboard:',a.run/'dashboard.html')
    print('PASS predictions:',r['detection']['predictions']['count'])
    print('PASS alerts:',r['detection']['alerts']['count'])
    print('Federated checkpoint match:',bool(r['federated']))

if __name__=='__main__': main()
