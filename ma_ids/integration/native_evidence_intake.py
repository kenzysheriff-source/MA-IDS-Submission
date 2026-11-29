"""Read-only readiness audit for original MA-IDS evidence JSONL files.

This module never synthesizes missing timestamps/indicators, verifies a model by
trusting a metadata flag, nor attempts cross-dataset incident attribution.
"""
from collections import Counter
from datetime import datetime
from pathlib import Path
import hashlib
import json

AGENTS = ("traffic_monitor","behavior_analyst","privilege_escalation",
          "file_integrity","lateral_movement")
TYPED_INDICATORS = {"source_ip","destination_ip","host_id","user_id","file_hash"}


def _valid_time(value):
    if not isinstance(value,str): return False
    try:
        d=datetime.fromisoformat(value.replace("Z","+00:00"))
        return d.tzinfo is not None and d.utcoffset() is not None
    except ValueError:
        return False


def _valid_hash(value):
    return isinstance(value,str) and len(value)==64 and all(c in "0123456789abcdef" for c in value)


def audit_native_exports(paths):
    if not paths: raise ValueError("At least one evidence file required")
    info={name:{"records":0,"positives":0,"blockers":Counter(),"source_files":set()} for name in AGENTS}
    sources=[];seen=set()
    for filename in paths:
        p=Path(filename)
        digest=hashlib.sha256(p.read_bytes()).hexdigest()
        count=0
        with p.open(encoding="utf-8") as f:
            for lineno,line in enumerate(f,1):
                if not line.strip():continue
                try:row=json.loads(line)
                except json.JSONDecodeError as exc:raise ValueError(f"{p}:{lineno}: invalid JSON") from exc
                if not isinstance(row,dict):raise ValueError("Expected JSON object")
                name=row.get("agent")
                if name not in info:raise ValueError(f"Unknown specialist {name!r}")
                if type(row.get("decision")) is not int or row["decision"] not in (0,1):
                    raise ValueError(f"{p}:{lineno}: decision must be integer 0/1")
                if any(not isinstance(row.get(k),str) or not row[k] for k in ("site_id","dataset_id","event_id")):
                    raise ValueError(f"{p}:{lineno}: missing source identity")
                key=(row["site_id"],row["dataset_id"],row["event_id"],name)
                if key in seen:raise ValueError("Duplicate evidence identity")
                seen.add(key)
                count+=1;item=info[name];item["records"]+=1;item["positives"]+=row["decision"]
                item["source_files"].add(p.name)
                blockers=[]
                eid=row["event_id"]
                if eid.startswith("validation_position_") or ":row:" in eid or ":position:" in eid:
                    blockers.append("positional_id_needs_independent_source_mapping")
                if not _valid_time(row.get("observed_at") or row.get("timestamp")):
                    blockers.append("missing_source_timestamp")
                tags=row.get("indicators")
                if not isinstance(tags,dict) or not any(k in TYPED_INDICATORS and isinstance(v,str) and v.strip() for k,v in tags.items()):
                    blockers.append("missing_verified_typed_indicators")
                if not _valid_hash(row.get("checkpoint_sha256")):
                    blockers.append("missing_checkpoint_hash")
                if not isinstance(row.get("available_features"),list) or not row["available_features"]:
                    blockers.append("missing_native_feature_names")
                if not row.get("independent_replay_reference"):
                    blockers.append("missing_independent_replay_reference")
                if not row.get("independent_join_reference"):
                    blockers.append("missing_independent_source_join_reference")
                if name=="lateral_movement" and row.get("algorithm")=="GAT_features_LogisticRegression":
                    blockers.append("gat_features_lr_is_not_original_gat_policy")
                item["blockers"].update(blockers)
        sources.append({"filename":p.name,"sha256":digest,"records":count})
    return {"schema":"maids_native_intake_audit_v1","source_files":sources,
       "agents":{name:{"records":v["records"],"positives":v["positives"],
          "source_files":sorted(v["source_files"]),
          "blocker_counts":dict(sorted(v["blockers"].items()))} for name,v in info.items()},
       "correlation_performed":False,"native_models_executed":False,
       "limitations":["The audit does not re-run checkpoints or authenticate source joins.",
          "Source identity, feature compatibility and indicators are never fabricated.",
          "This report is not RQ2/RQ5 performance evidence."]}
