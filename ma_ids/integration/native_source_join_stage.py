"""Fail-closed bridge from native JSONL exports to candidate campaign input.

Source joins are candidate associations, not independent attribution proof.
Neither metadata nor checkpoint hashes alone verify original-policy replay.
"""
from __future__ import annotations
import hashlib
import json
from collections import Counter
from datetime import datetime
from pathlib import Path
from ma_ids.collaboration.campaign_workflow import AGENTS, TYPES, INDICATORS

def _sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def _stamp(value):
    if not isinstance(value, str):
        raise ValueError("source observed_at requires timestamp")
    try:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError("invalid timestamp") from exc
    if dt.tzinfo is None or dt.utcoffset() is None:
        raise ValueError("source timestamp lacks timezone")
    return dt.isoformat()

def _identity(row):
    keys = ("agent", "site_id", "dataset_id", "event_id")
    if not isinstance(row, dict) or any(not isinstance(row.get(k), str) or not row[k].strip() for k in keys):
        raise ValueError("missing native export/source identity")
    if row["agent"] not in AGENTS: raise ValueError("unknown specialist")
    return tuple(row[k] for k in keys)

def _jsonl(paths):
    for filename in paths:
        p = Path(filename)
        if not p.is_file(): raise FileNotFoundError(p)
        with p.open(encoding="utf-8") as f:
            for lineno, line in enumerate(f, 1):
                if not line.strip(): continue
                try: obj = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"malformed JSONL {p}:{lineno}") from exc
                yield obj, p, lineno

def stage_native_evidence(exports, source_index, *, project_root):
    """Match exact native export identities to separately supplied source index.

    SHA checks verify source-file bytes, NOT that an indexed event mapping
    is correct. Candidate observations never carry unverified binary votes.
    """
    root = Path(project_root).resolve()
    if not exports or not source_index:
        raise ValueError("native exports and independent source index required")
    index = {}
    for row, path, lineno in _jsonl([source_index]):
        key = _identity(row)
        if key in index: raise ValueError("duplicate source-index identity")
        rel = row.get("source_file")
        digest = row.get("source_file_sha256")
        if not isinstance(rel, str) or not rel or not isinstance(digest, str):
            raise ValueError(f"source path/hash missing at {path}:{lineno}")
        original = (root / rel).resolve()
        if not original.is_relative_to(root) or not original.is_file():
            raise ValueError("source path missing or outside project root")
        if _sha256(original) != digest: raise ValueError("source SHA256 mismatch")
        if row.get("event_kind") not in TYPES: raise ValueError("invalid source event_kind")
        feats = row.get("available_features")
        if not isinstance(feats,list) or not feats or not all(isinstance(x,str) and x for x in feats) or len(set(feats))!=len(feats):
            raise ValueError("native feature names required")
        tags = row.get("indicators")
        if not isinstance(tags,dict) or not tags or set(tags)-INDICATORS or not all(isinstance(x,str) and x.strip() for x in tags.values()):
            raise ValueError("typed, nonempty source indicators required")
        index[key] = dict(row, observed_at=_stamp(row.get("observed_at")))
    packets = []
    blockers = Counter()
    present = set()
    model_positives = Counter()
    for row, path, lineno in _jsonl(exports):
        key = _identity(row)
        if key in present: raise ValueError("duplicate exported observation")
        present.add(key)
        decision = row.get("decision")
        if type(decision) is not int or decision not in (0,1):
            raise ValueError(f"invalid native decision at {path}:{lineno}")
        model_positives[key[0]] += decision
        src = index.get(key)
        if src is None:
            blockers["no_exact_source_index_match"] += 1
            continue
        if key[0]=="lateral_movement" and row.get("algorithm")=="GAT_features_LogisticRegression":
            blockers["GAT_derived_LR_not_original_GAT_policy"] += 1
        packets.append({
            "site_id":key[1],"dataset_id":key[2],"event_id":key[3],"agent":key[0],
            "event_kind":src["event_kind"],"observed_at":src["observed_at"],
            "indicators":src["indicators"],"available_features":src["available_features"],
            "prediction":None,"provenance":"not_verified",
            "source_join_verified":False,"checkpoint_verified":False,
            "native_feature_schema_verified":False,
            "raw_output_reference":f"{path.name}:line:{lineno}"
        })
        blockers["independent_event_join_and_checkpoint_replay_not_verified"] += 1
    report={
        "schema":"maids_native_source_join_stage_v1",
        "source_index_rows":len(index),
        "native_export_rows":len(present),
        "candidate_campaign_observations":len(packets),
        "unmatched_export_rows":len(present)-len(packets),
        "source_native_positive_counts_not_campaign_votes":dict(model_positives),
        "blockers":dict(sorted(blockers.items())),
        "empirical_campaign_metrics_allowed":False,
        "limitations":[
            "Matching a source-file SHA256 does not prove indexed event attribution or native feature ordering.",
            "Source-index indicators/timestamps are externally supplied; independent verification remains required.",
            "Original model decisions are withheld until checkpoint-native replay is independently verified.",
            "This stage creates candidate campaign links, not proven attack classifications."
        ]
    }
    return packets,report
