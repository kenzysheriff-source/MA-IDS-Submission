"""Validate archived five-specialist replay files before offline analysis."""
from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "results/maids_integrated/phase6_final_v1"
AGENTS = ("traffic_monitor", "behavior_analyst", "privilege_escalation",
          "file_integrity", "lateral_movement")
ARMS = ("original_frozen_RL","non_RL_source_baseline",
        "isolated_two_feature_head","federated_two_feature_head",
        "isolated_matched_updates_head","personalized_fedavg_head")
ACTIVE = "personalized_fedavg_head"


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for part in iter(lambda: f.read(1<<20), b""):
            h.update(part)
    return h.hexdigest()


def resolve_run(directory=None, base=BASE):
    if directory is not None:
        target = Path(directory).expanduser().resolve()
        if not target.is_dir():
            raise FileNotFoundError("Phase 6 final run directory not found: "+str(target))
        return target
    if not base.is_dir():
        raise FileNotFoundError("No Phase 6 final run exists under "+str(base))
    candidates=sorted(
        (p for p in base.glob("run_*")
         if (p/"PHASE6B_FIVE_AGENT_PROTOTYPE.json").is_file()),
        reverse=True,
    )
    if not candidates:
        raise FileNotFoundError("No completed Phase 6B prototype output found")
    return candidates[0].resolve()


def read_verified_replay(run_dir):
    """Reject altered or incomplete Phase6 runs before serving any event."""
    root=Path(run_dir).resolve()
    summary_file=root/"PHASE6B_FIVE_AGENT_PROTOTYPE.json"
    audit_file=root/"PHASE6A_FROZEN_EVIDENCE.json"
    model_file=root/"PHASE6A_FROZEN_COORDINATOR_WEIGHTS.json"
    for f in (summary_file,audit_file,model_file):
        if not f.is_file():
            raise FileNotFoundError("Missing frozen Phase6 prerequisite: "+str(f))
    summary=json.loads(summary_file.read_text(encoding="utf-8"))
    audit=json.loads(audit_file.read_text(encoding="utf-8"))
    if (summary.get("schema")!="maids_phase6_source_frozen_integrated_replay_v1"
            or summary.get("phase6a_status")!="FROZEN_SOURCE_SHA_AND_SIX_ARM_REPLAY_METRICS_VERIFIED"
            or summary.get("phase6b_status")!="FIVE_SPECIALIST_PERSONALIZED_INFERENCE_REPLAY_GENERATED"
            or summary.get("active_prototype_policy")!=ACTIVE
            or summary.get("source_new_independent_holdout") is not False
            or summary.get("live_sensor_ingestion_implemented") is not False
            or set(summary.get("agents",{}))!=set(AGENTS)):
        raise ValueError("Not a completed real-source Phase6 verified five-agent replay")
    if audit.get("phase6a_status")!=summary["phase6a_status"]:
        raise ValueError("Phase6A frozen evidence status differs from prototype")
    for key in ("source_report_sha256","frozen_native_score_report_sha256",
                "frozen_coordinator_weights_sha256"):
        if not (isinstance(summary.get(key),str)
                and audit.get(key)==summary[key]):
            raise ValueError("Phase6 audit/prototype identity mismatch: "+key)
    if sha(model_file)!=summary["frozen_coordinator_weights_sha256"]:
        raise ValueError("Frozen federated/personalized coordinator model was changed")
    model=json.loads(model_file.read_text(encoding="utf-8"))
    if (model.get("schema")!="maids_phase6_frozen_head_parameters_v1"
            or set(model.get("personalized_federated_coefficients",{}))!=set(AGENTS)):
        raise ValueError("Invalid archived original-five personalized coordinator")
    metadata=summary.get("output_files",{}).get("all_test_events",{})
    expected_sha=metadata.get("sha256")
    source=root/"frozen_five_specialist_replay.jsonl"
    if not source.is_file() or not expected_sha or sha(source)!=expected_sha:
        raise ValueError("Archived Phase6 original source-native event stream changed")
    alert_meta=summary.get("output_files",{}).get("alerts",{})
    alert_file=root/"unified_personalized_alerts.jsonl"
    if not alert_file.is_file() or sha(alert_file)!=alert_meta.get("sha256"):
        raise ValueError("Archived personalized alert output was changed")
    counts=Counter()
    alarms=Counter()
    unique=set()
    expected_alert_source_ids=[]
    per_agent={name:[] for name in AGENTS}
    with source.open("r",encoding="utf-8") as f:
        for lineno,line in enumerate(f,1):
            if not line.strip():
                continue
            event=json.loads(line)
            name=event.get("agent")
            rid=event.get("original_source_event_id")
            if (event.get("schema")!="maids_five_specialist_replay_event_v1"
                    or name not in per_agent or not isinstance(rid,str) or not rid
                    or (name,rid) in unique
                    or event.get("shared_episode_id") is not None
                    or event.get("shared_episode_verified") is not False
                    or event.get("source_split")!="original_heldout_test_previously_reviewed"
                    or event.get("ground_truth_in_decision_payload") is not False
                    or event.get("active_replay_policy")!=ACTIVE
                    or any(k in event for k in ("label","truth","is_attack","ground_truth"))):
                raise ValueError(f"Incorrect source provenance or ground-truth exposure at line {lineno}")
            selected=event.get("decisions",{})
            if set(selected)!=set(ARMS):
                raise ValueError(f"Missing original 6 model decisions at line {lineno}")
            for arm,data in selected.items():
                score=data.get("score")
                if (data.get("decision") not in ("ALERT","NO_ALERT")
                        or not isinstance(score,(int,float)) or not math.isfinite(score)):
                    raise ValueError(f"Invalid recorded {arm} detector score or decision at line {lineno}")
            if event.get("active_decision")!=selected[ACTIVE]["decision"]:
                raise ValueError(f"Active personalized FL decision mismatch at line {lineno}")
            proof=summary["agents"][name]
            if (event.get("source_checkpoint_sha256")!=proof["original_checkpoint_sha256"]
                    or not isinstance(event.get("source_dataset"),str)):
                raise ValueError(f"Original checkpoint source mismatch at line {lineno}")
            unique.add((name,rid))
            counts[name]+=1
            alarms[name]+=int(event["active_decision"]=="ALERT")
            if event["active_decision"]=="ALERT":
                expected_alert_source_ids.append((name,rid))
            per_agent[name].append(event)
    for name in AGENTS:
        proof=summary["agents"][name]
        if (counts[name]!=proof["test_replay_records"]
                or alarms[name]!=proof["alert_count_active_policy"]
                or counts[name]<1):
            raise ValueError("Original source playback count mismatch for "+name)
    if (sum(counts.values())!=summary.get("total_inferences")
            or sum(alarms.values())!=summary.get("total_alerts")):
        raise ValueError("Global archived five-agent replay counts do not match")
    recorded_alert_source_ids=[]
    with alert_file.open("r",encoding="utf-8") as source_alerts:
        for line in source_alerts:
            if not line.strip():
                continue
            alert=json.loads(line)
            if (alert.get("active_decision")!="ALERT"
                    or alert.get("shared_episode_id") is not None
                    or alert.get("ground_truth_in_decision_payload") is not False):
                raise ValueError("Archived Phase6 alert stream contains non-alerts or invalid source claims")
            recorded_alert_source_ids.append((alert.get("agent"),alert.get("original_source_event_id")))
    if recorded_alert_source_ids!=expected_alert_source_ids:
        raise ValueError("Archived source-native alerts do not match the original replay decisions")
    # Separate experimental cohorts are interleaved for DEMONSTRATION only.
    # No cross-dataset chronology or shared-episode identity is inferred.
    interleaved=[]
    max_count=max(counts.values())
    for i in range(max_count):
        for name in AGENTS:
            if i<len(per_agent[name]):
                interleaved.append(per_agent[name][i])
    if len(interleaved)!=summary["total_inferences"]:
        raise AssertionError("Five-source original events lost during interleaving")
    return {
        "root":root,
        "summary":summary,
        "events":interleaved,
        "verified_source_sha256":expected_sha,
        "source_original_order":"source-native per-agent order maintained, inter-agent round-robin is demonstration order only",
        "per_agent_totals":{a:counts[a] for a in AGENTS},
        "per_agent_alert_totals":{a:alarms[a] for a in AGENTS},
    }
