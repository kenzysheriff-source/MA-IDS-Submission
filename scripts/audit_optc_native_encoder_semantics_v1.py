#!/usr/bin/env python3
"""Original frozen five -> OpTC: native semantic compatibility assessment.

Reads REAL repository training-time encoder artifacts and OpTC manifests.
It does not assert that similarly named counters are equivalent observations.
It does not execute models, train, impute, infer labels, or fabricate events.

The point of this experiment gate is to prevent a data router from disguising
an aggregated OpTC host-window as a source-native UNSW packet, CERT user
hour, ADFA syscall sequence, SILRAD Sysmon event or LANL GAT embedding.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
from datetime import datetime,timezone
from pathlib import Path

VIEWS={
 "traffic_monitor":"traffic",
 "behavior_analyst":"behavior",
 "privilege_escalation":"privesc",
 "file_integrity":"files",
 "lateral_movement":"lateral",
}
SOURCE={
 "traffic_monitor":{
  "native_source":"UNSW-NB15 official",
  "native_encoder":"ma_ids/datasets/unsw_nb15.py and ma_ids/datasets/base.py",
  "expected":"Official UNSW training-fit numerical/categorical transformer (192-feature checkpoint input)",
  "must_verify":["Native UNSW raw flow/packet semantic fields (including required protocol/service/state and statistics)",
                 "Exact training-fitted categorical vocabulary and numerical transformer",
                 "Equivalent observation granularity, units, temporal aggregation and missing-value semantics"]},
 "behavior_analyst":{
  "native_source":"CERT R4.2 user activity",
  "native_encoder":"scripts/train_agent2_cert_ppo.py",
  "expected":"Eight per-user behavioural features with log1p and original training-only RobustScaler",
  "must_verify":["Same user-identity and temporal window definitions",
                 "Exact original seven count semantics (logon, logoff, device, http, email, file)",
                 "Real off-hours ratio and original training-fitted RobustScaler",
                 "No substitution of eCAR process actions for CERT email or device telemetry"]},
 "privilege_escalation":{
  "native_source":"ADFA-LD syscall traces",
  "native_encoder":"scripts/train_privilege_sac_ngram.py and ma_ids/integration/agent3_detector.py",
  "expected":"Observed ordered syscall IDs in 30-token windows -> saved 3/5/7-gram vocabulary and original scaler",
  "must_verify":["Observed ordered ADFA-compatible syscall ID sequence, NOT aggregate event counts",
                 "Original saved vocabulary, scaler and selected SAC checkpoint",
                 "Identical trace/window grouping and selected threshold"]},
 "file_integrity":{
  "native_source":"SILRAD Sysmon file-focused events",
  "native_encoder":"scripts/prepare_silrad.py",
  "expected":"Exactly ordered SILRAD numerical event columns -> original training-fitted StandardScaler",
  "must_verify":["Matching original SILRAD event.code semantics (11, 15 and 23)",
                 "Exact original ordered 35 numeric features, not 15-minute host counts",
                 "Original fitted scaler and calibration"]},
 "lateral_movement":{
  "native_source":"LANL authentication graph and A3C",
  "native_encoder":"scripts/train_lanl_a3c.py and scripts/train_lanl_a3c_v3.py",
  "expected":"16 GAT source + 16 GAT destination embeddings + 10 behavior + 2 known flags, native scaled order",
  "must_verify":["Original graph construction and node/edge identity semantics",
                 "Source and destination GAT embeddings calculated by the validated training-time graph procedure",
                 "Ten exact authentication-context features and known-node masks",
                 "Native scaler, model weights, and precomputed embedding provenance"]},
}

def digest(path):
 h=hashlib.sha256()
 with path.open("rb") as stream:
  for chunk in iter(lambda:stream.read(1048576),b""):h.update(chunk)
 return h.hexdigest()

def manifest_json(path):
 if not path.is_file():return None
 x=json.loads(path.read_text(encoding="utf8"))
 if not isinstance(x,dict):raise ValueError("Expected a JSON object at "+str(path))
 return x

def literal_assignments(path,names):
 if not path.is_file():return {}
 tree=ast.parse(path.read_text(encoding="utf8"))
 out={}
 for node in tree.body:
  if isinstance(node,ast.Assign):
   for target in node.targets:
    if isinstance(target,ast.Name) and target.id in names:
     try:out[target.id]=ast.literal_eval(node.value)
     except (ValueError,TypeError):pass
 return out

def run(a):
 root=a.code_root.expanduser().resolve()
 data=a.data_root.expanduser().resolve()
 build=(a.build if a.build.is_absolute() else data/a.build).resolve()
 out=a.output.expanduser().resolve()
 if out.exists():raise FileExistsError("Report output folder already exists")
 op=manifest_json(build/"manifest.json")
 if op is None:raise FileNotFoundError(build/"manifest.json")
 cert=literal_assignments(root/"scripts/train_agent2_cert_ppo.py",{"FEATURES"})
 lanl=literal_assignments(root/"scripts/train_lanl_a3c.py",{"BEHAVIOR_FEATURES","OBSERVATION_DIM"})
 silrad=manifest_json(data/"data/silrad_processed_v1/manifest.json")
 report={"schema":"maids_original_frozen_opct_semantic_contract_gate_v1",
  "created_utc":datetime.now(timezone.utc).isoformat(),
  "status":"NO_ORIGINAL_OPTC_ENCODER_EQUIVALENCE_ATTESTATIONS",
  "source_build":str(build),
  "source_build_manifest_sha256":digest(build/"manifest.json"),
  "train_encoder_code_root":str(root),"native_checkpoint_inference_performed":False,
  "model_weights_modified":False,"feature_imputation_performed":False,
  "roles":{}}
 for agent,view in VIEWS.items():
  m=op.get("views",{}).get(view,{})
  fields=m.get("feature_columns",[])
  if not isinstance(fields,list) or not all(isinstance(x,str) for x in fields):
   raise ValueError("Invalid OpTC manifest feature names for "+view)
  viewpath=build/"views"/f"{view}.parquet"
  if not viewpath.is_file():raise FileNotFoundError(viewpath)
  expected={
   "traffic_monitor":{"native_feature_count":192,"original_feature_names":None},
   "behavior_analyst":{"native_feature_count":len(cert.get("FEATURES",[])) or None,
                       "original_feature_names":cert.get("FEATURES")},
   "privilege_escalation":{"native_feature_count":384,
                           "original_feature_names":None},
   "file_integrity":{"native_feature_count":len(silrad.get("features",[])) if silrad else None,
                     "original_feature_names":silrad.get("features") if silrad else None},
   "lateral_movement":{"native_feature_count":lanl.get("OBSERVATION_DIM",44),
                       "original_feature_names":None},
  }[agent]
  known_native=expected["original_feature_names"]
  identical_names=sorted(set(fields)&set(known_native)) if known_native else []
  no_native=set(known_native or [])-set(fields)
  role={**SOURCE[agent],**expected,
       "opct_view":view,"opct_view_feature_count":len(fields),
       "opct_view_fields":fields,"opct_view_file_sha256":digest(viewpath),
       "literal_native_name_overlap":identical_names,
       "native_names_absent_from_optc":sorted(no_native),
       "native_encoder_reconstruction_verified":False,
       "source_inference_eligibility":"ABSTAIN",
       "blocker":"No verified, byte-traceable reconstruction of native model semantics from these OpTC feature views",
       "audit_warning":"Even an identical column name is NOT proof of identical meaning, sampling window or units."}
  report["roles"][agent]=role
 out.mkdir(parents=True,exist_ok=False)
 (out/"SEMANTIC_GATE.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf8")
 lines=["# OpTC -> original frozen MA-IDS checkpoint semantic gate","",
 "**No compatible frozen checkpoint was certified by this audit. No native model was executed.**","",
 f"OpTC build: `{build}`","",
 "| Original specialist | Source | OpTC count | Original input count | Verified? |",
 "|---|---|---:|---:|---|"]
 for agent,role in report["roles"].items():
  lines.append(f"| {agent} | {role['native_source']} | {role['opct_view_feature_count']} | {role['native_feature_count'] or 'unknown'} | No |")
 lines+=["","## Native input reconstruction requirements"]
 for agent,r in report["roles"].items():
  lines.extend(["",f"### {agent}",f"Original encoder: `{r['native_encoder']}`",
                "Required checks:"]+["- "+v for v in r["must_verify"]])
  if r["original_feature_names"] is not None:
   lines.append("Exact native feature names found verbatim in OpTC view: "+
                (", ".join(r["literal_native_name_overlap"]) or "(none)"))
 lines+=["","## Valid result classification",
  "- **Completed:** real OpTC intake, five role views and campaign label coverage.",
  "- **Blocked:** unmodified original frozen five checkpoints scoring OpTC.",
  "- **Not measured:** real collaboration ON/OFF improvement with those five checkpoint predictions.",
  "- Existing original five source-native predictions are still valid **on their own native sources**.",
  "- No input filling or fabricated packet transformation is allowed.",
  "- An OpTC-trained five-role experiment is a *separate* study, not replacement of original frozen checkpoint evidence."]
 (out/"REPORT.md").write_text("\n".join(lines)+"\n",encoding="utf8")
 print("STATUS:",report["status"])
 for agent,r in report["roles"].items():
  print(agent,"OpTC=",r["opct_view_feature_count"],
        "native=",r["native_feature_count"],"READY=NO")
 print("REPORT:",out/"REPORT.md")

def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument("--code-root",type=Path,default=Path.cwd())
 p.add_argument("--data-root",type=Path,required=True)
 p.add_argument("--build",type=Path,default=Path("data/optc/build_complete_v1"))
 p.add_argument("--output",type=Path,required=True)
 run(p.parse_args())
if __name__=="__main__":main()
