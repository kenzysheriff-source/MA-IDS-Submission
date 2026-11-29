#!/usr/bin/env python3
"""Read-only original-five checkpoint vs DARPA OpTC input compatibility gate.

No inference, training, fabricated feature mapping, model loads, or OpTC
incident evaluation. A matching numeric dimension is NEVER compatibility
proof. Only original training encoder identity and input semantics can
authorize a frozen checkpoint to process a new dataset.
"""
from __future__ import annotations
import argparse,hashlib,json,sys,zipfile
from datetime import datetime,timezone
from pathlib import Path

CONTRACTS={
"traffic_monitor":{"source":"UNSW-NB15","algorithm":"DQN","view":"traffic","original_input_dim":192,"contract":"UNSW official 192-feature encoding"},
"behavior_analyst":{"source":"CMU-CERT","algorithm":"PPO","view":"behavior","original_input_dim":8,"contract":"CERT original 8-feature behavior encoding"},
"privilege_escalation":{"source":"ADFA-LD","algorithm":"SAC","view":"privesc","original_input_dim":None,"contract":"ADFA syscall sequence encoder (shape requires exact original manifest)"},
"file_integrity":{"source":"SILRAD","algorithm":"DQN","view":"files","original_input_dim":35,"contract":"SILRAD 35-feature event encoder"},
"lateral_movement":{"source":"LANL","algorithm":"GAT-conditioned A3C","view":"lateral","original_input_dim":44,"contract":"LANL 44-feature graph-conditioned A3C contract; actual GAT encoder must be verified"}}
def digest(p):
 h=hashlib.sha256()
 with p.open("rb") as f:
  for b in iter(lambda:f.read(1024*1024),b""):h.update(b)
 return h.hexdigest()
def manifest_info(path):
 if not path.is_file():return {"present":False}
 try:
  x=json.loads(path.read_text(encoding="utf-8"))
  return {"present":True,"sha256":digest(path),"top_level_keys":sorted(x) if isinstance(x,dict) else [],"views":{k:{"feature_count":len(v.get("feature_columns",[])),"feature_columns":v.get("feature_columns",[])} for k,v in x.get("views",{}).items()} if isinstance(x,dict) else {},"days":x.get("days") if isinstance(x,dict) else None}
 except (OSError,ValueError) as e:return {"present":True,"read_error":str(e)}
def parquet_schema(p):
 if not p.is_file():return {"present":False}
 o={"present":True,"bytes":p.stat().st_size}
 try:
  import pyarrow.parquet as pq
  s=pq.ParquetFile(p).schema_arrow
  o.update({"columns":s.names,"row_groups":pq.ParquetFile(p).metadata.num_row_groups,"rows":pq.ParquetFile(p).metadata.num_rows})
 except (ImportError,OSError,ValueError,TypeError) as e:o["schema_error"]=str(e)
 return o
def inspect_checkpoints(root,agent):
 # Only inventory local files; do not load models or attempt dimension probing.
 folder=root/"checkpoints"
 picks=[]
 if not folder.exists():return picks
 terms={"traffic_monitor":("unsw","traffic_monitor"),"behavior_analyst":("cert","behavior_analyst"),
        "privilege_escalation":("adfa","privilege_escalation"),"file_integrity":("silrad","file_integrity"),
        "lateral_movement":("lanl","lateral_movement")}[agent]
 for p in folder.rglob("*"):
  if not p.is_file() or p.suffix.lower() not in (".zip",".pt",".pth",".pkl",".json"):continue
  name=str(p.relative_to(folder)).lower()
  if not all(word in name for word in terms):continue
  picks.append({"path":str(p),"bytes":p.stat().st_size,"sha256":digest(p) if p.stat().st_size<150000000 else None})
  if len(picks)>=20:break
 return picks
def run(root,build,out):
 if out.exists():raise FileExistsError("Output exists: "+str(out))
 manifest=manifest_info(build/"manifest.json")
 view_schemas={v:parquet_schema(build/"views"/(v+".parquet")) for v in ("traffic","behavior","privesc","files","lateral")}
 incident_path=build/"incidents.json"
 incidents={"present":incident_path.is_file()}
 if incident_path.is_file():
  incidents["sha256"]=digest(incident_path)
  try:
   o=json.loads(incident_path.read_text(encoding="utf-8"))
   incidents["count"]=len(o) if isinstance(o,list) else None
   incidents["first_entry_keys"]=sorted(o[0]) if isinstance(o,list) and o and isinstance(o[0],dict) else []
  except (OSError,ValueError) as e:incidents["read_error"]=str(e)
 roles={}
 for name,c in CONTRACTS.items():
  view=c["view"]; m=manifest.get("views",{}).get(view,{})
  declared=m.get("feature_columns") if isinstance(m,dict) else None
  feature_names=declared if isinstance(declared,list) else []
  dim=len(feature_names) if declared is not None else None
  expected=c["original_input_dim"]
  reasons=[]
  if dim is None:reasons.append("OPTC view feature schema not present in manifest")
  if expected is None:reasons.append("Original frozen input shape requires exact checkpoint+encoder manifest")
  elif dim is not None and dim!=expected:reasons.append(f"Direct input width mismatch: OpTC={dim}, original={expected}")
  if not view_schemas[view]["present"]:reasons.append("Built OpTC feature parquet is absent")
  elif "columns" in view_schemas[view]:
   missing=sorted(set(feature_names)-set(view_schemas[view]["columns"]))
   if missing:reasons.append("Declared OpTC features missing from built view: "+",".join(missing[:12]))
  reasons.append("No independent original-encoder-to-OpTC feature semantic equivalence attestation supplied")
  roles[name]={**c,"optc_view_feature_count":dim,"optc_feature_names":feature_names,
   "view_file":str(build/"views"/(view+".parquet")),
   "view_parquet":view_schemas[view],"candidate_original_checkpoint_files":inspect_checkpoints(root,name),
   "direct_dimension_compatible":bool(expected is not None and dim is not None and expected==dim),
   "checkpoint_native_opct_input_verified":False,
   "readiness":"INCOMPATIBLE_DIRECT_INPUT" if expected is not None and dim is not None and expected!=dim else "BLOCKED_UNTIL_NATIVE_FEATURE_SEMANTICS_VERIFIED",
   "reasons":reasons}
 report={"schema":"maids_original_five_frozen_opct_compatibility_gate_v1",
   "generated_utc":datetime.now(timezone.utc).isoformat(),"status":"COMPATIBILITY_AUDIT_NOT_AN_INFERENCE_RUN",
   "project_root":str(root),"opct_build":str(build),
   "build_manifest":manifest,"built_incidents":incidents,
   "roles":roles,"native_inference_run":False,"cross_agent_improvement_measured":False,
   "truth_not_used_for_feature_conversion":True,
   "rules":["Original checkpoint weights remain frozen.",
    "Matching feature counts is not evidence of equivalent encoding or units.",
    "Do not use labels, attack stage, or incident IDs to derive native inference features.",
    "Do not zero-pad, repeat, rename, or learn transformations on the test campaign.",
    "Per-agent compatibility requires training-time encoder, feature order, normalizer, and graph/syscall state provenance.",
    "Any incompatible agent abstains; original-five results must not be silently replaced by OpTC-trained agents.",
    "OpTC labels support experiment design, not proof of original checkpoint compatibility.",
    "The original five same-campaign ON/OFF effect remains unverified until genuine native compatible inference is executed."]}
 out.mkdir(parents=True,exist_ok=False)
 (out/"report.json").write_text(json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False,default=str)+"\n",encoding="utf8")
 lines=["# Frozen original-five checkpoint / OpTC compatibility gate","",
  "**Audit only — no model run or incident performance result.**","",
  f"OpTC build: `{build}`",
  f"Manifest present: {manifest.get('present',False)}; incidents present: {incidents['present']} (count: {incidents.get('count','unknown')})","",
  "| Agent | Original source | Expected input | OpTC feature count | Readiness |",
  "|---|---|---:|---:|---|"]
 for a,r in roles.items():
  lines.append(f"| {a} | {r['source']} | {r['original_input_dim'] or 'unknown'} | {r['optc_view_feature_count'] if r['optc_view_feature_count'] is not None else 'unknown'} | {r['readiness']} |")
 lines.extend(["","## Next checks"])
 for a,r in roles.items():
  lines.append("### "+a)
  for reason in r["reasons"]:lines.append("- "+reason)
  lines.append(f"- Checkpoint file matches under checkpoints/: {len(r['candidate_original_checkpoint_files'])} (not necessarily the validated frozen checkpoint)")
 lines+=["","**Do not run original models on OpTC until original training-time encoders are proven compatible with the same OpTC features.**",
  "For unsupported modalities, abstain rather than produce negative or invented scores."]
 (out/"REPORT.md").write_text("\n".join(lines)+"\n",encoding="utf8")
 print("STATUS:",report["status"])
 print("Original checkpoint ready to score OpTC:",sum(r["checkpoint_native_opct_input_verified"] for r in roles.values()),"/5")
 for a,r in roles.items():print(a,r["optc_view_feature_count"],r["readiness"])
 print("OUTPUT:",out/"REPORT.md")
def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument("--root",type=Path,required=True)
 p.add_argument("--build",type=Path,default=Path("data/optc/build_automation_v1"))
 p.add_argument("--output",type=Path,required=True)
 a=p.parse_args();root=a.root.expanduser().resolve()
 build=(a.build if a.build.is_absolute() else root/a.build).resolve()
 out=(a.output if a.output.is_absolute() else root/a.output).resolve()
 if not root.is_dir():p.error("Project directory not found")
 if out.exists():p.error("Output already exists")
 run(root,build,out)
if __name__=="__main__":main()
