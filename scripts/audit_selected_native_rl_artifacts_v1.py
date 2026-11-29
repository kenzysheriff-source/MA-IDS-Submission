#!/usr/bin/env python3
"""Narrow, read-only inventory of selected ORIGINAL five RL model artifacts.

Does NOT label any cross-dataset reference observation a shared incident.
Uses documented selected-model paths and native source compatibility gates.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path

SPECS={
 "traffic_monitor":{
   "checkpoints":["results/unsw_nb15_official/traffic_monitor/seed0/best_checkpoint.zip",
                   "results/nsl_kdd/traffic_monitor/seed0/best_checkpoint.zip"],
   "native_training_source":["data/unsw_nb15","data/UNSW-NB15"]},
 "behavior_analyst":{
   "checkpoints":["results/agent2_cert_ppo_pilot_v1/ppo_50000.zip"],
   "validation":["results/agent2_cert_ppo_pilot_v1/validation_results.json"],
   "native_training_source":["data/cert_behavior_v1/behavior_windows.csv"]},
 "privilege_escalation":{
   "checkpoints":["results/adfa_ld_encoder_comparison/ngram/privilege_escalation/seed42/best_checkpoint.zip"],
   "native_training_source":["data/ADFA-LD/ADFA-LD","data/processed/adfa_ld_frozen"]},
 "file_integrity":{
   "checkpoints":["results/silrad_dqn_file_v1/best_checkpoint.zip"],
   "calibration":["results/silrad_dqn_file_v1/best_checkpoint.calibration.json"],
   "native_training_source":["data/silrad_processed_v1/file_focused.npz"]},
 "lateral_movement":{
   "checkpoints":["results/lanl_agent5_a3c_v3/a3c_model.pt"],
   "scaler":["results/lanl_agent5_a3c_v3/feature_scaler.npz"],
   "validation":["results/lanl_agent5_a3c_v3/training_manifest.json"],
   "native_training_source":["data/lanl_agent5_v1/a3c_observations.csv"]},
}
def describe(root,paths):
    return [{"path":s,"exists":(root/s).is_file() if (root/s).suffix else (root/s).exists(),
             "bytes":(root/s).stat().st_size if (root/s).is_file() else None}
            for s in paths]
def inspect(root):
    config=root/"config/shared_scenario_agent_inputs.json"
    shared={}
    if config.is_file():
        shared=json.loads(config.read_text(encoding="utf8")).get("agents",{})
    info={}
    for agent,spec in SPECS.items():
        found={k:describe(root,v) for k,v in spec.items()}
        selected=shared.get(agent)
        info[agent]={"artifacts":found,
            "shared_scenario_input_declared":isinstance(selected,dict),
            "shared_scenario_mode":selected.get("mode") if isinstance(selected,dict) else None,
            "selected_checkpoint_present":any(x["exists"] for x in found["checkpoints"]),
            "source_compatible_for_shared_incident":"NOT_VERIFIED"}
    return {"schema":"maids_selected_native_rl_artifact_inventory_v1",
       "purpose":"File presence only, not inference readiness or same-event collaboration",
       "selected_models":info,
       "common_incident_evidence_status":"NOT_VERIFIED",
       "warnings":[
          "A2 original selected PPO requires CERT 8-feature data and CERT source identity.",
          "A5 original selected actor-critic requires 44 LANL graph features and LANL source identity.",
          "A1 checkpoint may have changed between UNSW/NSL training; use validated scaler/encoder.",
          "A3 source traces and A4 Sysmon-like inputs do not follow from generic Linux logs.",
          "Using native reference datasets for five separate inference calls is not one shared attack.",
          "Do not rename dataset_id or create fake zero-valued features to pass validation gates."
       ]}
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path("."))
    p.add_argument("--output",type=Path,default=Path("results/maids_integrated/selected_native_rl_inventory_v1.json"))
    a=p.parse_args()
    root=a.root.resolve()
    out=(root/a.output).resolve()
    if not out.is_relative_to(root):
        p.error("Output outside project")
    if out.exists():
        p.error("Refusing to replace existing audit")
    report=inspect(root)
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print("Selected native RL inventory:",out)
    for k,v in report["selected_models"].items():
        print(k,"checkpoint_present=",v["selected_checkpoint_present"],
              "scenario_input_declared=",v["shared_scenario_input_declared"],
              "cross_model_shared_incident=NOT_VERIFIED")
if __name__=="__main__":
    main()
