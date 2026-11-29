#!/usr/bin/env python3
"""Recalculate saved five-seed compatible UNSW federation comparison and DP sweep.

Not a fresh federated training run. The DNN and federated DQN use different
architectures, objectives and decision rules: do NOT interpret the F1 gap as
the isolated causal cost of federation. Local raw data does not by itself prove
formal privacy or protection against model-update leakage.
"""
import argparse,hashlib,json,statistics
from pathlib import Path
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def evaluate(central,dp):
    a=json.loads(central.read_text(encoding="utf-8"))
    b=json.loads(dp.read_text(encoding="utf-8"))
    if a.get("schema")!="maids_centralized_unsw_supervised_dnn_five_seed_v1":
        raise ValueError("central source schema mismatch")
    if len(a.get("results",[]))!=5 or a["test_rows"]!=82332:
        raise ValueError("five central DNN runs required")
    original=b["runs"]
    zero=[x for x in original if float(x["noise_multiplier"])==0.0]
    if len(zero)!=5 or set(x["seed"] for x in zero)!=set(a["seeds"]):
        raise ValueError("five matched seed identifiers required")
    for metric in ("f1","recall","false_positive_rate","pr_auc"):
        measured=statistics.mean(x["test"][metric] for x in a["results"])
        if abs(measured-a["summary"][metric]["mean"])>1e-8:
            raise ValueError("central saved mean does not match individual runs")
    def avg(rows,metric):return statistics.mean(float(x["test"][metric]) for x in rows)
    metrics=("f1","recall","false_positive_rate","pr_auc")
    fed={name:avg(zero,name) for name in metrics}
    central_metrics={name:a["summary"][name]["mean"] for name in metrics}
    sweep=[]
    for sigma in sorted({float(x["noise_multiplier"]) for x in original}):
        group=[x for x in original if float(x["noise_multiplier"])==sigma]
        if len(group)!=5:raise ValueError("Five seeds required for each noise multiplier")
        sweep.append({"sigma":sigma,"mean_f1":avg(group,"f1"),
                      "epsilon_upper_bound_values":[x.get("epsilon_upper_bound") for x in group]})
    return {"schema":"maids_scoped_fl_claim_evidence_v1",
      "same_official_UNSW_test_size":a["test_rows"],"seeds":a["seeds"],
      "centralised_DNN":central_metrics,"federated_DQN_no_noise":fed,
      "delta_f1_federated_minus_central":fed["f1"]-central_metrics["f1"],
      "privacy_noise_sweep":sweep,
      "fl_vs_local_head_claim":"NOT_ASSESSED_BY_THESE_TWO_REPORTS_use_original_six_arm_paired_data",
      "raw_data_locality":"federated_training_is_defined_without_centralising_raw_events",
      "formal_privacy_claim":"ONLY_ACCOUNTED_SCOPED_SITE_NOISE_CONFIGURATION_not_global_guarantee",
      "comparability_warning":"different architecture_training_objective_and_operating_point",
      "sha256":{str(central):sha(central),str(dp):sha(dp)}}
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--central-report",type=Path,required=True)
    p.add_argument("--dp-report",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    x=p.parse_args()
    if x.output.exists():raise FileExistsError("Refusing to overwrite existing evidence")
    v=evaluate(x.central_report,x.dp_report)
    x.output.parent.mkdir(parents=True,exist_ok=True)
    x.output.write_text(json.dumps(v,indent=2,sort_keys=True)+"\n")
    print(json.dumps(v,indent=2))
if __name__=="__main__":main()
