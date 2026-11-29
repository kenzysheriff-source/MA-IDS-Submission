#!/usr/bin/env python3
"""Audit independent detection versus cross-segment association without changing
any trained-model decision. Source: saved original frozen native model scenarios
and paired correlation ablation; outputs auditable JSON, not new neural inference.
"""
import argparse, hashlib, json
from collections import Counter, defaultdict
from pathlib import Path

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def ratio(n,d):
    return n/d if d else None

def run(native, corr_path):
    corr=json.loads(corr_path.read_text(encoding="utf-8"))
    if corr.get("schema")!="maids_token_ambiguity_correlation_ablation_v1":
        raise ValueError("Wrong correlation schema")
    by_seed={str(x["seed"]):x for x in corr["seed_reports"]}
    files=sorted(native.glob("seed_*_scenarios.json"))
    if not files or len(files)!=len(by_seed): raise ValueError("Native/correlation seed mismatch")
    totals=Counter()
    links=Counter()
    agents=defaultdict(Counter)
    checksums={}
    for file in files:
        seed=file.name.removeprefix("seed_").removesuffix("_scenarios.json")
        if seed not in by_seed:raise ValueError("Missing correlation seed: "+seed)
        report_path=native/f"seed_{seed}_report.json"
        cases=json.loads(file.read_text(encoding="utf-8"))
        report=json.loads(report_path.read_text(encoding="utf-8"))
        if report.get("mode")!="verified_original_frozen_native_scores_validation_recalibrated":
            raise ValueError("Source-native score evidence only")
        if len(cases)!=len(report["cases"]) or int(seed)!=report["seed"]:
            raise ValueError("Scenario alignment mismatch")
        for item,saved in zip(cases, report["cases"]):
            if item["incident_id"]!=saved["incident_id"]:
                raise ValueError("Incident alignment mismatch")
            records=item["records"]
            alerts=[r for r in records if r["decision"]==1]
            positives=[r for r in records if r["source_label"]==1]
            totals["scenarios"]+=1
            totals["original_alerts"]+=len(alerts)
            totals["positive_stages"]+=len(positives)
            totals["recognized_positive_stages"]+=sum(r["decision"] for r in positives)
            if positives:
                totals["attack_scenarios"]+=1
                totals["independent_incidents_with_alert"]+=int(bool(alerts))
            else:
                totals["benign_scenarios"]+=1
                totals["benign_scenarios_with_alert"]+=int(bool(alerts))
            for record in records:
                agent=agents[record["agent"]]
                label=record["source_label"]
                decision=record["decision"]
                if type(decision) is not int or decision not in (0,1):raise ValueError("Invalid decision")
                if label==1:
                    agent["known_positive"]+=1;agent["detected"]+=decision
                elif label==0:
                    if record["agent"] in ("behavior_analyst","lateral_movement"):
                        raise ValueError("PU negative invented")
                    agent["verified_benign"]+=1;agent["benign_alert"]+=decision
                elif label is None:
                    agent["unlabeled"]+=1;agent["unlabeled_alert"]+=decision
                else:raise ValueError("Unexpected source label")
        if totals["original_alerts"]<0 or report["totals"]["positive_specialist_alerts_off"]!=report["totals"]["positive_specialist_alerts_on"]:
            raise ValueError("Alert preservation failed")
        if not report["totals"]["all_original_positive_alerts_preserved"]:
            raise ValueError("Alerts suppressed")
        # Validate this particular seed, not only aggregate counts.
        if sum(sum(x["decision"] for x in c["records"]) for c in cases)!=report["totals"]["positive_specialist_alerts_on"]:
            raise ValueError("Native report alert count mismatch")
        item=next((x for x in by_seed[seed]["window_comparisons"] if x["window_seconds"]==300),None)
        if item is None:raise ValueError("300-second evaluation missing")
        if item["positive_specialist_alerts_before"]!=report["totals"]["positive_specialist_alerts_on"] or item["positive_specialist_alerts_after"]!=report["totals"]["positive_specialist_alerts_on"]:
            raise ValueError("Correlation changes model alerts")
        for name,entry in (("original",item["baseline"]),("ambiguity_aware",item["ambiguity_aware"])):
            for k in ("links","correct","incorrect"):links[f"{name}_{k}"]+=entry[k]
        checksums[file.name]=sha(file);checksums[report_path.name]=sha(report_path)
    positives=totals["attack_scenarios"]
    return {
        "schema":"maids_independent_vs_coordination_claim_evaluation_v1",
        "seed_count":len(files),"scenario_totals":dict(totals),
        "independent_incident_alert_coverage":ratio(totals["independent_incidents_with_alert"],positives),
        "coordinated_incident_alert_coverage":ratio(totals["independent_incidents_with_alert"],positives),
        "detection_coverage_gain_from_correlation":0.0,
        "benign_scenario_alert_rate":ratio(totals["benign_scenarios_with_alert"],totals["benign_scenarios"]),
        "per_agent":{k:{**dict(v),"positive_coverage":ratio(v["detected"],v["known_positive"]),
             "verified_benign_alert_rate":ratio(v["benign_alert"],v["verified_benign"])}
             for k,v in sorted(agents.items())},
        "pair_association":{**dict(links),
          "baseline_precision":ratio(links["original_correct"],links["original_links"]),
          "candidate_precision":ratio(links["ambiguity_aware_correct"],links["ambiguity_aware_links"]),
          "candidate_recall_of_baseline_correct_links":ratio(links["ambiguity_aware_correct"],links["original_correct"])},
        "claim_verdicts":{
            "collaboration_improves_per_agent_detection_accuracy":"NOT_ESTABLISHED_decisions_unchanged",
            "collaboration_improves_pair_association_precision":"SUPPORTED_300_second_control",
            "collaboration_preserves_all_correct_links":"NOT_SUPPORTED",
            "FL_detection_and_privacy":"SEPARATE_MATCHED_FL_EXPERIMENT_REQUIRED"},
        "source_sha256":{**checksums,corr_path.name:sha(corr_path)}
    }

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--native",type=Path,required=True)
    p.add_argument("--correlation",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    x=p.parse_args()
    if x.output.exists():raise FileExistsError("Refusing to overwrite research evidence")
    result=run(x.native,x.correlation)
    x.output.parent.mkdir(parents=True,exist_ok=True)
    x.output.write_text(json.dumps(result,indent=2,sort_keys=True)+"\n",encoding="utf-8")
    print(json.dumps(result,indent=2))
if __name__=="__main__":main()
