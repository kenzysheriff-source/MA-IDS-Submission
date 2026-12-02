"""Exploratory paired evaluation of saved heads on existing constructed episodes."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
from collections import Counter
import numpy as np

from scripts.run_maids_five_original_multifeature_fl_pu_v1 import (
    AGENTS, source_records, source_features, prepare_client, predict,
    choose_cutoff, evaluate_scores, sha,
)
from ma_ids.experiments.synthetic_multistage_e2e_v1 import evaluate
from ma_ids.experiments.correlation_ambiguity_ablation_v1 import compare, link_pairs

ARMS = ("original_frozen_RL", "isolated_two_feature_head",
        "federated_two_feature_head", "isolated_matched_updates_head",
        "personalized_fedavg_head")

def require(condition, message):
    if not condition:
        raise ValueError(message)

def digest(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()

def load(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--head-report", type=Path, required=True)
    p.add_argument("--archive", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    require(not a.output.exists(), "Refusing to overwrite output")
    manifest, old = load(a.manifest), load(a.head_report)
    require(old["five_agent_fl_training_complete"] and old["personalized_training_complete"], "Incomplete head study")
    rows = source_records(manifest)
    batches = []
    archive_hashes = {}
    for seed in range(42, 47):
        rp = a.archive / f"seed_{seed}_report.json"
        cp = a.archive / f"seed_{seed}_scenarios.json"
        report, cases = load(rp), load(cp)
        require(report["mode"] == "verified_original_frozen_native_scores_validation_recalibrated" and report["seed"] == seed, "Wrong archive")
        require(len(cases) == 70, "Wrong episode count")
        require(evaluate(cases)["totals"] == report["totals"], "Original archive mismatch")
        batches.append(cases)
        archive_hashes[rp.name], archive_hashes[cp.name] = sha(rp), sha(cp)
    decisions = {}
    native = {}
    for i, agent in enumerate(AGENTS):
        print("VERIFYING", agent, flush=True)
        lineage = old["original_source_lineage"][agent]
        require(lineage["native_export_report_sha256"] == sha(a.manifest), "Head manifest hash mismatch: "+agent)
        require(lineage["model"]["sha256"] == manifest["segments"][agent]["checkpoint"]["sha256"], "Checkpoint mismatch: "+agent)
        features, _ = source_features(Path.cwd(), agent, rows[agent])
        c = prepare_client(agent, rows[agent], features, seed=700+i)
        weights = {
            ARMS[1]: old["head_coefficients"]["isolated"][agent],
            ARMS[2]: old["head_coefficients"]["federated"],
            ARMS[3]: old["isolated_equal_budget_coefficients"][agent],
            ARMS[4]: old["personalized_coefficients"][agent],
        }
        scores = {ARMS[0]: c["RL"]}
        for arm,w in weights.items():
            scores[arm] = {sp:predict(np.asarray(w), x) for sp,x in c["X"].items()}
        native[agent] = {}
        decisions[agent] = {}
        for arm in ARMS:
            saved = old["per_agent"][agent]["arms"][arm]
            cut, _ = choose_cutoff(scores[arm]["validation"], c["Y"]["validation"], c["mode"], old["target_validation_control_alert_fraction"])
            historical_cut = float("inf") if saved["cutoff"] == "NO_ALERT" else saved["cutoff"]
            require(np.isclose(cut, historical_cut, rtol=1e-8, atol=1e-10), f"Cutoff mismatch: {agent}/{arm}")
            got = evaluate_scores(scores[arm]["test"], c["Y"]["test"], historical_cut, c["mode"])
            for k,v in got.items():
                target = saved["test"][k]
                require((np.isclose(v,target,rtol=1e-8,atol=1e-10) if isinstance(v,float) and isinstance(target,(int,float)) else v==target), f"Metric mismatch: {agent}/{arm}/{k}")
            native[agent][arm] = got
            pred = scores[arm]["test"] > historical_cut
            decisions[agent][arm] = {
                digest(agent+"|"+row["source_event_id"]): (int(y), row["label"], digest(agent+"|"+row["source_event_id"]+"|"+str(row["label"])))
                for row,y in zip(rows[agent]["test"],pred)
            }
        print("MATCHED all five detection arms:", agent, flush=True)
    output = {}
    for arm in ARMS:
        totals = Counter()
        per_seed = []
        for seed,original in zip(range(42,47),batches):
            cases = copy.deepcopy(original)
            for case in cases:
                for r in case["records"]:
                    pred,label,proof = decisions[r["agent"]][arm][r["source_event_ref_sha256"]]
                    require(label == r["source_label"] and proof == r["source_record_provenance_sha256"], "Source identity/label mismatch")
                    if arm == ARMS[0]:
                        require(pred == r["decision"], "Original alert mismatch")
                    r["decision"] = pred
            flat = [r for case in cases for r in case["records"]]
            m = compare(flat,windows=(300,))[0]
            e = evaluate(cases)["totals"]
            # Fixed, decision-independent possible true links for cross-arm comparison.
            truth_rows = [dict(r,decision=1) for r in flat]
            eligible,_ = link_pairs(truth_rows,window_seconds=300)
            lookup = {r["event_id"]:r for r in flat}
            possible = sum(lookup[x]["incident_id"]==lookup[y]["incident_id"] for x,y in eligible)
            result = dict(episodes=len(cases),
                attack_episodes=sum(c["kind"]!="benign" for c in cases),
                attack_episodes_with_alert=sum(c["kind"]!="benign" and any(r["decision"] for r in c["records"]) for c in cases),
                benign_episodes=sum(c["kind"]=="benign" for c in cases),
                benign_episodes_with_alert=sum(c["kind"]=="benign" and any(r["decision"] for r in c["records"]) for c in cases),
                alerts=m["positive_specialist_alerts_before"],
                alerts_after=e["positive_specialist_alerts_on"],
                baseline_correct=m["baseline"]["correct"],
                baseline_incorrect=m["baseline"]["incorrect"],
                strict_correct=m["ambiguity_aware"]["correct"],
                strict_incorrect=m["ambiguity_aware"]["incorrect"],
                fixed_possible_true_links=possible,
                withheld_correct=m["abstained_correct"],
                withheld_incorrect=m["abstained_incorrect"])
            totals.update(result)
            per_seed.append(dict(seed=seed,**result))
        summary=dict(totals)
        for policy in ("baseline","strict"):
            good,bad=totals[policy+"_correct"],totals[policy+"_incorrect"]
            summary[policy+"_precision"]=good/(good+bad) if good+bad else None
            summary[policy+"_recall_fixed_possible"]=good/totals["fixed_possible_true_links"] if totals["fixed_possible_true_links"] else None
        output[arm]={"totals":summary,"per_seed":per_seed}
    t=output[ARMS[0]]["totals"]
    require([t[k] for k in ("alerts","baseline_correct","baseline_incorrect","strict_correct","strict_incorrect")]==[449,120,44,85,9],"Original study signature mismatch")
    report={"schema":"maids_integrated_saved_heads_coordination_v1",
            "scope":"Exploratory evaluation of saved nonprivate heads on identical previously inspected constructed episodes; no native RL retraining, no new FL training, no DP claim.",
            "manifest_sha256":sha(a.manifest),"head_report_sha256":sha(a.head_report),
            "archive_hashes":archive_hashes,"native_metrics_reproduced":native,
            "arms":output}
    a.output.mkdir(parents=True,exist_ok=False)
    dest=a.output/"report.json"
    dest.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(json.dumps({k:v["totals"] for k,v in output.items()},indent=2))
    print("REPORT:",dest)

if __name__=="__main__":
    main()
