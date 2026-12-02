"""Final exploratory five-role end-to-end evaluation: saved controls, central joint head, conditional DP noise simulation, fixed episodes and paired diagnostics."""
import argparse
import copy
import hashlib
import itertools
import math
import secrets
import json
from pathlib import Path
from collections import Counter
import numpy as np

from scripts.run_maids_five_original_multifeature_fl_pu_v1 import (
    AGENTS, source_records, source_features, prepare_client, predict,
    choose_cutoff, evaluate_scores, sha, client_gradient,
)
from ma_ids.experiments.synthetic_multistage_e2e_v1 import evaluate
from ma_ids.experiments.correlation_ambiguity_ablation_v1 import compare, link_pairs

HISTORICAL_ARMS = ("original_frozen_RL", "isolated_two_feature_head",
        "federated_two_feature_head", "isolated_matched_updates_head",
        "personalized_fedavg_head")
CENTRAL = "centralized_joint_head"
EPSILONS = (1.0, 3.0, 8.0)
DP_ARMS = tuple(f"federated_site_noise_eps{int(e)}" for e in EPSILONS)
ARMS = HISTORICAL_ARMS + (CENTRAL,) + DP_ARMS
DELTA = 1e-5


def require(condition, message):
    if not condition:
        raise ValueError(message)

def digest(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()

def load(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))

def fit_new_heads(clients, rounds):
    """Central control of the same role-weighted binary/PU objective.
    Simulated site-replacement Gaussian mechanism: public fixed weights,
    clipped gradient bound 2, sensitivity 4*max(weight), trusted coordinator.
    OS-backed randomness is used; the complete evaluation is NOT a private release.
    """
    names = tuple(AGENTS)
    q = np.sqrt([len(clients[n]["Y"]["train"]) for n in names])
    q = q / q.sum()
    start = np.array([.01,.01,0.])
    rate = .15
    clip = 2.0
    sensitivity = 2 * clip * float(q.max())
    def aggregate(w):
        gradients = np.stack([client_gradient(w, clients[n]) for n in names])
        norms = np.linalg.norm(gradients, axis=1)
        gradients *= np.minimum(1., clip / np.maximum(norms, 1e-15))[:,None]
        return np.average(gradients, axis=0, weights=q)
    def step(w,g):
        result = w-rate*g
        result[:2] = np.maximum(result[:2],0.)
        return result
    w = start.copy()
    for _ in range(rounds):
        w = step(w,aggregate(w))
    heads = {CENTRAL:w}
    ledger = {}
    total_rho = 0.
    for i,(arm,eps) in enumerate(zip(DP_ARMS,EPSILONS)):
        rho = (math.sqrt(math.log(1/DELTA)+eps)-math.sqrt(math.log(1/DELTA)))**2
        multiplier = math.sqrt(rounds/(2*rho))
        std = sensitivity*multiplier
        rng = secrets.SystemRandom()
        w = start.copy()
        for _ in range(rounds):
            w = step(w,aggregate(w)+np.array([rng.normalvariate(0.,std) for _ in range(3)]))
        heads[arm] = w
        total_rho += rho
        ledger[arm] = dict(target_ideal_epsilon=eps, delta=DELTA, rho=rho,
            gaussian_std_on_aggregate_gradient=std, sensitivity=sensitivity,
            noise_multiplier=multiplier, rounds=rounds,
            randomness="OS-backed independent draws; noise seed not exported")
    return heads, dict(
        status="SIMULATED_GAUSSIAN_SITE_REPLACEMENT_NOT_A_PRIVATE_RELEASE",
        adjacency="replace one entire prepared client contribution; fixed roster and public fixed weights",
        clip_gradient_l2=clip, weights=dict(zip(names,map(float,q))),
        sensitivity=sensitivity, learning_rate=rate, rounds=rounds,
        central_objective="joint role-weighted binary balanced BCE and PU contrastive surrogate; central gradient then projection; original FedAvg projects local steps then averages",
        mechanism="weighted clipped site gradients plus Gaussian noise at a trusted aggregator, projection as postprocessing",
        limitations=["Floating-point Gaussian sampling is an experimental implementation, not an audited DP library.",
            "Ideal accounting applies only to head releases with independent secret Gaussian noise and fixed public weights/roster.",
            "Feature preparation, local validation thresholds, source metrics and episode reports are not claimed DP.",
            "No secure aggregation, raw-record privacy guarantee or private deployment is demonstrated.",
            "One noise realization per preselected epsilon; no best-setting selection or formal utility inference."],
        arms=ledger, ideal_composed_rho=total_rho,
        ideal_composed_epsilon_at_delta_1e_5=total_rho+2*math.sqrt(total_rho*math.log(1/DELTA)))

def signflip(d):
    observed=abs(sum(d))
    values=[abs(sum(x*y for x,y in zip(d,signs))) for signs in itertools.product((-1,1),repeat=len(d))]
    return sum(x>=observed-1e-12 for x in values)/len(values)

def paired_summary(output,episode_outcomes):
    results={}
    comparisons=[(HISTORICAL_ARMS[2],HISTORICAL_ARMS[1]),
                 (HISTORICAL_ARMS[4],HISTORICAL_ARMS[3]),
                 (HISTORICAL_ARMS[2],CENTRAL)]
    comparisons.extend((arm,CENTRAL) for arm in DP_ARMS)
    for model,control in comparisons:
        a,b=output[model]["per_seed"],output[control]["per_seed"]
        d={}
        for k in ("attack_episodes_with_alert","benign_episodes_with_alert","strict_correct","strict_incorrect"):
            differences=[x[k]-y[k] for x,y in zip(a,b)]
            d[k]=dict(seed_differences=differences,total_difference=sum(differences),
                      exploratory_seed_signflip_p=signflip(differences))
        ea,eb=episode_outcomes[model],episode_outcomes[control]
        require(set(ea)==set(eb),"Episode alignment failure")
        gains=losses=0
        for identity in ea:
            require(ea[identity]["kind"]==eb[identity]["kind"],"Episode truth mismatch")
            x=ea[identity]["correct"]; y=eb[identity]["correct"]
            gains+=int(x and not y); losses+=int(y and not x)
        d["paired_episode_classification"]=dict(gains=gains,losses=losses,
            accuracy_difference_pp=100*(gains-losses)/len(ea))
        results[model+"_vs_"+control]=d
    return dict(scope="Exploratory matched seed sign flips; repeated source records and only five seeds preclude confirmatory independent-sample inference. Episode discordance is descriptive, no independence-based p-value.",comparisons=results)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--head-report", type=Path, required=True)
    p.add_argument("--archive", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--prior-report", type=Path, required=True)
    a = p.parse_args()
    require(not a.output.exists(), "Refusing to overwrite output")
    manifest, old = load(a.manifest), load(a.head_report)
    require(old["five_agent_fl_training_complete"] and old["personalized_training_complete"], "Incomplete head study")
    prior = load(a.prior_report)
    require(sha(a.prior_report)=="2f4cefaab3efb07c0d21c7b55920cacb4546f238f1d3ab058ea1ba4a7da5a034", "Prior verified report hash mismatch")
    require(prior["schema"]=="maids_integrated_saved_heads_coordination_v1", "Unexpected prior report")
    require(prior["manifest_sha256"]==sha(a.manifest) and prior["head_report_sha256"]==sha(a.head_report), "Prior lineage mismatch")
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
    require(archive_hashes == prior["archive_hashes"], "Prior archive hash mismatch")
    decisions = {}
    native = {}
    clients = {}
    thresholds = {}
    for i, agent in enumerate(AGENTS):
        print("VERIFYING", agent, flush=True)
        lineage = old["original_source_lineage"][agent]
        require(lineage["native_export_report_sha256"] == sha(a.manifest), "Head manifest hash mismatch: "+agent)
        require(lineage["model"]["sha256"] == manifest["segments"][agent]["checkpoint"]["sha256"], "Checkpoint mismatch: "+agent)
        features, _ = source_features(Path.cwd(), agent, rows[agent])
        c = prepare_client(agent, rows[agent], features, seed=700+i)
        clients[agent] = c
        thresholds[agent] = {}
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
        for arm in HISTORICAL_ARMS:
            saved = old["per_agent"][agent]["arms"][arm]
            cut, _ = choose_cutoff(scores[arm]["validation"], c["Y"]["validation"], c["mode"], old["target_validation_control_alert_fraction"])
            historical_cut = float("inf") if saved["cutoff"] == "NO_ALERT" else saved["cutoff"]
            require(np.isclose(cut, historical_cut, rtol=1e-8, atol=1e-10), f"Cutoff mismatch: {agent}/{arm}")
            got = evaluate_scores(scores[arm]["test"], c["Y"]["test"], historical_cut, c["mode"])
            for k,v in got.items():
                target = saved["test"][k]
                require((np.isclose(v,target,rtol=1e-8,atol=1e-10) if isinstance(v,float) and isinstance(target,(int,float)) else v==target), f"Metric mismatch: {agent}/{arm}/{k}")
            native[agent][arm] = got
            thresholds[agent][arm] = historical_cut if np.isfinite(historical_cut) else "NO_ALERT"
            pred = scores[arm]["test"] > historical_cut
            decisions[agent][arm] = {
                digest(agent+"|"+row["source_event_id"]): (int(y), row["label"], digest(agent+"|"+row["source_event_id"]+"|"+str(row["label"])))
                for row,y in zip(rows[agent]["test"],pred)
            }
        print("MATCHED all five detection arms:", agent, flush=True)
    require(native == prior["native_metrics_reproduced"], "Historical native reproduction mismatch")
    print("TRAINING central joint control and three conditional Gaussian noise arms",flush=True)
    new_heads,privacy = fit_new_heads(clients,old["global_training_rounds"])
    for agent,c in clients.items():
        for arm,w in new_heads.items():
            val,test = (predict(w,c["X"][sp]) for sp in ("validation","test"))
            cut,_=choose_cutoff(val,c["Y"]["validation"],c["mode"],old["target_validation_control_alert_fraction"])
            native[agent][arm]=evaluate_scores(test,c["Y"]["test"],cut,c["mode"])
            thresholds[agent][arm]=float(cut) if np.isfinite(cut) else "NO_ALERT"
            decisions[agent][arm]={
                digest(agent+"|"+row["source_event_id"]):(int(y),row["label"],digest(agent+"|"+row["source_event_id"]+"|"+str(row["label"])))
                for row,y in zip(rows[agent]["test"],test>cut)}
    output = {}
    episode_outcomes = {}
    for arm in ARMS:
        print("EVALUATING",arm,flush=True)
        episode_outcomes[arm]={}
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
            for case in cases:
                alerted=any(r["decision"] for r in case["records"])
                episode_outcomes[arm][case["incident_id"]]=dict(seed=seed,kind=case["kind"],alerted=alerted,correct=bool(alerted==(case["kind"]!="benign")))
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
        if arm in HISTORICAL_ARMS:
            require(summary==prior["arms"][arm]["totals"] and per_seed==prior["arms"][arm]["per_seed"], "Prior integrated arm mismatch: "+arm)
        summary["constructed_episode_accuracy"]=(totals["attack_episodes_with_alert"]+totals["benign_episodes"]-totals["benign_episodes_with_alert"])/totals["episodes"]
        output[arm]={"totals":summary,"per_seed":per_seed}
    t=output[ARMS[0]]["totals"]
    require([t[k] for k in ("alerts","baseline_correct","baseline_incorrect","strict_correct","strict_incorrect")]==[449,120,44,85,9],"Original study signature mismatch")
    binary_summary={}
    for arm in ARMS:
        metrics=[native[n][arm] for n in AGENTS if native[n][arm]["status"]=="SOURCE_LABELED_BINARY"]
        counts={k:sum(m[k] for m in metrics) for k in ("tp","tn","fp","fn")}
        n=sum(counts.values())
        binary_summary[arm]=dict(**counts,records=n,accuracy=(counts["tp"]+counts["tn"])/n,
            f1=2*counts["tp"]/(2*counts["tp"]+counts["fp"]+counts["fn"]) if 2*counts["tp"]+counts["fp"]+counts["fn"] else 0.,
            fpr=counts["fp"]/(counts["fp"]+counts["tn"]))
    margin={}
    for arm in (HISTORICAL_ARMS[2],)+DP_ARMS:
        diff=100*(binary_summary[arm]["accuracy"]-binary_summary[CENTRAL]["accuracy"])
        episode_diff=100*(output[arm]["totals"]["constructed_episode_accuracy"]-output[CENTRAL]["totals"]["constructed_episode_accuracy"])
        margin[arm]=dict(binary_native_accuracy_difference_pp=diff,
            constructed_episode_accuracy_difference_pp=episode_diff,
            native_point_estimate_within_3pp_absolute=abs(diff)<=3,
            episode_point_estimate_within_3pp_absolute=abs(episode_diff)<=3)
    report={"schema":"maids_final_end_to_end_v1",
            "scope":"Exploratory joint-head comparison and conditional site-noise simulation on previously inspected native cohorts and identical constructed episodes. No original RL retraining, no live deployment, no private release or formal equivalence claim.",
            "prior_report_sha256":sha(a.prior_report),
            "prior_five_arms_reproduced":True,
            "central_and_noise_head_coefficients":{k:v.tolist() for k,v in new_heads.items()},
            "validation_thresholds":thresholds,
            "privacy_simulation":privacy,
            "binary_native_micro_summary":binary_summary,
            "three_pp_descriptive_comparisons":margin,
            "paired_analysis":paired_summary(output,episode_outcomes),
            "episode_outcomes":episode_outcomes,
            "manifest_sha256":sha(a.manifest),"head_report_sha256":sha(a.head_report),
            "archive_hashes":archive_hashes,"native_metrics_reproduced":native,
            "arms":output}
    a.output.mkdir(parents=True,exist_ok=False)
    dest=a.output/"report.json"
    dest.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(json.dumps({k:v["totals"] for k,v in output.items()},indent=2))
    print("BINARY NATIVE THREE-PP COMPARISON:",json.dumps(margin,indent=2))
    print("REPORT:",dest)
    print("SHA256:",sha(dest))

if __name__=="__main__":
    main()
