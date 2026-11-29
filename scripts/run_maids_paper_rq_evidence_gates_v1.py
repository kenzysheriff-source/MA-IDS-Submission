#!/usr/bin/env python3
"""MACS999 MA-IDS paper-aligned RQ1--RQ5 evidence and statistical-gate workflow.

Ground truth: the user's submitted dissertation proposal, Sections 1.6--1.8,
3.8 and 3.10, EXP-1..EXP-5. Do not conflate code completion with empirical proof.

Reads existing frozen-source results without modifying them; optionally checks
five pre-declared ORIGINAL real-experiment manifests under research_rq_inputs.
A passed mathematical test can be marked only PROVISIONALLY SUPPORTED until
the underlying incident/data provenance is independently reviewed.

NEVER infer one shared incident from the unrelated five benchmark datasets,
a formal DP claim from nonprivate FedAvg, or online adaptation from timed replay.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path

from scipy.stats import binomtest, ttest_1samp

ROOT = Path(__file__).resolve().parents[1]
IDS = ("RQ1","RQ2","RQ3","RQ4","RQ5")
SCHEMA = "maids_paper_rq_evidence_v1"
OUTPUT_SCHEMA = "maids_paper_rq_automated_evidence_gates_v1"
PAPER = {
 "RQ1": {"title":"Statistically superior detection vs centralized IDS",
         "experiment":"EXP-3","question":"Higher detection accuracy AND lower FPR than centralized IDS?",
         "requirement":"Same original incident/test cohort; paired multi-seed accuracy and true FPR; verified benign labels."},
 "RQ2": {"title":"Early multi-stage threat hunting",
         "experiment":"EXP-2","question":"RL agents identify lateral movement and privilege escalation before signature alerts?",
         "requirement":"Independently verified linked kill chain, native-model predictions, exploit onsets and original signature timestamps."},
 "RQ3": {"title":"Five-client differential privacy with comparable accuracy",
         "experiment":"EXP-3 + EXP-5","question":"Does formal DP-FL preserve accuracy vs centralized training without raw sharing?",
         "requirement":"Original five clients, DP accountant (epsilon <=1), privacy release ledger, matched centralized test, predeclared accuracy margin."},
 "RQ4": {"title":"Online reinforcement-learning adaptation",
         "experiment":"EXP-1 + EXP-4","question":"Does autonomous RL recover after concept drift without manual retraining?",
         "requirement":"Chronological drift, measured policy weight updates, unexposed post-update evaluation, matched static policy across independent seeds."},
 "RQ5": {"title":"Benefit from inter-agent communication",
         "experiment":"EXP-5","question":"Does real alert sharing improve accuracy AND detection latency?",
         "requirement":"Identical verified incidents, actual messages, original-model ON/OFF ablation, matched timing and multiple independent runs."},
}
SOURCE_REGISTRY = {
 "phase6": "results/maids_integrated/phase6_final_v1/run_20261108T144408139972Z/PHASE6B_FIVE_AGENT_PROTOTYPE.json",
 "main_experiment": "results/maids_integrated/central_question_end_to_end_v1/LATEST_REPORT.json",
 "matched_family": "dashboard/maids_react_dashboard/public/phase6_matched_baselines.json",
 "rq2_source_audit": "results/maids_integrated/RQ2_SCIENTIFIC_CLOSURE_AUDIT_V1.json",
 "rq3_ait_dp": "results/maids_integrated/ait_real_dp_fedavg_two_labels_v1.json",
 "rq3_ait_dp_corrected": "results/maids_integrated/ait_rq3_dp_private_scaler_validation_v1.json",
 "rq4_agent1_seed42": "results/integration_audit/agent1_rq4_adaptation_seed42_v1/report.json",
 "rq5_availability_fixture": "results/maids_integrated/RQ5_AVAILABILITY_DEGRADATION_V1.json",
}
MIN_REPEATS = 5
ALPHA = .05


def checksum(p):
    h=hashlib.sha256()
    with Path(p).open("rb") as file:
        for chunk in iter(lambda:file.read(1024*1024),b""):
            h.update(chunk)
    return h.hexdigest()


def timestamp(text):
    if not isinstance(text,str):
        raise ValueError("Time must be a timezone-aware source UTC timestamp")
    v=dt.datetime.fromisoformat(text.replace("Z","+00:00"))
    if v.tzinfo is None or v.utcoffset() is None:
        raise ValueError("Timezone information is required for original events")
    return v.astimezone(dt.timezone.utc)


def finite(value,field):
    if type(value) not in (int,float) or not math.isfinite(value):
        raise ValueError(f"{field} must be a finite real measurement")
    return float(value)


def probability(value,field):
    x=finite(value,field)
    if not 0<=x<=1: raise ValueError(f"{field} must be in [0,1]")
    return x


def positive_int(value,field):
    if type(value) is not int or value<1:
        raise ValueError(f"{field} must be a positive integer")
    return value


def paired_sign_test(differences,greater=True):
    """Exact one-sided paired sign test. Ties are neutral, not fake wins."""
    clean=[finite(x,"paired difference") for x in differences]
    win=sum(d>0 for d in clean) if greater else sum(d<0 for d in clean)
    lose=sum(d<0 for d in clean) if greater else sum(d>0 for d in clean)
    if len(clean)<MIN_REPEATS or win+lose<MIN_REPEATS:
        return {"tested":False,"reason":"Need >=5 informative independently paired samples",
                "n":len(clean),"wins":win,"losses":lose}
    return {"tested":True,"p_one_sided":float(binomtest(win,win+lose,.5,alternative="greater").pvalue),
            "wins":win,"losses":lose,"ties":len(clean)-win-lose,"n":len(clean),
            "mean_paired_difference":sum(clean)/len(clean)}


def require_rows(rows,key="seed"):
    if not isinstance(rows,list) or len(rows)<MIN_REPEATS:
        raise ValueError("Five or more independently paired observations are required")
    ids=[]
    for row in rows:
        if not isinstance(row,dict): raise ValueError("Each original experiment row must be an object")
        if key not in row or not isinstance(row[key],(str,int)):
            raise ValueError("A stable paired seed/case identifier is required")
        ids.append(row[key])
    if len(ids)!=len(set(ids)):
        raise ValueError("Duplicate independent paired identifier")
    return rows


def source_attestations(root,body):
    """Verify explicitly named original local files; hashes alone do NOT prove truth."""
    proofs=body.get("source_proofs")
    if not isinstance(proofs,list) or not proofs:
        raise ValueError("Nonempty source_proofs mandatory; cannot publish unbacked metrics")
    ok=[]
    for proof in proofs:
        if not isinstance(proof,dict):raise ValueError("Source proof must be a dictionary")
        rel=proof.get("path")
        digest=proof.get("sha256")
        if not isinstance(rel,str) or not rel or not isinstance(digest,str) or len(digest)!=64:
            raise ValueError("Source file path and 64-digit SHA-256 must be declared")
        p=(root/rel).resolve()
        if not p.is_relative_to(root.resolve()):
            raise ValueError("Source proof may not escape project root")
        if not p.is_file() or checksum(p)!=digest:
            raise ValueError("Declared original source file missing or changed: "+rel)
        ok.append({"path":rel,"sha256":digest})
    return ok


def check_protocol(body,rq):
    if body.get("schema")!=SCHEMA or body.get("rq")!=rq:
        raise ValueError("RQ file schema / research question mismatch")
    if body.get("evidence_origin")!="REAL_SOURCE_REPLAY_OR_MEASUREMENT":
        raise ValueError("Fabricated, hypothetical and synthetic evidence cannot satisfy paper RQs")
    if body.get("experimental_controls_predeclared") is not True:
        raise ValueError("Model selection / controls must be predeclared")
    if body.get("test_data_used_to_tune") is not False:
        raise ValueError("Test rows or future events must not be used to tune the model")
    if body.get("labels_independently_reviewed") is not True:
        raise ValueError("Independent incident/benign truth attestation must be recorded")
    if body.get("shared_original_agent_cohort") is not True:
        raise ValueError("Require the same original source-native model evidence, not unrelated data")
    if body.get("confirmatory_unseen_holdout") not in (True,False):
        raise ValueError("Explicitly identify whether the test cohort is independently unseen")


def checked_confusion(confusion,name):
    if not isinstance(confusion,dict) or set(confusion)!={"tp","fp","tn","fn"}:
        raise ValueError(name+" requires all four original binary confusion counts")
    if any(type(x) is not int or x<0 for x in confusion.values()):
        raise ValueError(name+" counts must be nonnegative integers")
    tp,fp,tn,fn=(confusion[k] for k in ("tp","fp","tn","fn"))
    if fp+tn==0 or tp+fn==0:
        raise ValueError("RQ1 requires both verified benign and attack observations")
    return {"accuracy":(tp+tn)/(tp+fp+tn+fn),
            "fpr":fp/(fp+tn),"test_count":tp+fp+tn+fn,
            "positive_count":tp+fn,"benign_count":fp+tn}


def rq1(body):
    rows=require_rows(body.get("observations"))
    diff_acc=[]
    diff_fpr=[]
    for row in rows:
        if (row.get("matched_test_unit_ids_sha256") is None
                or row.get("same_centralized_data_and_labels") is not True
                or row.get("true_benign_labels_available") is not True
                or row.get("five_original_native_agents_executed") is not True):
            raise ValueError("RQ1 requires five native agents, identical measured test rows and valid negatives")
        ac=probability(row.get("central_accuracy"),"central_accuracy")
        am=probability(row.get("maids_accuracy"),"maids_accuracy")
        fc=probability(row.get("central_fpr"),"central_fpr")
        fm=probability(row.get("maids_fpr"),"maids_fpr")
        n=positive_int(row.get("test_records"),"test_records")
        orig=checked_confusion(row.get("central_confusion"),"centralized comparator")
        ours=checked_confusion(row.get("maids_confusion"),"five-agent MA-IDS")
        if (orig["test_count"]!=n or ours["test_count"]!=n
                or orig["positive_count"]!=ours["positive_count"]
                or orig["benign_count"]!=ours["benign_count"]
                or any(not math.isclose(a,b,abs_tol=1e-9) for a,b in (
                    (orig["accuracy"],ac),(ours["accuracy"],am),
                    (orig["fpr"],fc),(ours["fpr"],fm)))):
            raise ValueError("RQ1 test set, class counts or recorded performance disagree with confusion matrices")
        diff_acc.append(am-ac)
        diff_fpr.append(fc-fm)
    pa=paired_sign_test(diff_acc)
    pf=paired_sign_test(diff_fpr)
    support=bool(pa.get("tested") and pf.get("tested")
                 and pa["p_one_sided"]<ALPHA and pf["p_one_sided"]<ALPHA)
    return support,{"accuracy_improvement":pa,"fpr_reduction":pf,
                    "conjunction_test":"Both one-sided improvements required; no accuracy-only claim"}


def rq2(body):
    rows=require_rows(body.get("observations"),key="incident_id")
    d=[]
    for row in rows:
        phases=row.get("verified_attack_stage_sequence")
        if (row.get("verified_shared_attack_case") is not True
                or row.get("source_native_rl_predictions") is not True
                or row.get("signature_alert_source_record_attested") is not True
                or not isinstance(phases,list)
                or len(phases)<2
                or not {"lateral_movement","privilege_escalation"}.issubset(set(phases))
                or not row.get("independent_ground_truth_reference")):
            raise ValueError("RQ2 requires genuine source-attested multi-stage events and signature alerts")
        attack=timestamp(row.get("exploit_start_utc"))
        ours=timestamp(row.get("maids_alert_utc"))
        base=timestamp(row.get("signature_alert_utc"))
        if ours<attack or base<attack:
            raise ValueError("Alert timestamp predates attested exploit onset")
        d.append((base-ours).total_seconds())
    sig=paired_sign_test(d)
    return bool(sig.get("tested") and sig["p_one_sided"]<ALPHA),{
        "signature_minus_maids_detection_seconds":sig,
        "caveat":"All compared incidents require complete original alert timestamps; missing/censored alerts are not silently omitted"}


def rq3(body):
    rows=require_rows(body.get("observations"))
    if body.get("margin_predeclared") is not True:
        raise ValueError("RQ3 noninferiority margin must be predeclared")
    margin=finite(body.get("max_accuracy_drop"),"max_accuracy_drop")
    if not 0<margin<.25:
        raise ValueError("RQ3 margin must be in (0,0.25), not an arbitrary post-test value")
    drops=[]
    privacy=[]
    for row in rows:
        if not all(row.get(k) is True for k in (
                "original_five_clients","same_model_family_centralized_control",
                "same_test_cohort","client_raw_data_not_transferred",
                "per_example_gradient_clipping","noise_applied_before_release",
                "privacy_accountant_applied_to_full_release_sequence")):
            raise ValueError("RQ3 requires DP training of original 5 compatible clients with a matched centralized arm")
        accountant=row.get("accountant")
        if accountant not in ("RDP","PRV","ZCDP_ACCOUNTED"):
            raise ValueError("RQ3 missing recognizable formal privacy accountant")
        eps=finite(row.get("epsilon"),"epsilon")
        delta=finite(row.get("delta"),"delta")
        n=positive_int(row.get("private_training_records"),"private_training_records")
        if not (0<delta<1/n and 0<eps<=1):
            raise ValueError("RQ3 must satisfy epsilon<=1 and delta<1/N")
        privacy.append({"epsilon":eps,"delta":delta,"accountant":accountant})
        drops.append(probability(row.get("central_accuracy"),"central_accuracy")-
                     probability(row.get("dp_federated_accuracy"),"dp_federated_accuracy"))
    # H2 non-inferiority is NOT established by failing to reject a difference.
    # Correct one-sided TOST component, requiring evidence gap < predeclared bound.
    result=ttest_1samp(drops,popmean=margin,alternative="less")
    p=float(result.pvalue)
    support=math.isfinite(p) and p<ALPHA
    return support,{"accuracy_drop_by_seed":drops,"noninferiority_margin":margin,
                   "noninferiority_p_one_sided":p,"mean_accuracy_drop":sum(drops)/len(drops),
                   "full_release_privacy_ledger":privacy,
                   "method":"one-sided noninferiority t-test, not failure to reject a conventional null"}


def rq4(body):
    rows=require_rows(body.get("observations"))
    gains=[]
    for row in rows:
        if (row.get("chronological_concept_drift_proven") is not True
                or row.get("real_online_rl_policy_updates") is not True
                or row.get("manually_retrained") is not False
                or row.get("evaluation_after_feedback_with_no_lookahead") is not True):
            raise ValueError("RQ4 requires chronological online policy updates and uncontaminated evaluation")
        if (row.get("pre_update_policy_sha256")==row.get("post_update_policy_sha256")
                or not row.get("post_update_policy_sha256")):
            raise ValueError("RQ4 no auditable RL policy change")
        positive_int(row.get("online_update_count"),"online_update_count")
        windows=row.get("chronological_evaluation_windows")
        if not isinstance(windows,list) or len(windows)<3:
            raise ValueError("RQ4 needs at least three source-chronological evaluation windows")
        observed_times=[timestamp(w.get("window_start_utc")) for w in windows
                        if isinstance(w,dict)]
        if (len(observed_times)!=len(windows)
                or any(a>=b for a,b in zip(observed_times,observed_times[1:]))):
            raise ValueError("RQ4 evaluation windows must be strictly source-chronological")
        drift=timestamp(row.get("verified_drift_onset_utc"))
        if not observed_times[0]<drift<observed_times[-1]:
            raise ValueError("RQ4 drift onset must precede an actual post-feedback measurement")
        for w in windows:
            probability(w.get("accuracy"),"chronological window accuracy")
            if w.get("independent_unseen_at_evaluation") is not True:
                raise ValueError("RQ4 window labels must be unseen until their evaluation period")
        adapted=probability(row.get("adapted_post_drift_accuracy"),"adapted_post_drift_accuracy")
        static=probability(row.get("static_post_drift_accuracy"),"static_post_drift_accuracy")
        gains.append(adapted-static)
    test=paired_sign_test(gains)
    return bool(test.get("tested") and test["p_one_sided"]<ALPHA),{
        "post_drift_adaptation_lift_vs_static":test,
        "caveat":"Measured actual online policy updates, not Phase6 playback speed or changing a frozen head"}


def rq5(body):
    rows=require_rows(body.get("observations"),key="incident_batch_id")
    accuracy=[]
    time_saved=[]
    for row in rows:
        if not all(row.get(k) is True for k in (
                "verified_shared_incident_ids","all_five_original_models_available",
                "inter_agent_messages_delivered_and_audited",
                "identical_test_episodes_on_and_off","equal_model_training_and_thresholds",
                "observed_end_to_end_latency_not_compute_proxy")):
            raise ValueError("RQ5 requires genuine same-incident message-ON/OFF runs, not synthetic voting")
        positive_int(row.get("incidents"),"incidents")
        accuracy.append(probability(row.get("collaboration_on_accuracy"),"on_accuracy")-
                        probability(row.get("collaboration_off_accuracy"),"off_accuracy"))
        time_saved.append(finite(row.get("collaboration_off_ttd_seconds"),"off_ttd")-
                          finite(row.get("collaboration_on_ttd_seconds"),"on_ttd"))
    acc=paired_sign_test(accuracy)
    ttd=paired_sign_test(time_saved)
    return bool(acc.get("tested") and ttd.get("tested")
                and acc["p_one_sided"]<ALPHA and ttd["p_one_sided"]<ALPHA),{
        "detection_accuracy_improvement":acc,"earlier_alert_seconds":ttd,
        "conjunction_test":"Both accuracy and true event-to-alert latency must improve"}


EVALUATORS={"RQ1":rq1,"RQ2":rq2,"RQ3":rq3,"RQ4":rq4,"RQ5":rq5}


def source_inventory(root):
    inventory={}
    for k,rel in SOURCE_REGISTRY.items():
        path=root/rel
        item={"relative_path":rel,"exists":path.is_file()}
        if path.is_file():
            item["sha256"]=checksum(path)
            try:
                j=json.loads(path.read_text(encoding="utf-8"))
                item["schema"]=j.get("schema")
                if k=="phase6":
                    item["status"]=j.get("phase6b_status")
                    item["replay_events"]=j.get("total_inferences")
                elif k=="matched_family":
                    item["status"]=j.get("status")
                elif k=="rq2_source_audit":
                    item["same_incident_verified"]=bool(j.get("paired_maids_suricata_ttd_verified",False))
                elif k=="rq3_ait_dp":
                    item["scope"]="AIT-LDS two-client DP; NOT original five-client DP"
                elif k=="rq4_agent1_seed42":
                    item["scope"]="CICIDS2018 category shift, nonchronological exploratory adaptation"
                elif k=="rq5_availability_fixture":
                    item["scope"]="Software/policy fixture, not real linked incident outcomes"
            except (json.JSONDecodeError,UnicodeDecodeError,ValueError):
                item["read_error"]="Invalid report; evidence not promoted"
        inventory[k]=item
    return inventory


def evaluate_rq(root,source_dir,rq):
    record={
      "id":rq,**PAPER[rq],
      "gate_status":"NOT_VERIFIED",
      "hypothesis_supported":None,
      "evidence_scope":"Paper-aligned original five-agent research question",
      "blocking_reasons":[],
    }
    file=source_dir/(rq+".json")
    if not file.is_file():
        record["gate_status"]="MISSING_DIRECT_EXPERIMENT"
        record["blocking_reasons"].append(
            "No protocol-matched, source-attested experimental evidence manifest supplied: "+str(file))
        return record
    try:
        body=json.loads(file.read_text(encoding="utf-8"))
        check_protocol(body,rq)
        proof=source_attestations(root,body)
        support,tests=EVALUATORS[rq](body)
        record["source_proofs"]=proof
        record["statistical_tests"]=tests
        record["hypothesis_supported"]=support
        record["sample_count"]=len(body["observations"])
        record["independently_unseen_test"]=body["confirmatory_unseen_holdout"]
        if support:
            record["gate_status"]=(
                "PROVISIONALLY_SUPPORTED_UNSEEN_TEST_SOURCE_REVIEW_REQUIRED"
                if body["confirmatory_unseen_holdout"] else
                "EXPLORATORY_SUPPORT_PREVIOUSLY_INSPECTED_TEST")
        else:
            record["gate_status"]="TEST_COMPLETED_HYPOTHESIS_NOT_SUPPORTED"
        record["blocking_reasons"].append(
            "Source checksums and declared reviewer identity do not by themselves establish external source authenticity; audit original case provenance.")
        if not body["confirmatory_unseen_holdout"]:
            record["blocking_reasons"].append(
                "Original test cohort previously inspected; cannot claim independent confirmatory validation.")
    except (ValueError,TypeError,KeyError,IndexError,json.JSONDecodeError,OSError) as exc:
        record["gate_status"]="INVALID_OR_INSUFFICIENT_EVIDENCE"
        record["blocking_reasons"].append(str(exc))
    return record


def run(root=ROOT,input_dir=None,output=None,dashboard=None):
    root=Path(root).resolve()
    input_dir=Path(input_dir or root/"results/maids_integrated/research_rq_inputs_v1").resolve()
    output=Path(output or root/"results/maids_integrated/research_question_workflow_v1").resolve()
    dashboard=Path(dashboard or root/"dashboard/maids_react_dashboard/public/maids_paper_rq_status.json").resolve()
    if not input_dir.is_relative_to(root):
        raise ValueError("Input evidence must be within the project and its SHA registry")
    inventory=source_inventory(root)
    rows=[evaluate_rq(root,input_dir,rq) for rq in IDS]
    # Existing unrelated/source-native studies are useful but never satisfy
    # an ORIGINAL multi-agent paper RQ merely by existing on disk.
    context={
        "RQ1":[("phase6","Five original source-native agents and six-model comparison; NOT a same-incident centralized benchmark"),
               ("matched_family","Literature-aligned original-source model-family baselines; NOT a centralized five-agent shared-incident comparison")],
        "RQ2":[("rq2_source_audit","Source-level Nmap/Suricata audit; no independent matched multi-stage early-alert trial")],
        "RQ3":[("phase6","Five original source-native FedAvg heads were NONPRIVATE"),
               ("rq3_ait_dp","Separate AIT-LDS two-client DP training, NOT private original five-client FedAvg"),
               ("rq3_ait_dp_corrected","Separate RQ3 validation/scaler correction, not complete original privacy guarantee")],
        "RQ4":[("rq4_agent1_seed42","Exploratory same-day category shift, NOT chronological continuous online deployment")],
        "RQ5":[("rq5_availability_fixture","Coordinator availability SOFTWARE ablation, NOT live message exchange on verified linked incidents")],
    }
    for record in rows:
        related=[]
        for key,why in context.get(record["id"],[]):
            evidence=inventory.get(key,{})
            if evidence.get("exists") and not evidence.get("read_error"):
                related.append({"source":key,"sha256":evidence.get("sha256"),"scope":why})
        record["related_existing_evidence"]=related
        if related and record["gate_status"]=="MISSING_DIRECT_EXPERIMENT":
            record["gate_status"]="RELATED_EVIDENCE_ONLY_NOT_A_DIRECT_TEST"
            record["blocking_reasons"].append(
                "Related runs exist but were conducted on different populations or only tested software; they do not satisfy the original paper question.")
    status={
      "schema":OUTPUT_SCHEMA,
      "version":"v1",
      "generated_utc":dt.datetime.now(dt.timezone.utc).isoformat(),
      "basis":"MACS999 submitted thesis Section 1.6-1.8, Chapter 3 EXP-1..EXP-5",
      "not_equivalent_to_implementation_completion":True,
      "source_inventory":inventory,
      "research_questions":rows,
      "statistical_protocol":{
        "significance_alpha":ALPHA,
        "minimum_independent_paired_observations":MIN_REPEATS,
        "rq1":"One-sided sign tests for BOTH higher accuracy and lower verified FPR",
        "rq2":"Paired signature-vs-MA-IDS verified episode alert lead, not simulated arrival time",
        "rq3":"Predeclared-margin one-sided noninferiority test AND accountant epsilon <=1 for all releases",
        "rq4":"Chronological online policy-update vs frozen-control paired post-drift evaluation",
        "rq5":"Real message ON/OFF with identical incidents; accuracy AND real detection latency",
      },
      "global_scope":"No five-dataset cross-incident, DP or continuous online detection claim without the evidence gates.",
      "conclusion":"Automated implementation/inventory is NOT the same as hypothesis support. Negative and missing findings are retained.",
    }
    output.mkdir(parents=True,exist_ok=True)
    result=output/("RESEARCH_QUESTIONS_"+dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")+".json")
    result.write_text(json.dumps(status,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    md=output/"LATEST_RESEARCH_QUESTION_GATES.md"
    lines=["# MA-IDS paper-aligned EXP-1–5 / RQ1–5","",
           "These are evidence decisions, NOT implementation checkboxes.",
           "",
           "| Research question | Experiment | Gate outcome | Hypothesis supported? |",
           "|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['id']} — {r['title']} | {r['experiment']} | {r['gate_status']} | {r['hypothesis_supported']} |")
    lines+=["","## Missing or limited evidence",""]
    for r in rows:
        lines.append(f"### {r['id']}")
        lines.extend("- "+reason for reason in r["blocking_reasons"])
    lines+=["","## Academic caveat","",
            "RQ3 cannot be proven by merely failing to reject an ordinary null hypothesis; use an independently preregistered noninferiority/equivalence margin.",
            "Five original unrelated datasets do not constitute a single linked multi-stage attack.",
            "Phase 6B is paced playback of SAVED decisions, not online policy learning.",
            "A paper-aligned positive statistical test remains subject to authentic source adjudication and holdout provenance."]
    md.write_text("\n".join(lines)+"\n",encoding="utf-8")
    dashboard.parent.mkdir(parents=True,exist_ok=True)
    temp=dashboard.with_name(dashboard.name+".tmp")
    temp.write_text(json.dumps(status,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    os.replace(temp,dashboard)
    print("MACS999 PAPER-ALIGNED RESEARCH QUESTION GATES",flush=True)
    for item in rows:
        print(item["id"],item["gate_status"],"SUPPORTED=",item["hypothesis_supported"],flush=True)
    print("RESEARCH REPORT",result,flush=True)
    print("DASHBOARD RQ EVIDENCE",dashboard,flush=True)
    return status


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=ROOT)
    p.add_argument("--inputs",type=Path)
    p.add_argument("--output",type=Path)
    p.add_argument("--dashboard",type=Path)
    args=p.parse_args()
    run(args.root,args.inputs,args.output,args.dashboard)


if __name__=="__main__":
    main()
