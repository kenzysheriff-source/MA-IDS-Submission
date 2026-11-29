#!/usr/bin/env python3
"""Five-phase, REAL-SOURCE, original five-agent MA-IDS benchmark.

Designed for supervisor review of the earlier synthetic five-phase result.
Uses original verified DQN/PPO/SAC/DQN/GAT-A3C checkpoint-native source
scores and saved REAL six-arm head decisions. NO generated benchmark rows.

This does not re-run a native RL environment or GAT forward pass: phase 2/3
attest the frozen source checkpoint and graph evidence, while phase 4
re-evaluates per-event decisions against original pinned source labels.
Matched reference ML algorithms are included ONLY with matching source
event-ID and report hashes. Same-source signature outputs do not currently
exist and are explicitly NOT scored.

Inferential tests: exact paired sign tests over original source split-groups,
not independent events; Holm-adjusted across planned comparisons. These
remain EXPLORATORY because the old test cohorts were already inspected.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
AGENTS=("traffic_monitor","behavior_analyst","privilege_escalation","file_integrity","lateral_movement")
BINARY={"traffic_monitor","privilege_escalation","file_integrity"}
ARMS=("original_frozen_RL","non_RL_source_baseline","isolated_two_feature_head",
      "federated_two_feature_head","isolated_matched_updates_head","personalized_fedavg_head")
PAIRS=(
    ("original_frozen_RL","non_RL_source_baseline","Original RL minus non-RL"),
    ("federated_two_feature_head","isolated_two_feature_head","Global FL minus isolated"),
    ("personalized_fedavg_head","isolated_matched_updates_head","Personalized FL minus matched isolated"),
    ("personalized_fedavg_head","original_frozen_RL","Active personalized minus original RL"),
)
ALGOS={
 "traffic_monitor":"DQN / UNSW-NB15",
 "behavior_analyst":"PPO / CERT positive-unlabeled",
 "privilege_escalation":"SAC / ADFA-LD",
 "file_integrity":"DQN / SILRAD",
 "lateral_movement":"GAT/A3C / LANL positive-unlabeled",
}

def sha(file):
    h=hashlib.sha256()
    with Path(file).open("rb") as f:
        for part in iter(lambda:f.read(1024*1024),b""):h.update(part)
    return h.hexdigest()

def load(path):
    path=Path(path)
    if not path.is_file():raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))

def div(a,b):
    return float(a)/b if b else 0.0

def rates(truth,decisions,mode):
    """Recalculate recorded alerts against authentic source labels."""
    if len(truth)!=len(decisions) or not truth:
        raise ValueError("Source truth and detector decisions must align and be nonempty")
    predictions=[int(x=="ALERT") for x in decisions]
    if any(x not in ("ALERT","NO_ALERT") for x in decisions):
        raise ValueError("Invalid archived detector decision")
    if mode=="BINARY":
        if any(type(y) is not int or y not in (0,1) for y in truth):
            raise ValueError("Binary test must have verified 0/1 labels")
        tp=sum(y==1 and p==1 for y,p in zip(truth,predictions))
        fp=sum(y==0 and p==1 for y,p in zip(truth,predictions))
        tn=sum(y==0 and p==0 for y,p in zip(truth,predictions))
        fn=sum(y==1 and p==0 for y,p in zip(truth,predictions))
        if not (tp+fn and tn+fp):
            raise ValueError("Binary cohort must include verified attack and benign labels")
        return {"test_count":len(truth),"tp":tp,"fp":fp,"tn":tn,"fn":fn,
                "precision":div(tp,tp+fp) if tp+fp else None,"recall":div(tp,tp+fn),
                "fpr":div(fp,fp+tn),"f1":div(2*tp,2*tp+fp+fn),
                "accuracy":div(tp+tn,len(truth))}
    if any(y not in (None,1) for y in truth):
        raise ValueError("Positive-unlabeled does not permit fabricated normal labels")
    positives=sum(y==1 for y in truth)
    unknown=sum(y is None for y in truth)
    if not positives or not unknown:raise ValueError("PU source needs confirmed positives and unknowns")
    covered=sum(y==1 and p==1 for y,p in zip(truth,predictions))
    unlabeled_alerts=sum(y is None and p==1 for y,p in zip(truth,predictions))
    return {"test_count":len(truth),"confirmed_positives":positives,
            "confirmed_detected":covered,"confirmed_coverage":div(covered,positives),
            "unlabeled_count":unknown,"unlabeled_alerts":unlabeled_alerts,
            "unlabeled_alert_fraction_not_fpr":div(unlabeled_alerts,unknown),
            "f1":None,"fpr":None,"accuracy":None}

def verify_parity(measured,expected,agent,arm,mode):
    integer=("test_count","tp","fp","tn","fn") if mode=="BINARY" else (
        "test_count","confirmed_positives","confirmed_detected","unlabeled_count","unlabeled_alerts")
    scalar=("f1","recall","fpr") if mode=="BINARY" else (
        "confirmed_coverage","unlabeled_alert_fraction_not_fpr")
    for key in integer:
        if measured.get(key)!=expected.get(key):
            raise ValueError(f"{agent}/{arm}: source-recomputed {key} differs from Phase 6A")
    for key in scalar:
        x=measured.get(key);y=expected.get(key)
        if (x is None or y is None or not math.isclose(x,y,rel_tol=0,abs_tol=1e-10)):
            raise ValueError(f"{agent}/{arm}: source-recomputed {key} differs from Phase 6A")
    if mode=="PU" and expected.get("fpr") is not None:
        raise ValueError("Unknown CERT/LANL background cannot yield conventional FPR")

def group_paired_sign(truth,groups,candidate,control,kind):
    """Group-level direction test; repeated original windows are NOT IID rows.

    kind=positive_coverage: candidate detects more verified attacks.
    kind=lower_alert_burden: candidate alerts less on benign (binary) or
    unlabeled background (PU, which is *NOT* a false positive rate).
    """
    if not(len(truth)==len(groups)==len(candidate)==len(control)):
        raise ValueError("Paired arrays or source-group IDs are misaligned")
    if kind not in ("positive_coverage","lower_alert_burden"):
        raise ValueError("Unknown registered effect")
    target=1 if kind=="positive_coverage" else (0 if set(truth)<=set((0,1)) else None)
    buckets=defaultdict(lambda:[0,0,0])
    for y,g,a,b in zip(truth,groups,candidate,control):
        if y != target or (target is None and y is not None):continue
        if not isinstance(g,str) or not g:raise ValueError("Missing independent source split-group")
        t=buckets[g];t[0]+=1;t[1]+=int(a=="ALERT");t[2]+=int(b=="ALERT")
    diffs=[]
    for n,pa,pb in buckets.values():
        direction=(pa-pb)/n if kind=="positive_coverage" else (pb-pa)/n
        if abs(direction)>1e-12:diffs.append(direction)
    wins=sum(v>0 for v in diffs);losses=sum(v<0 for v in diffs)
    out={"positive_source_groups":sum(v[0]>0 for v in buckets.values()),
         "informative_source_groups":wins+losses,"wins":wins,"losses":losses,
         "p_one_sided_unadjusted":None,"tested":False}
    if wins+losses>=5:
        from scipy.stats import binomtest
        out["p_one_sided_unadjusted"]=float(
            binomtest(wins,wins+losses,.5,alternative="greater").pvalue)
        out["tested"]=True
    return out

def holm(tests):
    """Holm-Bonferroni family-wise correction over all exploratory contrasts."""
    indexed=sorted(((v["p_one_sided_unadjusted"],i) for i,v in enumerate(tests)
                     if v["tested"]),key=lambda x:x[0])
    upper=0.0;m=len(indexed)
    for rank,(p,i) in enumerate(indexed):
        upper=max(upper,min(1.0,p*(m-rank)))
        tests[i]["p_holm_exploratory"]=upper
        tests[i]["statistically_significant_exploratory"]=upper<.05
    for item in tests:
        if not item["tested"]:
            item["p_holm_exploratory"]=None
            item["statistically_significant_exploratory"]=False
    return tests

def _fmt(x):
    return "N/A" if x is None else f"{x:.4f}"

def comparison(measured,mode,candidate,control):
    a=measured[candidate];b=measured[control]
    if mode=="BINARY":
        fa=a["f1"]-b["f1"];fp=b["fpr"]-a["fpr"]
        outcome=("F1 improved and FPR reduced" if fa>0 and fp>0 else
                 "F1 improved; FPR unchanged" if fa>0 and fp==0 else
                 "F1 improved but FPR increased" if fa>0 else
                 "F1 declined but FPR reduced" if fa<0 and fp>0 else
                 "F1 declined and FPR increased" if fa<0 and fp<0 else
                 "No joint detection/FPR improvement")
        return {"f1_difference":fa,"fpr_reduction":fp,"outcome":outcome}
    pos=a["confirmed_coverage"]-b["confirmed_coverage"]
    unk=b["unlabeled_alert_fraction_not_fpr"]-a["unlabeled_alert_fraction_not_fpr"]
    return {"confirmed_positive_coverage_difference":pos,
            "unlabeled_alert_fraction_reduction_not_fpr":unk,
            "outcome":("Coverage higher" if pos>0 else "Coverage lower" if pos<0 else
                       "No confirmed coverage gain")+
                       "; background labels unknown, no true FPR"}

def verify_ref_report(report,central_sha,phase6_sha,rows,source_sha,measured):
    if (report.get("schema")!="maids_published_family_exact_source_benchmarks_v1"
            or report.get("status")!="SAME_FROZEN_SPLIT_REFERENCE_FAMILIES_COMPLETE"
            or report.get("latest_original_research_report_sha256")!=central_sha
            or report.get("phase6_frozen_prototype_report_sha256")!=phase6_sha
            or report.get("frozen_native_export_sha256")!=source_sha
            or report.get("test_row_ids_exactly_match_original_rl") is not True
            or report.get("original_rl_checkpoints_retrained") is not False):
        return False,"Published-family report not attested to THIS exact frozen source and Phase6 run"
    if set(x.get("agent") for x in report.get("results",[]))!=set(AGENTS):
        return False,"Published-family report missing a five-original-agent source"
    for item in report["results"]:
        a=item["agent"]
        expected=hashlib.sha256("\n".join(r["source_event_id"] for r in rows[a]["test"])
                                .encode("utf-8")).hexdigest()
        if item.get("source_native_event_ids_sha256",{}).get("test")!=expected:
            return False,f"{a}: reference baseline source test IDs differ"
        native=item["original_frozen_RL"]["test"]
        mode="BINARY" if a in BINARY else "PU"
        for k in ("test_count","f1","fpr") if mode=="BINARY" else (
                "test_count","confirmed_coverage","unlabeled_alert_fraction_not_fpr"):
            if native[k] is None:continue
            if not math.isclose(native[k],measured[a]["original_frozen_RL"][k],abs_tol=1e-10,rel_tol=0):
                return False,f"{a}: reference RL metrics differ from the original frozen replay"
    return True,"Original source hashes, Phase6 report, test IDs and RL metric parity verified"

def run(root,phase6_dir,central_report,reference_report,output_dir):
    root=Path(root).resolve()
    phase6_dir=Path(phase6_dir).resolve()
    central_report=Path(central_report).resolve()
    reference_report=Path(reference_report).resolve()
    output_dir=Path(output_dir).resolve()
    if output_dir.exists():raise FileExistsError(f"Refusing to overwrite an existing evaluation: {output_dir}")
    if str(root) not in sys.path:sys.path.insert(0,str(root))
    from ma_ids.experiments.frozen_replay import read_verified_replay
    from scripts.run_maids_five_original_multifeature_fl_pu_v1 import source_records
    print("=== PHASE 1/5: authentic source and frozen test cohort ===",flush=True)
    bundle=read_verified_replay(phase6_dir)
    report=bundle["summary"]
    if report["source_report_sha256"]!=sha(central_report):
        raise ValueError("Original central study SHA-256 differs from Phase 6A source freeze")
    central=load(central_report)
    export=central.get("frozen_native_split_score_export",{})
    native_file=Path(export.get("source_report_path",""))
    if not native_file.is_absolute():native_file=root/native_file
    if sha(native_file)!=report["frozen_native_score_report_sha256"]:
        raise ValueError("Frozen source-native score report was changed")
    native=load(native_file)
    if native.get("schema")!="maids_five_frozen_native_score_export_v1":
        raise ValueError("Wrong source-native checkpoint report")
    rows=source_records(native)  # source file + original checkpoint SHA; split group disjointness
    per_agent=defaultdict(list)
    for item in bundle["events"]:per_agent[item["agent"]].append(item)
    print("Verified",sum(len(v["test"]) for v in rows.values()),"source-native test records",flush=True)

    print("=== PHASE 2/5: original RL policy checkpoint provenance ===",flush=True)
    for a in AGENTS:
        original=rows[a]["test"]
        predicted=per_agent[a]
        if len(original)!=len(predicted):raise ValueError(f"{a}: replay count differs from original test rows")
        for item,event in zip(original,predicted):
            if item["source_event_id"]!=event["original_source_event_id"]:
                raise ValueError(f"{a}: original source event ID/order mismatch")
            if event["source_checkpoint_sha256"]!=report["agents"][a]["original_checkpoint_sha256"]:
                raise ValueError(f"{a}: original trained model checkpoint mismatch")
        print(a,"original checkpoint-native scores and IDs VERIFIED",flush=True)

    print("=== PHASE 3/5: original GAT/A3C and five-agent FL evidence ===",flush=True)
    if not (report.get("checkpoint_integrity_status")=="SAVED_CHECKPOINT_FILE_HASHES_MATCH_NATIVE_SCORE_MANIFEST"
            and report.get("privacy_guarantee")=="NONE_NONPRIVATE_FEDAVG"
            and report.get("five_same_attack_episode_proven") is False):
        raise ValueError("Original graph and FL source provenance are not as expected")
    if native["segments"]["lateral_movement"]["checkpoint"]["sha256"]!=report["agents"]["lateral_movement"]["original_checkpoint_sha256"]:
        raise ValueError("GAT/A3C native checkpoint source changed")
    print("GAT/A3C source-lineage PASS; no fresh graph forward pass performed",flush=True)

    print("=== PHASE 4/5: six-arm same-event metrics and paired statistical checks ===",flush=True)
    summaries={};contrasts=[];all_tests=[]
    for a in AGENTS:
        mode="BINARY" if a in BINARY else "PU"
        labels=[r["label"] for r in rows[a]["test"]]
        groups=[r["split_group_id"] for r in rows[a]["test"]]
        ev=per_agent[a]
        if any((x not in (None,1) for x in labels)) and mode=="PU":
            raise ValueError("PU unknown labels must never be changed to normal")
        observed={arm:rates(labels,[event["decisions"][arm]["decision"] for event in ev],mode)
                  for arm in ARMS}
        for arm in ARMS:
            verify_parity(observed[arm],
                          report["agents"][a]["six_arm_metrics"][arm]["test"],
                          a,arm,mode)
        summaries[a]=observed
        for candidate,control,why in PAIRS:
            diff=comparison(observed,mode,candidate,control)
            tests={}
            for kind in ("positive_coverage","lower_alert_burden"):
                a_dec=[event["decisions"][candidate]["decision"] for event in ev]
                b_dec=[event["decisions"][control]["decision"] for event in ev]
                t=group_paired_sign(labels,groups,a_dec,b_dec,kind)
                t.update({"agent":a,"comparison":why,"endpoint":kind,
                          "true_fpr_endpoint":mode=="BINARY" and kind=="lower_alert_burden"})
                all_tests.append(t);tests[kind]=t
            contrasts.append({"agent":a,"mode":mode,"comparison":why,
                              "candidate":candidate,"control":control,
                              **diff,"paired_source_group_tests":tests})
        val=observed["original_frozen_RL"]
        desc=(f"F1={val['f1']:.4f} FPR={val['fpr']:.4f}" if mode=="BINARY"
              else f"confirmed coverage={val['confirmed_coverage']:.4f} FPR=undefined")
        print(a,desc,"all SIX recorded arms reproduced",flush=True)
    holm(all_tests)

    reference_status={"status":"NOT_AVAILABLE","reason":"No source-matched published-family report found"}
    external=[]
    if reference_report.is_file():
        saved=load(reference_report)
        good,reason=verify_ref_report(saved,sha(central_report),
                           sha(phase6_dir/"PHASE6B_FIVE_AGENT_PROTOTYPE.json"),
                           rows,sha(native_file),summaries)
        if good:
            external=[{"agent":r["agent"],"model":name,
                       "test_metrics":arm["test"],"same_source_rows":True,
                       "paper_exact_reproduction":False}
                      for r in saved["results"] for name,arm in r["references"].items()]
            reference_status={"status":"MATCHED_ORIGINAL_TEST_IDS_VERIFIED",
                              "reason":reason,"report_sha256":sha(reference_report)}
        else:
            reference_status={"status":"NOT_COMPARABLE_REJECTED","reason":reason,
                              "report_sha256":sha(reference_report)}
    print("Reference model status:",reference_status["status"],flush=True)

    print("=== PHASE 5/5: supervisor tables and audit report ===",flush=True)
    output={
        "schema":"maids_five_original_agents_real_source_five_phase_benchmark_v1",
        "status":"FIVE_ORIGINAL_SOURCE_CHECKPOINTS_AND_SIX_ARMS_REPRODUCED",
        "generated_utc":dt.datetime.now(dt.timezone.utc).isoformat(),
        "source":{"central_report_sha256":sha(central_report),
                  "phase6_report_sha256":sha(phase6_dir/"PHASE6B_FIVE_AGENT_PROTOTYPE.json"),
                  "source_native_score_manifest_sha256":sha(native_file),
                  "frozen_replay_stream_sha256":bundle["verified_source_sha256"]},
        "original_five_agents":list(AGENTS),
        "native_RL_checkpoints_retrained":False,
        "native_RL_checkpoints_freshly_executed":False,
        "recorded_native_RL_scores_integrity_verified":True,
        "gat_forward_pass_newly_executed":False,
        "federation":"Five-source nonprivate two-feature FedAvg head; not shared RL policy weights",
        "phase6_replay_is_new_live_traffic":False,
        "new_holdout":False,
        "common_five_source_attack_episode":False,
        "signature_snort_suricata_direct_comparison":"NOT_AVAILABLE_ON_MATCHED_SOURCE_EVENT_IDS",
        "centralized_dnn_same_rows":"NOT_REPRODUCED; per-source matched MLP reference only where attested",
        "research_significance_status":"EXPLORATORY_GROUP_SIGN_TEST_ONLY; DOES_NOT_CONFIRM_PAPER_RQ1_RQ2_RQ3_RQ4_RQ5",
        "multiple_comparison_correction":"Holm-Bonferroni across all tested source-group directional contrasts",
        "agent_results":summaries,"pairwise_comparisons":contrasts,
        "source_group_tests":all_tests,
        "external_reference_status":reference_status,
        "source_matched_reference_families":external,
        "limitations":[
          "This experiment uses authentic source-native archived test decisions and recomputes confusion/PU metrics; it does not re-run original DQN/PPO/SAC/GAT forward inference.",
          "The 5 datasets are different benchmark populations and NOT one multi-stage incident.",
          "Agent-level decisions were recorded after validation cutoffs; no test re-tuning is allowed.",
          "Original test cohorts had been previously inspected; statistical results are exploratory even with group-aware matching.",
          "CERT/LANL background truth unknown: no valid FPR, accuracy, confusion negatives or F1.",
          "Only the compatible two-feature detector heads are federated; original RL policy checkpoints stay frozen.",
          "Snort/Suricata and a global centralized DNN have not been tested on identical original event IDs in this workflow.",
          "Published-family RF/SVM/MLP/IF/OCSVM are independently trained on original source splits but exact paper protocols differ.",
          "Source groups may still be dependent; small paired group counts are inconclusive even if event-level F1 differs.",
          "No differential privacy, autonomous online policy updates or measured same-incident five-agent communication improvement is established.",
        ]}
    output_dir.mkdir(parents=True,exist_ok=False)
    (output_dir/"REAL_FIVE_AGENT_RESULTS.json").write_text(json.dumps(output,indent=2,allow_nan=False)+"\n")
    table=output_dir/"REAL_FIVE_AGENT_METRICS.csv"
    with table.open("w",newline="",encoding="utf-8") as f:
        writer=csv.writer(f)
        writer.writerow(["agent","training_source","supervision","model","test_count",
                         "tp","fp","tn","fn","precision","recall","fpr","f1","accuracy",
                         "known_positive_coverage","unknown_alert_fraction_NOT_FPR"])
        for a in AGENTS:
            for arm in ARMS:
                m=summaries[a][arm]
                writer.writerow([a,ALGOS[a],"BINARY" if a in BINARY else "POSITIVE_UNLABELED",
                                 arm,m["test_count"],*[m.get(k) for k in ("tp","fp","tn","fn",
                                  "precision","recall","fpr","f1","accuracy",
                                  "confirmed_coverage","unlabeled_alert_fraction_not_fpr")]])
    md=markdown(output)
    (output_dir/"SUPERVISOR_REVIEW_REAL_FIVE_AGENT_BENCHMARK.md").write_text(md,encoding="utf-8")
    export_latex(output,output_dir/"REAL_ORIGINAL_FIVE_TEX_TABLES.tex")
    export_figures(output,output_dir)
    print("RESULT:",output_dir/"REAL_FIVE_AGENT_RESULTS.json",flush=True)
    print("CSV:",table,flush=True)
    print("SUPERVISOR:",output_dir/"SUPERVISOR_REVIEW_REAL_FIVE_AGENT_BENCHMARK.md",flush=True)
    return output

def export_latex(report,output):
    """Native binary F1/FPR table; PU task lives in a separate coverage table."""
    esc=lambda x:x.replace("_",r"\_")
    fmt=lambda x:("--" if x is None else f"{x:.4f}")
    lines=[r"\begin{table}[htbp]",r"\centering",r"\small",
           r"\begin{tabular}{llrr}",r"\hline",
           r"Specialist & Model & F1 & True FPR \\",
           r"\hline"]
    for a in AGENTS:
        if a not in BINARY:continue
        for arm in ARMS:
            m=report["agent_results"][a][arm]
            lines.append(f"{esc(a)} & {esc(arm)} & {fmt(m['f1'])} & {fmt(m['fpr'])} "+r"\\")
    lines.extend([r"\hline",r"\end{tabular}",
                  r"\caption{Original frozen source-native MA-IDS test results on genuine binary labels. Exploratory cohorts.}",
                  r"\label{tab:maids_real_native_binary}",
                  r"\end{table}","",r"\begin{table}[htbp]",r"\centering",r"\small",
                  r"\begin{tabular}{llrr}",r"\hline",
                  r"Specialist & Model & Known-positive coverage & Unlabeled alert fraction \\",
                  r"\hline"])
    for a in AGENTS:
        if a in BINARY:continue
        for arm in ARMS:
            m=report["agent_results"][a][arm]
            lines.append(f"{esc(a)} & {esc(arm)} & {fmt(m['confirmed_coverage'])} & "+
                         fmt(m["unlabeled_alert_fraction_not_fpr"])+r"\\")
    lines.extend([r"\hline",r"\end{tabular}",
                  r"\caption{Positive--unlabeled MA-IDS results. Unlabeled alert fraction is NOT true FPR.}",
                  r"\label{tab:maids_real_native_pu}",r"\end{table}",""])
    Path(output).write_text("\n".join(lines),encoding="utf-8")


def export_figures(report,output_dir):
    """300-dpi plots; no imposed color palette or pooling across sources."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        print("PLOTS SKIPPED: optional matplotlib/numpy not installed",flush=True)
        return []
    names=[a for a in AGENTS if a in BINARY]
    display=["Original RL","Source non-RL","Global FedAvg","Personalized"]
    arms=["original_frozen_RL","non_RL_source_baseline",
          "federated_two_feature_head","personalized_fedavg_head"]
    made=[]
    for key,title in (("f1","F1 on original binary-labeled cohorts"),
                      ("fpr","True FPR on original binary-labeled cohorts")):
        fig,ax=plt.subplots(figsize=(11,5.5))
        pos=np.arange(len(names),dtype=float)
        width=.19
        for k,(label,arm) in enumerate(zip(display,arms)):
            vals=[report["agent_results"][a][arm][key] for a in names]
            ax.bar(pos+(k-1.5)*width,vals,width,label=label)
        ax.set_xticks(pos,names)
        ax.set_ylim(0,1)
        ax.set_ylabel(key.upper())
        ax.set_title(title+" — previously inspected source-native test cohorts")
        ax.legend(loc="upper right")
        ax.grid(axis="y",alpha=.15)
        fig.tight_layout()
        path=Path(output_dir)/("REAL_ORIGINAL_FIVE_"+key.upper()+"_300DPI.png")
        fig.savefig(path,dpi=300,bbox_inches="tight")
        plt.close(fig)
        made.append(str(path))
    return made


def markdown(report):
    lines=["# Supervisor review — original five-agent real-source MA-IDS experiment","",
           "## Research scope and why the old 94.74% synthetic test is excluded","",
           "- This workflow uses the original five authentic source-native RL specialist score exports and the completed Phase 6A/6B frozen test event replay.",
           "- The older schema-generated Snort / Isolation Forest / Centralized DNN / collaborative benchmark is a SEPARATE synthetic study. Its 94.74% recall and 0.9114 F1 must not be reported as the real original-five-agent result.",
           "- We did not collect fresh live data, retrain the native RL models, or rerun their checkpoint forward passes. We rigorously checked SHA-256 lineage and re-evaluated saved native and six-arm decisions against original labels.",
           "",
           "## Five-phase experimental method","",
           "1. **Source data:** Verify five original source datasets, train/validation/test groups, source record IDs, source-score files and checkpoint hashes.",
           "2. **Frozen native RL:** Verify original DQN/PPO/SAC/DQN/GAT-A3C checkpoint identity and each authentic test-row decision; this is not a new Gymnasium training test.",
           "3. **Five-agent FedAvg and GAT:** Validate graph-agent checkpoint provenance; original policies stay frozen and only two-feature head coefficients were federated; no new GAT graph tensor test is claimed.",
           "4. **Same-event evaluation:** Recompute original RL, non-RL, isolated, global FL, matched isolated and personalized FL metrics from original archived decisions. Test source-group paired contrasts with Holm correction; no test-set threshold adjustment.",
           "5. **Results:** Export an original-source JSON audit, source-native CSV and this supervisor summary. Missing same-row Snort or centralized DNN experiments remain explicit blockers.",
           "",
           "## Exact measured results on original frozen test events","",
           "| Original specialist | Test records | Original RL | Non-RL | Global FL | Personalized FL |",
           "|---|---:|---|---|---|---|"]
    for a,results in report["agent_results"].items():
        def cell(arm):
            m=results[arm]
            return (f"F1 {_fmt(m['f1'])}, FPR {_fmt(m['fpr'])}" if a in BINARY
                    else f"Known-positive coverage {_fmt(m['confirmed_coverage'])}; FPR unavailable")
        lines.append(f"| {a} | {results['original_frozen_RL']['test_count']} | "+
                     " | ".join(cell(arm) for arm in ("original_frozen_RL","non_RL_source_baseline",
                                                        "federated_two_feature_head","personalized_fedavg_head"))+" |")
    lines+=["","## What we tried to improve — success or negative transfer",""]
    for a in AGENTS:
        lines.append("### "+a)
        for row in (x for x in report["pairwise_comparisons"] if x["agent"]==a):
            lines.append("- **"+row["comparison"]+":** "+row["outcome"]+".")
            for k in ("f1_difference","fpr_reduction","confirmed_positive_coverage_difference",
                      "unlabeled_alert_fraction_reduction_not_fpr"):
                if k in row:lines.append("  - "+k.replace("_"," ")+": "+_fmt(row[k]))
            for kind,t in row["paired_source_group_tests"].items():
                p=t["p_holm_exploratory"]
                lines.append("  - "+kind.replace("_"," ")+
                  f": independent groups with different outcome {t['informative_source_groups']}; "+
                  (f"Holm-adjusted one-sided exploratory p={p:.6g}" if p is not None else
                    "inconclusive: fewer than five informative source groups"))
    lines+=["","## Matched published model-family benchmarks","",
            "- Status: "+report["external_reference_status"]["status"]+".",
            "- "+report["external_reference_status"]["reason"],
            "- These are algorithm-family comparisons on the same original test units, **not** exact reproductions of published research authors' full methods.",
            "",
            "## What still prevents the original thesis hypothesis claim","",
            "- **RQ1:** No directly matched, globally centralized five-agent IDS on the same shared incident/label population. Per-source source-native comparator tests are informative but do not establish the full centralized hypothesis.",
            "- **RQ2:** No genuine multi-stage same-attack episode with paired MA-IDS and Snort/Suricata timestamps.",
            "- **RQ3:** Five-source study is NONPRIVATE; formal five-client epsilon/delta accounting absent.",
            "- **RQ4:** No demonstrated autonomous online RL policy updates in this replay.",
            "- **RQ5:** Saved decisions from unrelated cohorts do not establish real inter-agent message ON/OFF improvement.",
            "- **All:** Original test cohorts were already inspected. Results remain exploratory.",
            "",
            "## Proposed supervisor approval decision","",
            "- Confirm whether source-native per-agent matching and honest negative transfer results satisfy the scoped prototype deliverable.",
            "- If the paper requires Snort/DNN head-to-head claims, approve obtaining comparable original same-row outputs rather than reusing synthetic benchmark metrics.",
            "- If the paper requires RQ2/RQ5, approve an independently labelled shared attack campaign before incident-level claims.",
            "- If formal DP and online adaptation remain mandatory, confirm the scope and time available for distinct new experiments.",
            ""]
    return "\n".join(lines)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=ROOT)
    p.add_argument("--phase6-run",type=Path,default=Path(
        "results/maids_integrated/phase6_final_v1/run_20261108T144408139972Z"))
    p.add_argument("--central-report",type=Path,default=Path(
        "results/maids_integrated/central_question_end_to_end_v1/LATEST_REPORT.json"))
    p.add_argument("--reference-report",type=Path,default=Path(
        "dashboard/maids_react_dashboard/public/phase6_matched_baselines.json"))
    p.add_argument("--output",type=Path)
    args=p.parse_args()
    root=args.root.resolve()
    def rooted(x):
        return x.resolve() if x.is_absolute() else root/x
    name=dt.datetime.now(dt.timezone.utc).strftime("run_%Y%m%dT%H%M%S%fZ")
    destination=rooted(args.output) if args.output else root/"results/maids_integrated/original_five_real_benchmark_v1"/name
    run(root,rooted(args.phase6_run),rooted(args.central_report),rooted(args.reference_report),destination)

if __name__=="__main__":
    main()
