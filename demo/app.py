"""Presentation dashboard for the existing MA-IDS coordination experiments."""
import sys
import os
import json
import hashlib
import time
from collections import Counter
from pathlib import Path
import streamlit as st
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ma_ids.experiments.synthetic_multistage_e2e_v1 import DEPLOYMENTS, EDGES, evaluate
from ma_ids.experiments.correlation_ambiguity_ablation_v1 import compare, link_pairs

st.set_page_config(page_title="MA-IDS", layout="wide")
st.title("MA-IDS")
st.markdown("""<style>.block-container{padding-top:2rem;max-width:1440px} [data-testid="stMetric"]{border:1px solid #64748b55;border-radius:12px;padding:14px} [data-testid="stSidebar"]{border-right:1px solid #64748b55}</style>""",unsafe_allow_html=True)
st.caption("Multi-Agent Intrusion Detection System")
page = st.sidebar.radio("Workspace", ["Overview","Specialists","Federated learning","Federated security","Incident investigation","Threat hunting","Adaptation","Additional research evaluations"])
names = {"traffic_monitor":"Traffic Monitor", "behavior_analyst":"Behaviour Analyst", "privilege_escalation":"Privilege Escalation", "file_integrity":"File Integrity", "lateral_movement":"Lateral Movement"}
adapters = dict(zip(names, ["Flow preprocessing", "User activity features", "System-call n-grams", "File event features", "Authentication graph"]))
models = dict(zip(names, ["DQN","PPO","SAC","DQN","GAT + actor-critic"]))
@st.cache_data
def load_archive(directory):
    root=Path(directory)
    batches=[]
    for seed in range(42,47):
        report=json.loads((root/f"seed_{seed}_report.json").read_text())
        cases=json.loads((root/f"seed_{seed}_scenarios.json").read_text())
        if report.get("mode")!="verified_original_frozen_native_scores_validation_recalibrated" or report.get("seed")!=seed:
            raise ValueError("Original native-score report required")
        if len(cases)!=70 or any(not c["incident_id"].startswith(f"sim_{seed}_") for c in cases):
            raise ValueError("Unexpected scenario archive")
        if evaluate(cases)["totals"]!=report["totals"]:
            raise ValueError("Saved decisions do not reproduce archived totals")
        batches.append(cases)
    metrics=[compare([r for c in b for r in c["records"]],windows=(300,))[0] for b in batches]
    signature=(sum(m["positive_specialist_alerts_before"] for m in metrics),sum(m["baseline"]["correct"] for m in metrics),sum(m["baseline"]["incorrect"] for m in metrics),sum(m["ambiguity_aware"]["correct"] for m in metrics),sum(m["ambiguity_aware"]["incorrect"] for m in metrics))
    if signature!=(449,120,44,85,9):
        raise ValueError("Archive does not match the final reported study")
    return batches,metrics
def association_table(metrics):
    rows=[]
    for key,label in (("baseline","Baseline"),("ambiguity_aware","MA-IDS ambiguity-aware")):
        correct=sum(m[key]["correct"] for m in metrics)
        incorrect=sum(m[key]["incorrect"] for m in metrics)
        total=correct+incorrect
        rows.append({"Policy":label,"Correct links":correct,"Incorrect links":incorrect,"Association precision":f"{correct/total:.2%}" if total else "N/A","Original alerts":sum(m["positive_specialist_alerts_after"] for m in metrics)})
    return rows


import pandas as pd

def read_report(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))

def metrics(items):
    for col, (label, value) in zip(st.columns(len(items)), items):
        col.metric(label, value)

def comparison(rows, index):
    frame = pd.DataFrame(rows).set_index(index)
    st.bar_chart(frame)
    st.dataframe(frame, use_container_width=True)

LABELS = {"original_frozen_RL":"Original RL","isolated_two_feature_head":"Isolated head","federated_two_feature_head":"Federated head","isolated_matched_updates_head":"Matched isolated","personalized_fedavg_head":"Personalised FL","centralized_joint_head":"Central joint","federated_site_noise_eps1":"Noise ε=1","federated_site_noise_eps3":"Noise ε=3","federated_site_noise_eps8":"Noise ε=8"}

@st.cache_data
def final_evidence():
    raw=(ROOT/"evaluation/final_v16/end_to_end_report.json").read_bytes()
    if hashlib.sha256(raw).hexdigest()!="3cae892851a409a9e0e53bf3ea08460906cfa38282d225e56f15cebe4a166fe4":
        raise ValueError("Final V16 evidence hash mismatch")
    d=json.loads(raw)
    if d["schema"]!="maids_final_end_to_end_v1" or not d["prior_five_arms_reproduced"] or set(d["arms"])!=set(LABELS):
        raise ValueError("Unexpected final V16 evidence")
    return d

def show_native(d):
    st.dataframe([{"Configuration":LABELS[k],"Accuracy":f"{v['accuracy']:.2%}","F1":f"{v['f1']:.3f}","FPR":f"{v['fpr']:.2%}"} for k,v in d["binary_native_micro_summary"].items()],hide_index=True,use_container_width=True)
    st.caption("11,340 binary-labelled records (UNSW, ADFA-LD, SILRAD). CERT and LANL contribute to learning but are excluded from binary accuracy.")

def show_integrated(d):
    st.subheader("Integrated detection and incident association")
    st.caption("Nine configurations; identical 350 constructed episodes. Archived results, not live training.")
    chosen=st.selectbox("Detection configuration",list(LABELS),format_func=lambda k:LABELS[k])
    t=d["arms"][chosen]["totals"]
    metrics([("Attack episodes with alerts",f"{t['attack_episodes_with_alert']}/300"),("Benign episodes flagged",f"{t['benign_episodes_with_alert']}/50"),("Alerts preserved",f"{t['alerts_after']}/{t['alerts']}")])
    def pct(x): return "Undefined" if x is None else f"{x:.2%}"
    st.dataframe([{"Policy":"Baseline","Correct links":t["baseline_correct"],"Incorrect links":t["baseline_incorrect"],"Precision":pct(t["baseline_precision"])},{"Policy":"Ambiguity-aware","Correct links":t["strict_correct"],"Incorrect links":t["strict_incorrect"],"Precision":pct(t["strict_precision"])}],hide_index=True)
    st.dataframe([{"Configuration":LABELS[k],"Episode accuracy":pct(v["totals"]["constructed_episode_accuracy"]),"Attack coverage":f"{v['totals']['attack_episodes_with_alert']}/300","Alerts":v["totals"]["alerts"],"Baseline precision":pct(v["totals"]["baseline_precision"]),"Strict precision":pct(v["totals"]["strict_precision"]),"Strict correct":v["totals"]["strict_correct"],"Strict incorrect":v["totals"]["strict_incorrect"]} for k,v in d["arms"].items()],hide_index=True,use_container_width=True)
    st.caption("Each configuration retains its own alerts; the heads may change which events alert. Constructed episode accuracy is not real-world incident accuracy. Zero alerts means undefined association precision.")

def research(page):
    closure = "evaluation/coordination/closure_002/REPORTED_SUMMARY.json"
    st.header(page)
    if page == "Overview":
        native = read_report(closure)["source_native"]
        metrics([("Specialists", native["models_scored"]), ("Primary datasets", 5), ("Network segments", 5)])
        metrics([("Native decisions", native["total_decisions"]), ("Native alerts", native["total_alerts"]), ("Research questions", 5)])
        st.caption("Native execution: separate source-specific cohorts; alert counts are not accuracy.")
        st.graphviz_chart('digraph { rankdir=TB; node [shape=box,style="rounded,filled",fillcolor="#e5edf5",fontcolor="#14283e"]; local [label="Five local network segments"]; agents [label="Native adapters and independent specialists"]; heads [label="Compatible replicas or score-rank heads"]; fl [label="Federated Coordinator"]; context [label="Knowledge and Incident Coordinators"]; output [label="Preserved alerts and incident evidence"]; local -> agents; agents -> heads; heads -> fl; fl -> heads; agents -> context; context -> output; }')
        st.table([{"Research question":"Detection (RQ1)","Finding":"Mixed performance against conventional baselines"},{"Research question":"Threat hunting (RQ2)","Finding":"Automatic retrospective evidence retrieval"},{"Research question":"Federation and privacy (RQ3)","Finding":"Measured utility costs and robust aggregation"},{"Research question":"Adaptation (RQ4)","Finding":"Delayed-label updates reduced F1"},{"Research question":"Collaboration (RQ5)","Finding":"Permissioned context exchange and incident association"}])
        st.caption("V16 research scope and native execution summary")
    elif page == "Specialists":
        a = read_report(closure)["source_native"]
        metrics([("Decisions",a["total_decisions"]),("Original alerts",a["total_alerts"]),("Records per specialist",a["records_per_model"])])
        st.dataframe([{"Specialist":names[k],"Dataset":DEPLOYMENTS[k][1],"Algorithm":models[k],"Features":n,"Alerts":a["alert_counts"][k]} for k,n in zip(names,[192,8,384,35,44])],hide_index=True,use_container_width=True)
        chosen=st.selectbox("Specialist",list(names),format_func=lambda k:names[k])
        st.graphviz_chart('digraph { rankdir=LR; node [shape=box,style=rounded]; data [label="'+DEPLOYMENTS[chosen][1]+'"]; adapter [label="'+adapters[chosen]+'"]; model [label="'+models[chosen]+'"]; out [label="Independent decision"]; data -> adapter -> model -> out; }')
        st.metric("Alerts in selected cohort",a["alert_counts"][chosen])
        st.bar_chart(pd.Series({names[k]:v for k,v in a["alert_counts"].items()},name="Alerts"))
        st.caption("Table 4.1 - source-native reported execution. Alert counts are not accuracy.")
    elif page == "Federated learning":
        from scripts.maids_final_scoped_fl_evidence_v1 import evaluate as audit_fl
        d=audit_fl(ROOT/"evaluation/federation/unsw_centralized_dnn_report.json",ROOT/"evaluation/federation/unsw_dp_sweep.json")
        view=st.radio("Learning pathway",["Five specialist heads","Compatible DQN replicas","Traffic Monitor privacy"],horizontal=True)
        if view=="Compatible DQN replicas":
            st.graphviz_chart('digraph { rankdir=LR; node [shape=box,style=rounded]; local [label="5 local DQN clients"]; agg [label="FedAvg"]; shared [label="Shared DQN"]; local -> agg -> shared; shared -> local [label="Broadcast"]; }')
            comparison([{"Metric":label,"Centralised DNN":d["centralised_DNN"][k],"Federated DQN":d["federated_DQN_no_noise"][k]} for k,label in [("f1","F1"),("recall","Recall"),("false_positive_rate","FPR"),("pr_auc","PR-AUC")]],"Metric")
            st.caption("Table 4.5 - different architectures, objectives and operating points.")
        elif view=="Five specialist heads":
            st.graphviz_chart('digraph { rankdir=LR; node [shape=box,style=rounded]; score [label="Frozen specialist score"]; anomaly [label="Isolation Forest score"]; rank [label="Two source-relative ranks"]; head [label="Head: 2 weights + bias"]; avg [label="FedAvg"]; score -> rank; anomaly -> rank; rank -> head -> avg; avg -> head; }')
            final=final_evidence()
            for col,(key,label) in zip(st.columns(5),names.items()):
                with col:
                    st.write(label)
                    st.caption(models[key]+" | local rank inputs")
            metrics([("Participating roles",5),("Shared parameters",3),("Training rounds",80)])
            st.subheader("Native benchmark comparison")
            show_native(final)
            st.caption("The five frozen RL models retain their original parameters. Only the common head is federated.")
            st.subheader("Matched central and federated heads")
            st.dataframe([{ "Training":LABELS[k], "Native accuracy":f"{final['binary_native_micro_summary'][k]['accuracy']:.2%}", "Native F1":f"{final['binary_native_micro_summary'][k]['f1']:.3f}"} for k in ("centralized_joint_head","federated_two_feature_head")],hide_index=True)
            st.caption("Identical observed performance under the evaluated one-step weighted objective; not formal equivalence.")
            st.subheader("Five-role Gaussian site-noise simulation")
            st.dataframe([{"Ideal epsilon target":e,"Native accuracy":f"{final['binary_native_micro_summary'][k]['accuracy']:.2%}","Native F1":f"{final['binary_native_micro_summary'][k]['f1']:.3f}","Aggregate noise SD":f"{final['privacy_simulation']['arms'][k]['gaussian_std_on_aggregate_gradient']:.3f}"} for e,k in [(i,f"federated_site_noise_eps{i}") for i in (1,3,8)]],hide_index=True)
            st.caption("One noise realization per setting; conditional site-level accounting only. No audited private release.")
        else:
            rows=d["privacy_noise_sweep"]
            selected=st.selectbox("Noise multiplier",[r["sigma"] for r in rows])
            r=next(r for r in rows if r["sigma"]==selected)
            eps=r["epsilon_upper_bound_values"][0]
            metrics([("Noise",selected),("Mean F1",f"{r['mean_f1']:.2%}"),("Conditional site epsilon","Not accounted" if eps is None else f"{eps:.3f}")])
            st.line_chart(pd.DataFrame([{"Noise":r["sigma"],"F1":r["mean_f1"]} for r in rows]).set_index("Noise"))
            st.caption("Table 4.10 - conditional privacy accounting, not a system-wide guarantee.")
    elif page == "Federated security":
        st.caption("Compatible Traffic Monitor replicas only; not heterogeneous specialist corruption testing.")
        d=read_report("evaluation/federation/robustness/report.json")
        n=st.radio("Corrupted clients",[0,1,2],index=2,horizontal=True)
        rows=pd.DataFrame([{"Clients":r["malicious_clients"],"Method":r["aggregator"],"F1":r["test"]["f1"]} for r in d["results"]])
        chart=rows.groupby(["Clients","Method"])["F1"].mean().unstack()
        chart=chart.rename(columns={"fedavg":"FedAvg","median":"Median","trimmed_mean":"Trimmed mean"})
        metrics([(k,f"{v:.3f}") for k,v in chart.loc[n].items()])
        for i,col in enumerate(st.columns(5)):
            with col:
                with st.container(border=True):
                    st.write(f"Client {i+1}")
                    st.write("Corrupted" if i<n else "Honest")
        st.bar_chart(chart.loc[n])
        st.line_chart(chart)
        st.caption("Table 4.11 - one-round sign-flip study; client positions illustrate counts.")
    elif page == "Threat hunting":
        d=read_report("evaluation/coordination/offline_hunting_report.json")["results"]
        seed=st.selectbox("Evaluation cohort",["All seeds",0,1,2,3,4])
        v=d["methods"] if seed=="All seeds" else next(r for r in d["per_seed"] if r["seed"]==seed)
        count=d["total_hunt_queries"] if seed=="All seeds" else v["triggers"]
        metrics([("Automatic hunts",count),("Lookback steps",10),("Items per hunt",3)])
        st.graphviz_chart('digraph { rankdir=LR; node [shape=box,style=rounded]; alert [label="Specialist alert"]; prior [label="Earlier nonalert observations"]; rank [label="Rank and retrieve"]; alert -> prior -> rank; }')
        comparison([{"Method":label,"Attack-labelled":v[k]["unique_attack_labeled_evidence_events"],"Benign":v[k]["unique_benign_evidence_events"]} for k,label in [("recency","Recency"),("specialist","Specialist-guided")]],"Method")
        metrics([(label+" precision",f"{v[k]['unique_evidence_attack_precision']:.2%}") for k,label in [("recency","Recency"),("specialist","Specialist-guided")]])
        st.caption("Tables 4.8-4.9 - temporal retrospective retrieval; no new detection alerts.")
    elif page == "Adaptation":
        d=read_report("evaluation/adaptation/ait_lds_prequential_summary.json")
        runs=d["runs"]
        selected=st.selectbox("Configuration",range(len(runs)),format_func=lambda i:runs[i]["label_column"]+" / "+runs[i]["agent"])
        r=runs[selected]
        metrics([("Feedback delay",d["feedback_delay"]),("Frozen F1",f"{r['frozen']['f1']:.3f}"),("Adaptive F1",f"{r['adaptive']['f1']:.3f}")])
        comparison([{"Metric":k.upper(),"Frozen":r["frozen"][k],"Adaptive":r["adaptive"][k]} for k in ["f1","recall","fpr"]],"Metric")
        st.caption("Table 4.12 - exploratory AIT-LDS delayed-label DQN configurations.")
    elif page == "Additional research evaluations":
        d=read_report(closure)
        st.write("Coordination policy comparison")
        st.bar_chart(pd.Series({k.replace("_"," ").title():v["alerts"] for k,v in d["final_four_rule_closure"]["policies"].items()},name="Scenario alerts"))
        st.caption("Table 4.15 - 200 constructed scenarios; not detection accuracy.")
        st.write("External compatibility")
        metrics([("OpTC specialist views",d["optc"]["full_total_views"]),("Compatible original predictions",d["optc"]["frozen_original_predictions"])])
        st.caption("Table 4.17 - semantic input compatibility gate.")
        st.write("LANL shared scenario")
        comparison([{"Model":"Centralised Random Forest","Incident recall":.667},{"Model":"Federated","Incident recall":.133}],"Model")
        st.caption("Table 4.6 - six test incidents, 100 alerts/day validation budget.")

if page != "Incident investigation":
    try:
        research(page)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        st.error("Evaluation evidence unavailable: "+str(exc))
    st.stop()

mode = st.sidebar.radio("Experiment", ["Full system", "Two-agent collaboration", "Synthetic data evaluation"])
try:
    archive, historical = load_archive(os.environ.get("MAIDS_RESULTS_DIR",str(Path.home()/"MACS999_project/ma_ids_clean/results/synthetic_multistage_native_v2")))
except (OSError,ValueError,KeyError,TypeError):
    st.error("Original evaluation archive unavailable or does not match the final study. Restore the archived results before running the simulation.")
    st.stop()
if mode=="Synthetic data evaluation":
    selected=[c for batch in archive for c in batch]
else:
    kind="full_five" if mode=="Full system" else "partial_two"
    options=[c for batch in archive for c in batch if c["kind"]==kind]
    selected=[options[0]]
records = [r for c in selected for r in c["records"]]
if mode=="Synthetic data evaluation":
    with st.expander("V16 integrated nine-configuration results",expanded=False):
        try:
            show_integrated(final_evidence())
        except (OSError,ValueError,KeyError,TypeError) as exc:
            st.error(str(exc))
if st.session_state.get("mode") != mode or "step" not in st.session_state or "running" not in st.session_state:
    st.session_state.update(mode=mode,step=0,running=False)
steps = ["Ready","Receive data","Data adapter","Specialist decisions","Knowledge coordination","Results"]
a,b,c = st.columns(3)
if a.button("Run simulation" if st.session_state.step in (0,5) else "Resume", disabled=st.session_state.running,use_container_width=True):
    if st.session_state.step == 5: st.session_state.step=0
    st.session_state.running=True
if b.button("Pause",disabled=not st.session_state.running,use_container_width=True): st.session_state.running=False
if c.button("Reset",use_container_width=True): st.session_state.update(step=0,running=False)
step=st.session_state.step
st.progress(step/5,text=steps[step])

st.subheader("Network segments and specialist pipeline")
header=st.columns([1.2,1.2,1.5,1.6,1.3])
for col,label in zip(header,["Segment","Local dataset","Data adapter","Specialist","Status"]): col.markdown("**"+label+"**")
for agent in names:
    site,dataset,_=DEPLOYMENTS[agent]
    rows=[r for r in records if r["agent"]==agent]
    with st.container(border=True):
        cols=st.columns([1.2,1.2,1.5,1.6,1.3])
        cols[0].write(site.replace("segment_","").title())
        cols[1].write(dataset)
        cols[2].write(adapters[agent])
        cols[3].write(names[agent]+" | "+models[agent])
        if not rows: cols[4].caption("No data / inactive")
        elif step==0: cols[4].caption("Waiting")
        elif step==1: cols[4].write(f"{len(rows)} records")
        elif step==2: cols[4].write("Adapter stage")
        else: cols[4].write(f"{sum(r['decision'] for r in rows)} alerts")
if step>=4:
    st.subheader("Knowledge coordination")
    # Evaluate each seed independently, matching the original experiment runner.
    batches = [[c for c in selected if c["incident_id"].startswith(f"sim_{seed}_")] for seed in range(42,47)]
    batches = [b for b in batches if b]
    reports=[evaluate(b) for b in batches]
    routes=[r for report in reports for r in report["routes"]]
    links=[link_pairs([r for c in batch for r in c["records"]],ambiguity_aware=True) for batch in batches]
    counts=Counter((r["source_agent"],r["recipient_agent"]) for r in routes)
    inputs=Counter(r["agent"] for r in records)
    alerts=Counter(r["agent"] for r in records if r["decision"]==1)
    if mode!="Synthetic data evaluation":
        graph=['digraph { rankdir=LR; node [shape=box,style="rounded,filled",fontname="Arial"]; edge [fontname="Arial"];']
        for agent in names:
            color="#add8e6" if inputs[agent] else "#e5e7eb"
            status=f"{inputs[agent]} records / {alerts[agent]} alerts" if inputs[agent] else "No data"
            graph.append(f'{agent} [label="{names[agent]}\\n{status}",fillcolor="{color}"];')
        for src,dst in EDGES:
            n=counts[src,dst]
            if n:
                graph.append(f'{src} -> {dst} [label="{n} context",color="#15803d",fontcolor="#15803d",penwidth=2.5];')
            else:
                graph.append(f'{src} -> {dst} [style=dashed,color="#9ca3af"];')
        graph.append("}")
        st.graphviz_chart("\n".join(graph))
        st.caption("Green solid: context routed. Grey dashed: authorized route unused. Blue: data available. Grey node: no data.")
    st.table([{"Sender":names[a],"Receiver":names[b],"Messages":counts[a,b],"Status":"Used" if counts[a,b] else "Unused"} for a,b in EDGES])
    st.caption("Context routing and incident association are separate: a recipient can receive context without producing a positive alert.")
    st.subheader("Ambiguity-aware incident association")
    accepted_count=sum(len(a) for a,w in links)
    withheld_count=sum(len(w) for a,w in links)
    for col,label,value in zip(st.columns(3),["Context messages","Accepted associations","Withheld associations"],[len(routes),accepted_count,withheld_count]):
        col.metric(label,value)
    st.write("Link positive alerts only when their token, authorized specialist pair and 300-second window match. Withhold a link if another positive alert from either endpoint specialist shares that token within 300 seconds of either endpoint. Original alerts remain unchanged.")
    lookup={r["event_id"]:r for r in records} if mode!="Synthetic data evaluation" else {}
    if lookup:
        st.table([{"Specialist A":names[lookup[a]["agent"]],"Specialist B":names[lookup[b]["agent"]],"Association":label} for accepted,withheld in links for pairs,label in ((accepted,"Accepted"),(withheld,"Withheld - ambiguous")) for a,b in sorted(pairs)] or [{"Association":"No eligible positive-alert pairs"}])
    if step>=5:
        st.subheader("Results")
        totals=[r["totals"] for r in reports]
        off=sum(t["positive_specialist_alerts_off"] for t in totals)
        on=sum(t["positive_specialist_alerts_on"] for t in totals)
        accepted=sum(len(a) for a,w in links)
        withheld=sum(len(w) for a,w in links)
        for col,label,value in zip(st.columns(4),["Alerts without coordination","Alerts with coordination","Accepted links","Withheld links"],[off,on,accepted,withheld]): col.metric(label,value)
        if all(t["all_original_positive_alerts_preserved"] for t in totals): st.success("All specialist alerts preserved.")
        if mode=="Two-agent collaboration": st.write("Only Traffic Monitor and Lateral Movement receive data. The remaining three agents contribute no decisions or messages.")
        if mode=="Full system":
            st.subheader("Centralized vs. federated detection")
            from scripts.maids_final_scoped_fl_evidence_v1 import evaluate as audit_fl
            evidence = audit_fl(ROOT/"evaluation/federation/unsw_centralized_dnn_report.json", ROOT/"evaluation/federation/unsw_dp_sweep.json")
            central = evidence["centralised_DNN"]
            fed = evidence["federated_DQN_no_noise"]
            st.caption("Historical Traffic Monitor comparison | UNSW-NB15 | 82,332 test records | five seeds")
            st.graphviz_chart('digraph { rankdir=LR; node [shape=box,style=rounded]; local [label="5 local clients"]; aggregate [label="Aggregate model updates"]; global_model [label="Global DQN"]; local -> aggregate -> global_model; }')
            a,b,c=st.columns(3)
            a.metric("Centralized DNN F1",f"{central['f1']:.2%}")
            b.metric("Federated DQN F1",f"{fed['f1']:.2%}",f"{100*(fed['f1']-central['f1']):+.2f} pp")
            c.metric("Federated recall",f"{fed['recall']:.2%}",f"{100*(fed['recall']-central['recall']):+.2f} pp")
            st.table([{"Metric":label,"Centralized DNN":f"{central[k]:.2%}","Federated DQN":f"{fed[k]:.2%}","Better observed result":"Federated" if (fed[k]<central[k] if k=="false_positive_rate" else fed[k]>central[k]) else "Centralized"} for k,label in [("f1","F1"),("recall","Recall"),("false_positive_rate","False positive rate"),("pr_auc","PR-AUC")]])
            st.write("Centralized detection achieved better F1 and fewer false positives. Federated detection achieved higher recall, but flagged more benign traffic. Raw records remain local in the federated design.")
            st.caption("Different model architectures, objectives and decision rules: the F1 reduction cannot be attributed to federation alone.")
            st.subheader("Privacy-utility trade-off")
            st.table([{"Update noise":r["sigma"],"Mean F1":f"{r['mean_f1']:.2%}","Site-level epsilon bound": "Not accounted" if r["epsilon_upper_bound_values"][0] is None else f"{r['epsilon_upper_bound_values'][0]:.3f}"} for r in evidence["privacy_noise_sweep"]])
            st.write("Noise perturbs model updates. Stronger accounted privacy can reduce detection utility; the measured F1 changes are not monotonic. Epsilon applies to the scoped simulated-site experiment.")
        if mode=="Synthetic data evaluation":
            st.subheader("Scenario construction")
            st.write("Sample source-labelled records  ->  assign synthetic incident identities and timestamps  ->  introduce missing stages, delays and token collisions  ->  compare association policies.")
            st.metric("Evaluated scenarios",len(selected))
            metrics=[compare([r for c in batch for r in c["records"]],windows=(300,))[0] for batch in batches]
            st.table(association_table(metrics))
            baseline_bad=sum(m["baseline"]["incorrect"] for m in metrics)
            candidate_bad=sum(m["ambiguity_aware"]["incorrect"] for m in metrics)
            preserved=sum(m["positive_specialist_alerts_after"] for m in metrics)
            withheld_correct=sum(m["abstained_correct"] for m in metrics)
            baseline_correct=sum(m["baseline"]["correct"] for m in metrics)
            candidate_correct=sum(m["ambiguity_aware"]["correct"] for m in metrics)
            for col,label,value in zip(st.columns(3),["Association precision","Original alerts retained","Incorrect links reduced"],[f"{candidate_correct/(candidate_correct+candidate_bad):.2%}",f"{preserved}/{preserved}",f"{(baseline_bad-candidate_bad)/baseline_bad:.2%}"]):
                col.metric(label,value)
            st.write(f"Baseline precision: {baseline_correct/(baseline_correct+baseline_bad):.2%}. Correct links withheld: {withheld_correct}.")
if st.session_state.running:
    if step>=5:
        st.session_state.running=False
        st.rerun()
    else:
        time.sleep(1.5)
        st.session_state.step+=1
        st.rerun()
