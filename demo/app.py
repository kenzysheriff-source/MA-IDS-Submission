"""Presentation dashboard for the existing MA-IDS coordination experiments."""
import sys
import os
import json
import time
from collections import Counter
from pathlib import Path
import streamlit as st
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ma_ids.experiments.synthetic_multistage_e2e_v1 import DEPLOYMENTS, EDGES, evaluate
from ma_ids.experiments.correlation_ambiguity_ablation_v1 import compare, link_pairs

st.set_page_config(page_title="MA-IDS", layout="wide")
st.title("MA-IDS | Live Simulation")
st.caption("Multi-Agent Intrusion Detection System")
mode = st.sidebar.radio("Experiment", ["Full system", "Two-agent collaboration", "Synthetic data evaluation"])
names = {"traffic_monitor":"Traffic Monitor", "behavior_analyst":"Behaviour Analyst", "privilege_escalation":"Privilege Escalation", "file_integrity":"File Integrity", "lateral_movement":"Lateral Movement"}
adapters = dict(zip(names, ["Flow preprocessing", "User activity features", "System-call n-grams", "File event features", "Authentication graph"]))
models = dict(zip(names, ["DQN","PPO","SAC","DQN","GAT + actor–critic"]))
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
        cols[3].write(names[agent]+" · "+models[agent])
        if not rows: cols[4].caption("⚪ No data / inactive")
        elif step==0: cols[4].caption("Waiting")
        elif step==1: cols[4].write(f"🔵 {len(rows)} records")
        elif step==2: cols[4].write("🔵 Adapter stage")
        else: cols[4].write(f"{'🔴' if any(r['decision'] for r in rows) else '🟢'} {sum(r['decision'] for r in rows)} alerts")
if step>=4:
    st.subheader("Federated knowledge coordination")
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
        st.table([{"Specialist A":names[lookup[a]["agent"]],"Specialist B":names[lookup[b]["agent"]],"Association":label} for accepted,withheld in links for pairs,label in ((accepted,"Accepted"),(withheld,"Withheld — ambiguous")) for a,b in sorted(pairs)] or [{"Association":"No eligible positive-alert pairs"}])
    if step>=5:
        st.subheader("Simulation results")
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
            st.caption("Historical Traffic Monitor comparison • UNSW-NB15 • 82,332 test records • five seeds")
            st.graphviz_chart('digraph { rankdir=LR; node [shape=box,style=rounded]; local [label="5 local clients"]; aggregate [label="Aggregate model updates"]; global_model [label="Global DQN"]; local -> aggregate -> global_model; }')
            a,b,c=st.columns(3)
            a.metric("Centralized DNN F1",f"{central['f1']:.2%}")
            b.metric("Federated DQN F1",f"{fed['f1']:.2%}",f"{100*(fed['f1']-central['f1']):+.2f} pp")
            c.metric("Federated recall",f"{fed['recall']:.2%}",f"{100*(fed['recall']-central['recall']):+.2f} pp")
            st.table([{"Metric":label,"Centralized DNN":f"{central[k]:.2%}","Federated DQN":f"{fed[k]:.2%}","Better observed result":"Federated" if (fed[k]<central[k] if k=="false_positive_rate" else fed[k]>central[k]) else "Centralized"} for k,label in [("f1","F1"),("recall","Recall"),("false_positive_rate","False positive rate"),("pr_auc","PR-AUC")]])
            st.write("Centralized detection achieved better F1 and fewer false positives. Federated detection achieved higher recall, but flagged more benign traffic. Raw records remain local in the federated design.")
            st.caption("Different model architectures, objectives and decision rules: the F1 reduction cannot be attributed to federation alone.")
            st.subheader("Privacy–utility trade-off")
            st.table([{"Update noise":r["sigma"],"Mean F1":f"{r['mean_f1']:.2%}","Site-level epsilon bound": "Not accounted" if r["epsilon_upper_bound_values"][0] is None else f"{r['epsilon_upper_bound_values'][0]:.3f}"} for r in evidence["privacy_noise_sweep"]])
            st.write("Noise perturbs model updates. Stronger accounted privacy can reduce detection utility; the measured F1 changes are not monotonic. Epsilon applies to the scoped simulated-site experiment.")
            st.subheader("MA-IDS coordination contribution")
            st.caption("Separate incident association evaluation")
            st.table(association_table(historical))
            baseline_bad=sum(m["baseline"]["incorrect"] for m in historical)
            candidate_bad=sum(m["ambiguity_aware"]["incorrect"] for m in historical)
            preserved=sum(m["positive_specialist_alerts_after"] for m in historical)
            st.success(f"{(baseline_bad-candidate_bad)/baseline_bad:.1%} fewer incorrect associations, with all {preserved} original alerts preserved.")
            withheld_correct=sum(m["abstained_correct"] for m in historical)
            st.write(f"The stricter policy withholds ambiguous associations, including {withheld_correct} correct links. MA-IDS improves association reliability, not universal detection performance.")
        if mode=="Synthetic data evaluation":
            st.subheader("How synthetic scenarios are formed")
            st.write("Sample source-labelled records → assign synthetic incident identities and timestamps → introduce missing stages, delays and token collisions → compare association policies.")
            st.metric("Evaluated scenarios",len(selected))
            metrics=[compare([r for c in batch for r in c["records"]],windows=(300,))[0] for batch in batches]
            st.table(association_table(metrics))
if st.session_state.running:
    if step>=5:
        st.session_state.running=False
        st.rerun()
    else:
        time.sleep(1.5)
        st.session_state.step+=1
        st.rerun()
