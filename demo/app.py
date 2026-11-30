"""Read-only presentation of existing MA-IDS experiments."""
import json
import sys
from pathlib import Path
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ma_ids.experiments.synthetic_multistage_e2e_v1 import (
    DEPLOYMENTS, scripted_pools, construct_cases, evaluate, load_native_exports)
from ma_ids.experiments.correlation_ambiguity_ablation_v1 import compare, link_pairs

st.set_page_config(page_title="MA-IDS Research Demonstration", layout="wide")
st.title("MA-IDS | Research demonstration")
st.caption("MACS999 • Logical network segments • Offline experiment execution")
def read(path):
    return json.loads((ROOT / path).read_text())
models = dict(zip(("traffic_monitor","behavior_analyst","privilege_escalation","file_integrity","lateral_movement"),
                  ("DQN","PPO","SAC","DQN","GAT + actor–critic")))
adapters = {
    "traffic_monitor": "UNSWNB15Adapter / native flow preprocessing",
    "behavior_analyst": "CERT features / RobustScaler",
    "privilege_escalation": "ADFA syscall n-gram detector",
    "file_integrity": "SILRAD processed feature matrix",
    "lateral_movement": "LANL graph / native observation preparation",
}
def name(a): return a.replace("_"," ").title()
mode = st.sidebar.radio("Scenario", ["1 · Full architecture","2 · Two-agent collaboration","3 · Synthetic study"])
seed = st.sidebar.selectbox("Existing experiment seed", [42,43,44,45,46])
manifest = st.sidebar.text_input("Optional local native-export manifest path")
try:
    pools, provenance = load_native_exports(Path(manifest).expanduser()) if manifest else scripted_pools()
    cases = construct_cases(pools, seed, 10)
except Exception as exc:
    st.error(f"Cannot load original inputs: {exc}")
    st.stop()
st.info("Verified checkpoint hashes; saved native decisions, not live inference." if manifest else
        "SCRIPTED SOFTWARE CONTROL — original generator and coordinator execute live. No trained-model inference or raw adapter execution.")
kind = "full_five" if mode.startswith("1") else "partial_two"
if not mode.startswith("3"):
    options = [c for c in cases if c["kind"] == kind]
    selected = st.selectbox("Existing generated case", options, format_func=lambda c:c["incident_id"])
    records = selected["records"]
else:
    records = [r for c in cases for r in c["records"]]
key = f"{mode}:{seed}:{manifest}:{selected['incident_id'] if not mode.startswith('3') else 'all'}"
if st.session_state.get("case_key") != key:
    st.session_state.case_key = key
    st.session_state.step = 0
steps = ["Ready","Source records","Data adapter boundary","Specialist decisions","Cross-site coordination","Results"]
a,b,c = st.columns(3)
if a.button("Run simulation", use_container_width=True): st.session_state.step = 5
if b.button("Next step", use_container_width=True): st.session_state.step = min(5,st.session_state.step+1)
if c.button("Reset", use_container_width=True): st.session_state.step = 0
step = st.session_state.step
st.progress(step/5, text=steps[step])
st.subheader("Five independent logical network segments")
for agent,(site,dataset,signal) in DEPLOYMENTS.items():
    rows = [r for r in records if r["agent"] == agent]
    with st.container(border=True):
        cols = st.columns([1,1,2,1,1])
        cols[0].markdown(f"**{site}**")
        cols[1].write(dataset if step>=1 else "Dataset")
        cols[2].write(adapters[agent] if step>=2 else "Data adapter")
        cols[3].write(f"{name(agent)} · {models[agent]}")
        if not rows:
            cols[4].caption("⚪ No input data — no contribution")
        elif step>=3:
            cols[4].write(f"{len(rows)} records / {sum(r['decision'] for r in rows)} alerts")
        else:
            cols[4].caption("Waiting")
st.caption("Adapter labels describe the native pipeline in scripts/run_ma_ids_all_five_native_v2.py; this replay starts after that boundary.")
if step>=1:
    with st.expander("Source record references and synthetic timestamps", expanded=step==1):
        st.dataframe([{k:r[k] for k in ("site_id","source_dataset","source_event_ref_sha256","timestamp","scenario_kind")} for r in records], hide_index=True)
if step>=3:
    with st.expander("Specialist decisions (1 = alert, 0 = no alert)", expanded=step==3):
        st.dataframe([{k:r[k] for k in ("agent","event_id","decision")} for r in records], hide_index=True)
if step>=4:
    report = evaluate(cases if mode.startswith("3") else [selected])
    baseline,_ = link_pairs(records)
    candidate,withheld = link_pairs(records,ambiguity_aware=True)
    st.subheader("Cross-site knowledge coordination")
    st.caption("Authorized logical routing; no raw telemetry transport or deployed authentication. Federation training is separate.")
    routes = report["routes"]
    if routes: st.dataframe(routes,hide_index=True)
    else: st.write("No eligible context routes for these decisions.")
    if not mode.startswith("3"):
        st.graphviz_chart("digraph { rankdir=LR; " + ";".join(f'"{a}" [style=filled, fillcolor="{ "lightblue" if any(r["agent"]==a for r in records) else "lightgray"}"]' for a in DEPLOYMENTS) + ";" + ";".join(f'"{r["source_agent"]}" -> "{r["recipient_agent"]}"' for r in routes) + "}")
    if step>=5:
        t=report["totals"]
        cols=st.columns(4)
        for col,label,val in zip(cols,["Alerts OFF","Alerts ON","Baseline links","Stricter links"],[t["positive_specialist_alerts_off"],t["positive_specialist_alerts_on"],len(baseline),len(candidate)]):
            col.metric(label,val)
        st.success("All original alerts preserved" if t["all_original_positive_alerts_preserved"] else "Alert preservation failed")
        st.write("Withheld associations:",len(withheld))
        st.dataframe([{"event_a":a,"event_b":b,"decision":"Accepted" if (a,b) in candidate else "Withheld"} for a,b in sorted(baseline)],hide_index=True)
        if mode.startswith("2"):
            st.write("Non-participating agents have no records, no decisions and no context routes in this case.")
        if mode.startswith("3"):
            st.subheader("Synthetic generation and evaluation")
            st.write("Seeded sampling by source label, not prediction; seven scenario types per repeat when benign pools exist. Synthetic incident IDs, tokens and timestamps are assigned; decoys reuse tokens. Truth is used only to evaluate links.")
            st.dataframe(report["cases"],hide_index=True)
            result=compare(records)
            st.dataframe([{"Window (s)":r["window_seconds"],"Baseline correct":r["baseline"]["correct"],"Baseline incorrect":r["baseline"]["incorrect"],"Stricter correct":r["ambiguity_aware"]["correct"],"Stricter incorrect":r["ambiguity_aware"]["incorrect"],"Valid links withheld":r["abstained_correct"]} for r in result],hide_index=True)
            st.json(result,expanded=False)
            st.subheader("Historical 350-case native-score study (reported, not recomputed)")
            st.markdown((ROOT/"evaluation/coordination/study_notes.md").read_text())
            st.subheader("Separate historical 200-case voting study")
            closure=read("evaluation/coordination/closure_002/REPORTED_SUMMARY.json")
            st.json(closure["final_four_rule_closure"],expanded=False)
        if mode.startswith("1"):
            st.subheader("Archived independent specialist inference")
            closure=read("evaluation/coordination/closure_002/REPORTED_SUMMARY.json")
            st.caption("User-reported WSL summary, not independently recomputed; separate source datasets.")
            st.json(closure["source_native"],expanded=False)
            st.subheader("Federated learning — separate archived UNSW experiment")
            dp=read("evaluation/federation/unsw_dp_sweep.json")
            central=read("evaluation/federation/unsw_centralized_dnn_report.json")
            st.write("Compatible Traffic Monitor clients only; no aggregation of heterogeneous specialist models. No live training.")
            st.dataframe([{"Seed":r["seed"],"Clients":r["clients"],"Rounds":r["rounds"],"Noise multiplier":r["noise_multiplier"],"Test F1":r["test"]["f1"]} for r in dp["runs"]],hide_index=True)
            st.dataframe([{"Centralized seed":r["seed"],"Test F1":r["test"]["f1"]} for r in central["results"]],hide_index=True)
            st.caption("Different objectives and operating points limit attribution to federation.")
st.caption("Sources: ma_ids/experiments/synthetic_multistage_e2e_v1.py • correlation_ambiguity_ablation_v1.py • evaluation/coordination • evaluation/federation")
