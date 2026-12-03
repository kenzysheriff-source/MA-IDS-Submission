"""MA-IDS thesis demonstration: experiments, evidence and a live coordination console.

Every result on these pages is read from a digest-verified file in ``evaluation/``
through ``demo/evidence.py``. The live console executes the repository's own
coordinator on explicitly illustrative, predefined example decisions.
"""
from __future__ import annotations

import os
import sys
import time
from collections import Counter
from pathlib import Path

import pandas as pd
import streamlit as st

DEMO = Path(__file__).resolve().parent
ROOT = DEMO.parent
for path in (str(ROOT), str(DEMO)):
    if path not in sys.path:
        sys.path.insert(0, path)

import evidence as ev  # noqa: E402
from experiments import CENTRAL_QUESTION, EXPERIMENTS, RQS, pct  # noqa: E402
from ma_ids.experiments.correlation_ambiguity_ablation_v1 import compare, link_pairs  # noqa: E402
from ma_ids.experiments.synthetic_multistage_e2e_v1 import (  # noqa: E402
    DEPLOYMENTS, EDGES, construct_cases, evaluate, scripted_pools)

st.set_page_config(page_title="MA-IDS thesis demonstration", layout="wide")
st.markdown("""<style>
.block-container{padding-top:1.6rem;max-width:1400px}
[data-testid="stMetric"]{border:1px solid #64748b44;border-radius:10px;padding:10px 14px}
.badge{display:inline-block;padding:2px 10px;margin:0 6px 6px 0;border-radius:999px;font-size:.8rem;
       border:1px solid #64748b66}
.rq{background:#0e749022}.ref{background:#64748b22}.cls{background:#ca8a0422}.warn{background:#dc262622}
</style>""", unsafe_allow_html=True)

EXPERIMENT_PAGES = {f"{e.key} · {e.title}": e for e in EXPERIMENTS}
PAGES = (["Overview"] + list(EXPERIMENT_PAGES)
         + ["Research findings", "Live demonstration", "Additional evaluations"])

st.sidebar.title("MA-IDS")
st.sidebar.caption("Multi-Agent Intrusion Detection System")
page = st.sidebar.radio("Navigate", PAGES, label_visibility="collapsed")
st.sidebar.divider()



def badges(*items):
    st.markdown("".join(f'<span class="badge {cls}">{text}</span>' for cls, text in items),
                unsafe_allow_html=True)


def metric_row(items):
    for col, (label, value) in zip(st.columns(len(items)), items):
        col.metric(label, value)


def f3(x):
    return "—" if x is None else f"{x:.3f}"


# ------------------------------------------------------------------ results views

def view_e1():
    n = ev.native_execution()
    metric_row([("Specialists executed", len(n["alert_counts"])),
                ("Records per specialist", n["records_per_model"]),
                ("Native decisions", f"{n['decisions']:,}"), ("Alerts", n["alerts"])])
    st.caption(f"Source-native execution · {n['sampling']} sampling · seed {n['seed']}")
    rows = ev.source_native_arms()
    binary = pd.DataFrame([r for r in rows if r["status"] == "SOURCE_LABELED_BINARY"])
    binary["Source"] = binary["agent"].map(lambda a: f"{ev.SPEC[a][0]} ({ev.AGENTS[a]})")
    binary["Arm"] = binary["arm"].map(ev.ARM_LABELS)
    st.markdown("**Binary-labelled sources — test F1 by arm**")
    st.bar_chart(binary.pivot(index="Source", columns="Arm", values="f1"), stack=False,
                 y_label="F1", height=320)
    st.dataframe(binary[["Source", "Arm", "test_count", "tp", "fp", "fn", "tn", "precision",
                         "recall", "f1", "fpr"]].rename(columns={"test_count": "Events",
                                                                 "fpr": "FPR"}),
                 hide_index=True, width="stretch",
                 column_config={c: st.column_config.NumberColumn(format="%.3f")
                                for c in ("precision", "recall", "f1", "FPR")})
    pu = pd.DataFrame([r for r in rows if r["status"] != "SOURCE_LABELED_BINARY"])
    pu["Source"] = pu["agent"].map(lambda a: f"{ev.SPEC[a][0]} ({ev.AGENTS[a]})")
    pu["Arm"] = pu["arm"].map(ev.ARM_LABELS)
    pu["Known positives detected"] = pu.apply(lambda r: f"{r.known_detected}/{r.known_positives}", axis=1)
    pu["Coverage"] = pu["coverage"].map(pct)
    pu["Unlabelled alert fraction (not FPR)"] = pu["unlabelled_alert_fraction"].map(pct)
    st.markdown("**Positive-unlabelled sources**")
    st.dataframe(pu[["Source", "Arm", "Known positives detected", "Coverage",
                     "Unlabelled alert fraction (not FPR)"]], hide_index=True,
                 width="stretch")
    with st.expander("Non-RL comparator column (thesis Table 4.2, not bundled)"):
        thesis_only("non_rl_comparator")


def view_e2():
    df = pd.DataFrame(ev.retrained_pairs())
    df["Specialist"] = df["agent"].map(ev.AGENTS)
    for name, (agent, left, right) in ev.SPECIALIST_PAIRS.items():
        part = df[df["file"] == name]
        st.markdown(f"**{ev.AGENTS[agent]} — {right}** · `{name}` · {int(part.events.iloc[0]):,} events")
        cols = ["variant", "tp", "fp", "fn", "tn", "precision", "recall", "f1", "fpr",
                "unlabelled_alert_fraction"]
        st.dataframe(part[cols].rename(columns={"variant": "Checkpoint", "fpr": "FPR",
                                                "unlabelled_alert_fraction": "Unlabelled alert fraction"}),
                     hide_index=True, width="stretch",
                     column_config={c: st.column_config.NumberColumn(format="%.4f")
                                    for c in ("precision", "recall", "f1", "FPR",
                                              "Unlabelled alert fraction")})


def view_e3():
    d = ev.central_vs_federated()
    labels = {"f1": "F1", "recall": "Recall", "false_positive_rate": "False-positive rate",
              "pr_auc": "PR-AUC"}
    rows = pd.DataFrame([{"Metric": labels[r["metric"]], "Centralised DNN": r["central_mean"],
                          "Federated DQN (5 clients)": r["federated_mean"],
                          "Centralised SD": r["central_sd"], "Federated SD": r["federated_sd"]}
                         for r in d["rows"]])
    metric_row([(r.Metric + " (central → federated)",
                 f"{r['Centralised DNN']:.3f} → {r['Federated DQN (5 clients)']:.3f}")
                for _, r in rows.iterrows()])
    st.bar_chart(rows.set_index("Metric")[["Centralised DNN", "Federated DQN (5 clients)"]],
                 stack=False, height=300)
    st.dataframe(rows, hide_index=True, width="stretch",
                 column_config={c: st.column_config.NumberColumn(format="%.4f")
                                for c in rows.columns if c != "Metric"})
    c1, c2, c3 = st.columns(3)
    c1.markdown("**Centralised design**")
    c1.json(d["central_design"], expanded=False)
    c2.markdown("**Federated design**")
    c2.json(d["federated_design"], expanded=False)
    c3.markdown("**Comparability recorded in the report**")
    c3.json(d["comparability"], expanded=False)


def view_e4():
    d = ev.noise_sweep()
    df = pd.DataFrame(d["rows"])
    df["ε upper bound"] = df["epsilon"].map(lambda e: "none (no noise)" if e is None else f"{e:.2f}")
    sigma = st.select_slider("Noise multiplier σ", options=list(df["sigma"]), value=0.0)
    r = df[df.sigma == sigma].iloc[0]
    ref = d["all_positive_reference"]
    metric_row([("ε upper bound (δ = 1e-5)", r["ε upper bound"]),
                ("Mean F1", f"{r.f1:.3f} ± {r.f1_sd:.3f}"),
                ("Mean FPR", f"{r.false_positive_rate:.3f}"),
                ("All-positive reference F1", f"{ref['f1']:.3f}")])
    chart = df.set_index("sigma")[["f1", "recall", "precision", "false_positive_rate"]]
    st.line_chart(chart, x_label="σ (noise multiplier)", height=300)
    st.dataframe(df[["sigma", "ε upper bound", "runs", "f1", "f1_sd", "recall", "precision",
                     "false_positive_rate", "pr_auc"]], hide_index=True, width="stretch",
                 column_config={c: st.column_config.NumberColumn(format="%.3f")
                                for c in ("f1", "f1_sd", "recall", "precision",
                                          "false_positive_rate", "pr_auc")})
    st.caption(f"Accounting: {d['accounting']}. {d['privacy_note']}")


def view_e5():
    d = ev.robustness()
    df = pd.DataFrame(d["rows"])
    df["Aggregator"] = df["aggregator"].map({"fedavg": "FedAvg", "median": "Coordinate-wise median",
                                             "trimmed_mean": "Trimmed mean"})
    k = st.radio("Corrupted sites (of five)", [0, 1, 2], index=2, horizontal=True)
    cols = st.columns(5)
    for i, col in enumerate(cols):
        col.markdown(f"{'🟥' if i < k else '🟩'} Site {i + 1}<br>"
                     f"<small>{'sign-flipped ×' + str(d['attack_scale']) if i < k else 'honest'}</small>",
                     unsafe_allow_html=True)
    sub = df[df.corrupted_sites == k]
    metric_row([(r.Aggregator, f"{r.f1_mean:.3f}") for _, r in sub.iterrows()])
    st.bar_chart(df.pivot(index="corrupted_sites", columns="Aggregator", values="f1_mean"),
                 stack=False, x_label="Corrupted sites", y_label="Mean test F1", height=300)
    st.dataframe(df[["corrupted_sites", "Aggregator", "runs", "f1_mean", "f1_sd", "f1_worst"]],
                 hide_index=True, width="stretch",
                 column_config={c: st.column_config.NumberColumn(format="%.3f")
                                for c in ("f1_mean", "f1_sd", "f1_worst")})
    st.caption("Client positions illustrate the count only; the study evaluates every combination.")


def view_e6():
    d = ev.joint_heads()
    df = pd.DataFrame([{"Configuration": ev.ARM_LABELS[k], **v} for k, v in d["native"].items()])
    st.markdown("**Native binary metrics (UNSW-NB15, ADFA-LD, SILRAD pooled)**")
    st.bar_chart(df.set_index("Configuration")[["accuracy", "f1"]], stack=False, horizontal=True,
                 height=360)
    st.dataframe(df[["Configuration", "records", "tp", "fp", "fn", "tn", "accuracy", "f1", "fpr"]],
                 hide_index=True, width="stretch",
                 column_config={c: st.column_config.NumberColumn(format="%.4f")
                                for c in ("accuracy", "f1", "fpr")})
    p = d["privacy"]
    st.markdown("**Site-noise simulation settings**")
    st.dataframe(pd.DataFrame([{"Arm": ev.ARM_LABELS[k], "Target ε": v["target_ideal_epsilon"],
                                "δ": v["delta"], "Noise multiplier": v["noise_multiplier"],
                                "Aggregate noise SD": v["gaussian_std_on_aggregate_gradient"],
                                "Rounds": v["rounds"]} for k, v in p["arms"].items()]),
                 hide_index=True, width="stretch")
    st.caption(f"Conditional site-level accounting · clip {p['clip_gradient_l2']} · "
               f"ideal composed ε {p['ideal_composed_epsilon_at_delta_1e_5']:.2f}.")
    with st.expander("Recorded limitations of the noise simulation"):
        for x in p["limitations"]:
            st.markdown(f"- {x}")


def view_e7():
    d = ev.hunting()
    r = d["results"]
    seed = st.selectbox("Cohort", ["All seeds"] + [s["seed"] for s in r["per_seed"]])
    v = r["methods"] if seed == "All seeds" else next(s for s in r["per_seed"] if s["seed"] == seed)
    triggers = r["total_hunt_queries"] if seed == "All seeds" else v["triggers"]
    metric_row([("Automatic hunts", triggers), ("Look-back (sample steps)", d["design"]["lookback_sample_steps"]),
                ("Evidence items per hunt", d["design"]["per_hunt_budget"]),
                ("New alerts created", r["methods"]["specialist"]["additional_detection_alerts_created"])])
    st.graphviz_chart('digraph{rankdir=LR;node[shape=box,style="rounded,filled",fillcolor="#e2e8f0"];'
                      'a[label="Calibrated specialist alert"];b[label="Earlier non-alert observations\\n(prior samples only)"];'
                      'c[label="Rank: recency vs specialist score"];d[label="Top-K evidence\\nto analyst"];'
                      'e[label="Evaluator only:\\nhidden labels",style="dashed"];a->b->c->d;d->e[style=dashed]}')
    rows = pd.DataFrame([{"Method": lab, "Attack-labelled evidence": v[k]["unique_attack_labeled_evidence_events"],
                          "Benign evidence": v[k]["unique_benign_evidence_events"],
                          "Evidence precision": v[k]["unique_evidence_attack_precision"]}
                         for k, lab in (("recency", "Recency baseline"), ("specialist", "Specialist-guided"))])
    st.bar_chart(rows.set_index("Method")[["Attack-labelled evidence", "Benign evidence"]], height=280)
    st.dataframe(rows, hide_index=True, width="stretch",
                 column_config={"Evidence precision": st.column_config.NumberColumn(format="%.4f")})


def view_e8():
    d = ev.adaptation()
    rows = d["rows"]
    choice = st.selectbox("Configuration", range(len(rows)),
                          format_func=lambda i: f"{rows[i]['label']} / {rows[i]['view']} / seed {rows[i]['seed']}")
    r = rows[choice]
    metric_row([("Scored windows", r["windows"]), ("Positive windows", r["positives"]),
                ("Frozen F1 / FPR", f"{r['frozen']['f1']:.3f} / {pct(r['frozen']['fpr'], 1)}"),
                ("Adaptive F1 / FPR", f"{r['adaptive']['f1']:.4f} / {pct(r['adaptive']['fpr'], 1)}")])
    table = pd.DataFrame([{"Policy": name, **{k: r[key][k] for k in ("tp", "fp", "fn", "tn", "precision",
                                                                    "recall", "f1", "fpr")}}
                          for name, key in (("Frozen", "frozen"), ("Adaptive (delayed labels)", "adaptive"),
                                            ("Anchored (post-hoc diagnostic)", "anchored")) if r[key]])
    st.bar_chart(table.set_index("Policy")[["f1", "fpr"]], stack=False, height=280)
    st.dataframe(table, hide_index=True, width="stretch",
                 column_config={c: st.column_config.NumberColumn(format="%.4f")
                                for c in ("precision", "recall", "f1", "fpr")})
    st.markdown("**All six configurations**")
    st.dataframe(pd.DataFrame([{"Label / view / seed": f"{x['label']} / {x['view']} / {x['seed']}",
                                "Frozen F1": x["frozen"]["f1"], "Frozen FPR": x["frozen"]["fpr"],
                                "Adaptive F1": x["adaptive"]["f1"], "Adaptive FPR": x["adaptive"]["fpr"],
                                "Anchored F1": x["anchored"]["f1"] if x["anchored"] else None,
                                "Anchored FPR": x["anchored"]["fpr"] if x["anchored"] else None}
                               for x in rows]), hide_index=True, width="stretch")
    st.caption(f"Label delay {d['delay']} windows · learning rate {d['learning_rate']} · post-hoc anchoring")


def view_e9():
    v = ev.voting()
    st.markdown("**Fixed decision-fusion rules — 200 scripted scenarios**")
    names = {"isolated_lead": "Isolated lead", "any_specialist": "Any specialist",
             "two_of_five": "At least two of five", "majority_three_of_five": "Majority (three of five)"}
    df = pd.DataFrame([{"Rule": names[k], "Alerts": p["alerts"], "Decision changes vs isolated":
                        p["changes_vs_isolated"]} for k, p in v["policies"].items()])
    st.bar_chart(df.set_index("Rule")["Alerts"], height=260)
    st.dataframe(df, hide_index=True, width="stretch")
    st.caption("Alert volume across 200 constructed scenarios.")
    c = ev.cross_site()
    st.markdown("**Five-segment cross-site acceptance fixture**")
    metric_row([("Checks passed", f"{sum(map(bool, c['checks'].values()))}/{len(c['checks'])}"),
                ("Alerts off → on", f"{c['off']['positive_alert_count']} → {c['on']['positive_alert_count']}"),
                ("Context routed", c["on"]["routed_context_count"]),
                ("Corroborated alerts", c["on"]["corroborated_count"])])
    st.dataframe(pd.DataFrame([{"Check": k.replace("_", " "), "Result": "PASS" if ok else "FAIL"}
                               for k, ok in c["checks"].items()]), hide_index=True,
                 width="stretch")


def view_e10():
    arms = ev.association()
    choice = st.selectbox("Detection configuration", list(arms), format_func=lambda k: ev.ARM_LABELS[k])
    t = arms[choice]
    metric_row([("Attack/decoy episodes with an alert", f"{t['attack_episodes_with_alert']}/{t['attack_episodes']}"),
                ("Benign episodes flagged", f"{t['benign_episodes_with_alert']}/{t['benign_episodes']}"),
                ("Alerts preserved", f"{t['alerts_after']}/{t['alerts']}"),
                ("Constructed-episode accuracy", pct(t["constructed_episode_accuracy"]))])
    links = pd.DataFrame([{"Rule": "Basic (time + token)", "Correct": t["baseline_correct"],
                           "Incorrect": t["baseline_incorrect"], "Precision": t["baseline_precision"]},
                          {"Rule": "Ambiguity-aware", "Correct": t["strict_correct"],
                           "Incorrect": t["strict_incorrect"], "Precision": t["strict_precision"]}])
    st.bar_chart(links.set_index("Rule")[["Correct", "Incorrect"]], height=260)
    st.dataframe(links, hide_index=True, width="stretch",
                 column_config={"Precision": st.column_config.NumberColumn(format="%.4f")})
    st.markdown("**All nine configurations on the same 350 episodes**")
    st.dataframe(pd.DataFrame([{"Configuration": ev.ARM_LABELS[k], "Alerts": x["alerts"],
                                "Attack coverage": f"{x['attack_episodes_with_alert']}/{x['attack_episodes']}",
                                "Basic precision": pct(x["baseline_precision"]),
                                "Strict precision": pct(x["strict_precision"]),
                                "Strict correct / incorrect": f"{x['strict_correct']}/{x['strict_incorrect']}"}
                               for k, x in arms.items()]), hide_index=True, width="stretch")
    st.caption("Each configuration keeps its own alerts. Zero alerts gives undefined precision.")


def view_e11():
    o = ev.optc()
    metric_row([("Specialist-view rows", f"{o['full_total_views']:,}"),
                ("Compatible original predictions", o["frozen_original_predictions"])])
    st.dataframe(pd.DataFrame([{"View": k, "Full build": o["full_view_rows"][k],
                                "Selected-date subset": o["subset_view_rows"][k]}
                               for k in o["full_view_rows"]]), hide_index=True, width="stretch")


VIEWS = {"E1": view_e1, "E2": view_e2, "E3": view_e3, "E4": view_e4, "E5": view_e5, "E6": view_e6,
         "E7": view_e7, "E8": view_e8, "E9": view_e9, "E10": view_e10, "E11": view_e11}


def thesis_only(key):
    item = ev.THESIS_ONLY[key]
    badges(("warn", ev.THESIS_ONLY_CLASS), ("ref", item["thesis_ref"]))
    st.caption(item["note"])
    st.dataframe(pd.DataFrame(item["rows"]), hide_index=True, width="stretch")


# ------------------------------------------------------------------ pages

def evidence_label(value):
    return (value.replace(ev.REPOSITORY, "Verified experimental results")
            .replace(ev.TRANSCRIBED, "Reported summary")
            .replace(ev.SOFTWARE + " on frozen synthetic scores", "Controlled simulation (fixed synthetic scores)")
            .replace(ev.SOFTWARE, "Software validation"))


def experiment_page(e):
    st.title(f"{e.key} · {e.title}")
    st.caption(f"{', '.join(e.rqs)} · {e.thesis_ref}")
    tabs = st.tabs(["Results", "Methodology", "Findings and limitations", "Evidence sources"])
    with tabs[1]:
        for rq in e.rqs:
            st.markdown(f"**{rq}.** {RQS[rq]}")
        st.markdown(f"**Experiment question.** {e.question}")
        st.markdown("**Design**")
        st.markdown("\n".join(f"- {x}" for x in e.design))
        st.markdown("**Measures**")
        st.markdown("\n".join(f"- {x}" for x in e.measures))
    with tabs[0]:
        VIEWS[e.key]()
    with tabs[2]:
        st.markdown("**Findings**")
        st.markdown("\n".join(f"- {x}" for x in e.findings()))
        st.markdown(f"**How to read this result.** {e.reading}")
        lims = e.limitations + e.file_limitations()
        if lims:
            st.markdown("**Limitations and threats to validity**")
            st.markdown("\n".join(f"- {x}" for x in lims))
    with tabs[3]:
        st.caption(evidence_label(e.evidence_class))
        digests = ev.expected_digests()
        st.dataframe(pd.DataFrame([{"Evidence file": f"evaluation/{f}", "SHA-256 (verified)": digests[f]}
                                   for f in e.files]), hide_index=True, width="stretch")
        st.caption("SHA-256 integrity checks verify the bundled files, not independent replication.")


def overview():
    st.title("MA-IDS")
    st.caption("Five specialists · compatible federated learning · incident coordination")
    st.markdown(f"> {CENTRAL_QUESTION}")
    n = ev.native_execution()
    integrity = ev.integrity_report()
    metric_row([("Specialist agents", len(ev.SPEC)), ("Research questions", len(RQS)),
                ("Experiments presented", len(EXPERIMENTS)),
                ("Evidence files verified", f"{sum(r['verified'] for r in integrity)}/{len(integrity)}"),
                ("Native decisions", f"{n['decisions']:,}")])
    left, right = st.columns([1.15, 1])
    with left:
        st.subheader("Architecture")
        st.graphviz_chart(
            'digraph{rankdir=TB;node[shape=box,style="rounded,filled",fillcolor="#e2e8f0",fontname="Helvetica"];'
            'seg[label="Five network segments (local telemetry stays local)"];'
            'spec[label="Five specialists with native input contracts\\nabstain on incompatible input"];'
            'fl[label="Federated Coordinator\\ncompatible models or heads only"];'
            'kc[label="Knowledge and Incident Coordinators\\ntyped context under permissions"];'
            'out[label="Preserved alerts + incident links\\n+ alert-triggered evidence retrieval"];'
            'seg->spec;spec->fl[label="updates"];fl->spec[label="aggregate"];spec->kc[label="alerts"];kc->out}')
    with right:
        st.subheader("Specialists")
        st.dataframe(pd.DataFrame([{"Agent": ev.AGENTS[a], "Telemetry": s[1], "Dataset": s[0],
                                    "Algorithm": s[2], "Input features": s[3]} for a, s in ev.SPEC.items()]),
                     hide_index=True, width="stretch")
        st.caption("Architecture specification (thesis Table 4.1).")
    st.subheader("Experiment map")
    st.dataframe(pd.DataFrame([{"ID": e.key, "Experiment": e.title, "RQ": ", ".join(e.rqs),
                                "Thesis": e.thesis_ref, "Evidence type": evidence_label(e.evidence_class)}
                               for e in EXPERIMENTS]), hide_index=True, width="stretch")
    with st.expander("Evidence types and evaluation scope"):
        evidence_legend()


def evidence_legend():
    st.markdown(
        f"- **{evidence_label(ev.REPOSITORY)}** — machine-generated report bundled here; values recomputed from per-run records where available.\n"
        f"- **{evidence_label(ev.TRANSCRIBED)}** — numerical summary of recorded run output; not raw exports.\n"
        f"- **{evidence_label(ev.SOFTWARE)}** — tests that the software behaves as designed; not detection accuracy.\n"
        f"- **{ev.THESIS_ONLY_CLASS}** — shown separately on *Additional evaluations*.\n"
        "- Several test sets were inspected during development, so benchmark comparisons are exploratory.")




# Thesis Table 5.2 (answers) and Table 5.3 (hypothesis verdicts), restated.
ANSWERS = {
    "RQ1": ("H1 — RL vs non-RL detection: Not established (descriptive support on SILRAD only)",
            ["E1", "E2", "E3", "E11"],
            "All five specialists execute on source-native inputs (Table 4.1). Some source-specific "
            "gains appear in Tables 4.2–4.3. A general advantage over centralised or conventional "
            "models remains unestablished."),
    "RQ2": ("No prespecified hypothesis; first-alert comparison not established (§4.5.2)", ["E7"],
            "The first-alert comparison with a conventional signature detector could not be "
            "established. In the synthetic replay, specialist-guided ranking underperformed recency "
            "(Tables 4.8–4.9). Token-guided retrieval matched recency in the constructed episodes (§4.8.6)."),
    "RQ3": ("H2 — Descriptive non-private parity; formal H2 not established",
            ["E3", "E4", "E5", "E6"],
            "Matched central and non-private federated heads achieved identical native binary and "
            "constructed episode accuracy (0.00 pp gap). The three-percentage-point reference "
            "is descriptive, not an equivalence test. In one conditional noise draw, ε = 8 was "
            "within ±3 pp of central native accuracy; ε = 1 and 3 were outside. "
            "Privacy accounting remains conditional; robustness concerns the separate "
            "compatible Traffic Monitor experiment."),
    "RQ4": ("H3 — Adaptive vs frozen policy: Not supported in the AIT-LDS pilot", ["E8"],
            "F1 declined and alerts saturated in the six exploratory delayed-label comparisons "
            "(Table 4.12). Table 4.13 reports separate results from the sequential simulators."),
    "RQ5": ("H4 — Collaboration vs isolation: Not established", ["E9", "E10"],
            "Association precision improved across all eight link-producing arms while retaining each arm’s "
            "alerts. In the original frozen RL comparison, fewer correct links were retained and detection "
            "coverage was unchanged (Table 4.16). The AIT-LDS gains concern a separate "
            "fusion experiment (Table 4.14). A detection or timing advantage on independently "
            "verified incidents remains open."),
}


def answers_page():
    st.title("Research findings")
    st.markdown(f"> {CENTRAL_QUESTION}")
    st.caption("Thesis Tables 5.2–5.3 · exploratory findings")
    by_key = {e.key: e for e in EXPERIMENTS}
    for rq, (verdict, keys, summary) in ANSWERS.items():
        with st.container(border=True):
            badges(("rq", rq), ("cls", verdict))
            st.markdown(f"**{RQS[rq]}**")
            st.write(summary)
            with st.expander("Supporting findings from this repository"):
                for k in keys:
                    st.markdown(f"**{k} · {by_key[k].title}**")
                    st.markdown("\n".join(f"- {x}" for x in by_key[k].findings()))


def not_here_page():
    st.title("Additional evaluations")
    st.write("Historical thesis results — source reports not bundled.")
    for key, title in (("lanl_shared", "LANL shared scenario (RQ1, RQ3)"),
                       ("sequential", "Sequential defence simulators (RQ4)"),
                       ("non_rl_comparator", "Non-RL comparator of the paired evaluation (RQ1)")):
        st.subheader(title)
        thesis_only(key)


# ------------------------------------------------------------------ live console

NAMES = ev.AGENTS
ADAPTERS = dict(zip(NAMES, ["Flow preprocessing", "User-activity features", "System-call n-grams",
                            "File-event features", "Authentication graph"]))
STEPS = ["Ready", "Receive records", "Input contracts", "Specialist decisions", "Knowledge coordination",
         "Results"]


@st.cache_data
def load_archive(directory):
    root = Path(directory)
    batches = []
    hashes = ev.load("final_v16/end_to_end_report.json")["archive_hashes"]
    for seed in range(42, 47):
        for filename in (f"seed_{seed}_report.json", f"seed_{seed}_scenarios.json"):
            if ev.sha256(root / filename) != hashes[filename]:
                raise ValueError(f"Archive digest mismatch: {filename}")
        report = ev.json.loads((root / f"seed_{seed}_report.json").read_text())
        cases = ev.json.loads((root / f"seed_{seed}_scenarios.json").read_text())
        if report.get("mode") != "verified_original_frozen_native_scores_validation_recalibrated" or report.get("seed") != seed:
            raise ValueError("Original native-score report required")
        if len(cases) != 70 or any(not c["incident_id"].startswith(f"sim_{seed}_") for c in cases):
            raise ValueError("Unexpected scenario archive")
        if evaluate(cases)["totals"] != report["totals"]:
            raise ValueError("Saved decisions do not reproduce archived totals")
        batches.append(cases)
    metrics = [compare([r for c in b for r in c["records"]], windows=(300,))[0] for b in batches]
    signature = (sum(m["positive_specialist_alerts_before"] for m in metrics),
                 sum(m["baseline"]["correct"] for m in metrics), sum(m["baseline"]["incorrect"] for m in metrics),
                 sum(m["ambiguity_aware"]["correct"] for m in metrics),
                 sum(m["ambiguity_aware"]["incorrect"] for m in metrics))
    t = ev.association()["original_frozen_RL"]
    if signature != (t["alerts"], t["baseline_correct"], t["baseline_incorrect"], t["strict_correct"],
                     t["strict_incorrect"]):
        raise ValueError("Archive does not match the final reported study")
    return batches


@st.cache_data
def scripted_batches(seeds, repeats):
    pools, _ = scripted_pools()
    return [construct_cases(pools, s, repeats) for s in seeds]


def console():
    st.title("Live demonstration")
    st.caption("Specialist decisions, context routing and incident association")
    st.info("Illustrative simulation: predefined example decisions; coordination rules run live. "
            "Verified research results remain on the experiment pages.")
    labels = {
        "full_five": "Full five-agent collaboration",
        "partial_two": "Two-agent collaboration",
        "partial_three": "Three-agent collaboration",
        "missing_stage": "Incomplete incident evidence",
        "delayed": "Delayed security evidence",
        "mixed": "Association improvement (mixed evidence)",
        "decoy": "Ambiguous incident association",
        "benign": "Normal activity",
    }
    descriptions = {
        "full_five": "All five specialists receive suspicious example observations.",
        "partial_two": "Only Traffic Monitor and Lateral Movement receive evidence; other agents abstain.",
        "partial_three": "Behaviour, Privilege and File specialists receive evidence; other agents abstain.",
        "missing_stage": "One stage is missing; the system must not invent evidence.",
        "delayed": "Related observations are separated by more than the 300-second linking window.",
        "mixed": "Five related specialist alerts plus one unrelated lateral movement alert sharing the same token. Compare retained and withheld links.",
        "decoy": "Two lateral movement alerts compete for the same traffic alert. One belongs to a different incident.",
        "benign": "Normal example observations do not generate alerts.",
    }
    kind = st.selectbox("Choose a demonstration", list(labels), format_func=labels.get)
    st.caption(descriptions[kind])
    batch = scripted_batches((42,), 1)[0]
    if kind == "mixed":
        # Include every original stage and the separate competing lateral alert.
        selected = [dict(c, records=[dict(r, decision=1) for r in c["records"]])
                    for c in batch if c["kind"] in ("full_five", "decoy")]
    elif kind == "decoy":
        # Include the original incident and the competing decoy.
        selected = [dict(c, records=[dict(r, decision=1) for r in c["records"]
                                    if r["agent"] in ("traffic_monitor", "lateral_movement")])
                    for c in batch if c["kind"] in ("full_five", "decoy")]
    else:
        selected = [dict(c, records=[dict(r, decision=int(kind != "benign")) for r in c["records"]])
                    for c in batch if c["kind"] == kind]
    if not selected:
        st.info("No example available.")
        return
    records = [r for c in selected for r in c["records"]]
    state_key = ("illustrative-v3", kind)
    if st.session_state.get("console_key") != state_key:
        st.session_state.update(console_key=state_key, step=0, running=False)
    b1, b2, b3 = st.columns(3)
    if b1.button("Run" if st.session_state.step in (0, 5) else "Resume", disabled=st.session_state.running,
                 width="stretch"):
        if st.session_state.step == 5:
            st.session_state.step = 0
        st.session_state.running = True
    if b2.button("Next step", disabled=st.session_state.running or st.session_state.step >= 5,
                 width="stretch"):
        st.session_state.step += 1
    if b3.button("Reset", width="stretch"):
        st.session_state.update(step=0, running=False)
    step = st.session_state.step
    st.progress(step / 5, text=STEPS[step])
    st.subheader("Segments and specialists")
    for agent in NAMES:
        site, dataset, _ = DEPLOYMENTS[agent]
        rows = [r for r in records if r["agent"] == agent]
        with st.container(border=True):
            cols = st.columns([1.1, 1.1, 1.4, 1.7, 1.3])
            cols[0].write(site.replace("segment_", "").title())
            cols[1].write(dataset)
            cols[2].write(ADAPTERS[agent])
            cols[3].write(f"{NAMES[agent]} · {ev.SPEC[agent][2]}")
            if not rows:
                cols[4].caption("No records → abstains")
            elif step == 0:
                cols[4].caption("Waiting")
            elif step == 1:
                cols[4].write(f"{len(rows)} record(s)")
            elif step == 2:
                cols[4].write("Example input compatible")
            else:
                cols[4].write(f"{sum(r['decision'] for r in rows)} alert(s)")
    if step >= 4:
        report = evaluate(selected)
        routes = report["routes"]
        accepted, withheld = link_pairs(records, ambiguity_aware=True)
        basic, _ = link_pairs(records, ambiguity_aware=False)
        counts = Counter((r["source_agent"], r["recipient_agent"]) for r in routes)
        inputs = Counter(r["agent"] for r in records)
        alerts = Counter(r["agent"] for r in records if r["decision"] == 1)
        st.subheader("Knowledge coordination")
        graph = ['digraph{rankdir=LR;node[shape=box,style="rounded,filled",fontname="Helvetica"];']
        for agent in NAMES:
            fill = "#bae6fd" if inputs[agent] else "#e5e7eb"
            label = f"{inputs[agent]} records / {alerts[agent]} alerts" if inputs[agent] else "no data"
            graph.append(f'{agent}[label="{NAMES[agent]}\\n{label}",fillcolor="{fill}"];')
        for src, dst in EDGES:
            n = counts[src, dst]
            graph.append(f'{src}->{dst}[label="{n}",color="#15803d",penwidth=2.5];' if n
                         else f'{src}->{dst}[style=dashed,color="#9ca3af"];')
        graph.append("}")
        st.graphviz_chart("".join(graph))
        st.caption("Green: context routed on an authorised edge. Dashed: authorised but unused.")
        metric_row([("Context messages", len(routes)), ("Basic links", len(basic)),
                    ("Ambiguity-aware links", len(accepted)), ("Withheld as ambiguous", len(withheld))])
    if step >= 5:
        st.subheader("Results")
        t = report["totals"]
        metric_row([("Alerts without coordination", t["positive_specialist_alerts_off"]),
                    ("Alerts with coordination", t["positive_specialist_alerts_on"]),
                    ("Alerts with supporting context", t["corroborated_alerts_on"])])
        if t["all_original_positive_alerts_preserved"]:
            st.success("All original alerts preserved. Only context and relationships are evaluated.")
        m = compare(records, windows=(300,))[0]
        before = m["baseline"]["precision"]
        after = m["ambiguity_aware"]["precision"]
        if before is not None and after is not None and after > before:
            st.subheader("Association precision improvement")
            metric_row([("Basic precision", pct(before)), ("Ambiguity-aware precision", pct(after)),
                        ("Improvement (percentage points)", f"+{100 * (after-before):.2f}"),
                        ("Original alerts retained", f"{m['positive_specialist_alerts_after']}/{m['positive_specialist_alerts_before']}")])
        st.dataframe(pd.DataFrame([{"Rule": "Basic", "Correct": m["baseline"]["correct"],
                                    "Incorrect": m["baseline"]["incorrect"], "Precision": pct(m["baseline"]["precision"])},
                                   {"Rule": "Ambiguity-aware", "Correct": m["ambiguity_aware"]["correct"],
                                    "Incorrect": m["ambiguity_aware"]["incorrect"],
                                    "Precision": pct(m["ambiguity_aware"]["precision"])}]),
                     hide_index=True, width="stretch")
        st.caption("Illustrative link counts, not measured detector performance. Correctness uses predefined incident membership.")
        st.write("**Alert-by-alert association decisions**")
        lookup = {r["event_id"]: (f"A{i+1} · {NAMES[r['agent']]}", r)
                  for i, r in enumerate(records)}
        details = []
        for left, right in sorted(basic):
            la, lr = lookup[left]
            ra, rr = lookup[right]
            details.append({"Alert 1": la, "Alert 2": ra,
                            "Example truth": "Same incident" if lr["incident_id"] == rr["incident_id"] else "Different incidents",
                            "Basic rule": "Linked",
                            "Ambiguity-aware": "Withheld" if (left, right) in withheld else "Linked"})
        if details:
            st.dataframe(pd.DataFrame(details), hide_index=True, width="stretch")
        else:
            st.info("No eligible alert pairs in this example.")
        if withheld:
            st.warning(f"{len(withheld)} uncertain associations withheld, including "
                       f"{m['abstained_correct']} correct and {m['abstained_incorrect']} incorrect links. "
                       "All original alerts remain available.")
        elif basic:
            st.info("No competing candidates: both rules retain the same eligible links.")
        if not accepted:
            st.caption("No accepted links means association precision is undefined, not 100%.")
    if st.session_state.running:
        if step >= 5:
            st.session_state.running = False
            st.rerun()
        time.sleep(1.2)
        st.session_state.step += 1
        st.rerun()



try:
    if page == "Overview":
        overview()
    elif page in EXPERIMENT_PAGES:
        experiment_page(EXPERIMENT_PAGES[page])
    elif page == "Research findings":
        answers_page()
    elif page == "Live demonstration":
        console()
    else:
        not_here_page()
except ev.EvidenceError as exc:
    st.error(f"Evidence check failed, so no results are shown: {exc}")
