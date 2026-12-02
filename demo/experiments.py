"""Experiment catalogue for the MA-IDS demonstration and experiment guide.

Each entry describes one thesis experiment: the research question it serves,
its design, its measures and how its result should be read. The ``findings``
functions compute every number from ``demo/evidence.py``; no result value is
written into this file. Text that is not computed (design, measures,
limitations) restates the thesis method, not an outcome.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import evidence as ev

RQS = {  # wording of thesis Section 1.2
    "RQ1": "Detection performance. Does a multi-agent RL-based IDS improve detection accuracy and "
           "false-positive rate relative to conventional and centralised single-model baselines on "
           "standard datasets?",
    "RQ2": "Early threat hunting. Can the agents detect stages of a multi-stage attack, such as lateral "
           "movement or privilege escalation, before a conventional signature- or threshold-based "
           "alert, and can their alerts usefully direct a search for earlier evidence of the same attack?",
    "RQ3": "Federated learning and privacy. Can privacy-aware federated learning reach detection "
           "performance comparable to centralised training without sharing raw data, and how robust "
           "is it to corrupted client updates?",
    "RQ4": "Adaptation. Do RL agents improve their detection policies under changing conditions "
           "without manual retraining?",
    "RQ5": "Collaboration. Does sharing information between agents improve the speed and accuracy of "
           "detecting distributed attacks, compared with agents that decide in isolation?",
}
CENTRAL_QUESTION = (
    "Can a network of specialised, communicating AI agents, trained using reinforcement "
    "learning on their respective network segments and coordinated through federated "
    "learning, detect advanced multi-stage cyberattacks with greater accuracy, lower "
    "false-positive rates and faster response times than current centralised IDS solutions, "
    "while preserving data privacy?")


def pct(x, digits=2):
    return "undefined" if x is None else f"{100 * x:.{digits}f}%"


@dataclass
class Experiment:
    key: str
    title: str
    rqs: tuple
    thesis_ref: str
    evidence_class: str
    files: tuple
    question: str
    design: list
    measures: list
    reading: str
    findings: Callable[[], list]
    limitations: list = field(default_factory=list)
    file_limitations: Callable[[], list] = lambda: []


# ----------------------------------------------------------------- findings

def _f_native():
    n = ev.native_execution()
    counts = ", ".join(f"{ev.AGENTS[a]} {c}" for a, c in n["alert_counts"].items())
    rows = {(r["agent"], r["arm"]): r for r in ev.source_native_arms()}
    rl = lambda a: rows[(a, "original_frozen_RL")]
    out = [
        f"All {len(n['alert_counts'])} frozen specialists executed on their own data: "
        f"{n['records_per_model']} records each, {n['decisions']:,} decisions and "
        f"{n['alerts']} alerts ({counts}). This is execution evidence, not accuracy.",
        f"UNSW-NB15: original DQN F1 {rl('traffic_monitor')['f1']:.3f} at FPR "
        f"{pct(rl('traffic_monitor')['fpr'], 1)}; isolated head "
        f"{rows[('traffic_monitor', 'isolated_two_feature_head')]['f1']:.3f}; FedAvg head "
        f"{rows[('traffic_monitor', 'federated_two_feature_head')]['f1']:.3f}.",
        f"ADFA-LD: original SAC F1 {rl('privilege_escalation')['f1']:.3f}; isolated head "
        f"{rows[('privilege_escalation', 'isolated_two_feature_head')]['f1']:.3f}; FedAvg head "
        f"{rows[('privilege_escalation', 'federated_two_feature_head')]['f1']:.3f}.",
        f"SILRAD: original DQN F1 {rl('file_integrity')['f1']:.3f}; isolated head "
        f"{rows[('file_integrity', 'isolated_two_feature_head')]['f1']:.3f}; FedAvg head "
        f"{rows[('file_integrity', 'federated_two_feature_head')]['f1']:.3f}.",
        "CERT known-positive coverage: " + "; ".join(
            f"{ev.ARM_LABELS[arm]} "
            f"{rows[('behavior_analyst', arm)]['known_detected']}/"
            f"{rows[('behavior_analyst', arm)]['known_positives']}"
            for arm in ("original_frozen_RL", "isolated_two_feature_head",
                        "federated_two_feature_head", "centralized_joint_head")
        ) + ".",
        "LANL known-positive coverage: " + "; ".join(
            f"{ev.ARM_LABELS[arm]} "
            f"{rows[('lateral_movement', arm)]['known_detected']}/"
            f"{rows[('lateral_movement', arm)]['known_positives']}"
            for arm in ("original_frozen_RL", "isolated_two_feature_head",
                        "federated_two_feature_head", "centralized_joint_head")
        ) + ".",
    ]
    return out


def _f_retrained():
    rows = ev.retrained_pairs()
    out = []
    for name, (agent, left, right) in ev.SPECIALIST_PAIRS.items():
        a = next(r for r in rows if r["file"] == name and r["variant"] == left)
        b = next(r for r in rows if r["file"] == name and r["variant"] == right)
        if a["f1"] is not None:
            label = right[0].lower() + right[1:]
            out.append(f"{ev.AGENTS[agent]} ({label}): F1 {a['f1']:.3f} → {b['f1']:.3f}, "
                       f"recall {a['recall']:.3f} → {b['recall']:.3f}, FPR {a['fpr']:.3f} → "
                       f"{b['fpr']:.3f} on {a['events']:,} identical test events.")
        else:
            label = right[0].lower() + right[1:]
            out.append(f"{ev.AGENTS[agent]} ({label}): known positives {a['tp']}/"
                       f"{a['tp'] + a['fn']} → {b['tp']}/{b['tp'] + b['fn']}; unlabelled alert "
                       f"fraction {pct(a['unlabelled_alert_fraction'])} → "
                       f"{pct(b['unlabelled_alert_fraction'])}.")
    return out


def _f_central():
    d = ev.central_vs_federated()
    m = {r["metric"]: r for r in d["rows"]}
    return [
        f"Centralised DNN F1 {m['f1']['central_mean']:.3f} ± {m['f1']['central_sd']:.3f} vs "
        f"federated DQN {m['f1']['federated_mean']:.3f} ± {m['f1']['federated_sd']:.3f} "
        f"({len(d['seeds'])} seeds, {d['test_rows']:,} official test flows).",
        f"False-positive rate {pct(m['false_positive_rate']['central_mean'], 1)} centralised vs "
        f"{pct(m['false_positive_rate']['federated_mean'], 1)} federated; recall "
        f"{pct(m['recall']['central_mean'], 1)} vs {pct(m['recall']['federated_mean'], 1)}.",
        "The two systems differ in architecture, objective, threshold policy and compute "
        "budget (recorded in the report), so the gap is not the causal cost of federation.",
    ]


def _f_noise():
    rows = ev.noise_sweep()["rows"]
    base = rows[0]
    parts = [f"σ = {r['sigma']:g} (ε ≤ {r['epsilon']:.2f}): F1 {r['f1']:.3f} ± {r['f1_sd']:.3f}"
             for r in rows[1:]]
    lower = all(r["f1"] < base["f1"] for r in rows[1:])
    ref = ev.noise_sweep()["all_positive_reference"]
    return [f"No noise: F1 {base['f1']:.3f} ± {base['f1_sd']:.3f}. All-positive reference on the "
            f"same {ref['n']:,} flows: F1 {ref['f1']:.3f}, FPR 1.000.",
            "; ".join(parts) + ".",
            ("Every tested nonzero noise setting lowered mean F1" if lower else
             "Not every noise setting lowered mean F1") + ", and the change is not monotonic "
            "in σ; seed-to-seed variability rose sharply."]


def _f_robust():
    rows = {(r["corrupted_sites"], r["aggregator"]): r for r in ev.robustness()["rows"]}
    out = []
    for k in (0, 1, 2):
        out.append(f"{k} corrupted site(s): FedAvg {rows[(k, 'fedavg')]['f1_mean']:.3f}, "
                   f"median {rows[(k, 'median')]['f1_mean']:.3f}, trimmed mean "
                   f"{rows[(k, 'trimmed_mean')]['f1_mean']:.3f} mean F1 "
                   f"({rows[(k, 'fedavg')]['runs']} runs each).")
    out.append(f"Worst run with two corrupted sites: FedAvg {rows[(2, 'fedavg')]['f1_worst']:.3f}, "
               f"median {rows[(2, 'median')]['f1_worst']:.3f}.")
    return out


def _f_joint():
    d = ev.joint_heads()
    n = d["native"]
    out = [f"{ev.ARM_LABELS[k]}: native binary accuracy {pct(n[k]['accuracy'])}, F1 "
           f"{n[k]['f1']:.3f}, FPR {pct(n[k]['fpr'])}" for k in
           ("original_frozen_RL", "isolated_two_feature_head", "federated_two_feature_head",
            "centralized_joint_head", "isolated_matched_updates_head", "personalized_fedavg_head")]
    out.append("Central joint and non-private FedAvg heads produced identical confusion counts "
               f"({n['centralized_joint_head']['tp']} TP, {n['centralized_joint_head']['fp']} FP) "
               "in this one-step weighted configuration; this is observed agreement, not formal "
               "equivalence.")
    a = ev.association()
    c, f = a["centralized_joint_head"], a["federated_two_feature_head"]
    out.append(f"Matched central and FedAvg constructed-episode accuracy: "
               f"{pct(c['constructed_episode_accuracy'])} and {pct(f['constructed_episode_accuracy'])}; "
               f"native binary accuracy gap: "
               f"{100 * (n['federated_two_feature_head']['accuracy'] - n['centralized_joint_head']['accuracy']):+.2f} pp. "
               "The three-percentage-point reference is descriptive, not a formal equivalence test.")
    for k in ("federated_site_noise_eps1", "federated_site_noise_eps3", "federated_site_noise_eps8"):
        out.append(f"{ev.ARM_LABELS[k]}: accuracy {pct(n[k]['accuracy'])}, F1 {n[k]['f1']:.3f} "
                   f"(aggregate noise SD "
                   f"{d['privacy']['arms'][k]['gaussian_std_on_aggregate_gradient']:.2f}).")
    out.append(f"Ideal composed ε under hypothetical composition of the three noisy heads at δ = 1e-5: "
               f"{d['privacy']['ideal_composed_epsilon_at_delta_1e_5']:.2f} (conditional "
               "accounting only; one noise draw per setting; no private release demonstrated).")
    out.append(f"The ε = 1 configuration produced {a['federated_site_noise_eps1']['alerts']} alerts; "
               "its native binary accuracy reflects the negative-class prevalence, not effective detection.")
    return out


def _f_hunt():
    r = ev.hunting()["results"]
    rec, spe = r["methods"]["recency"], r["methods"]["specialist"]
    return [
        f"{r['total_hunt_queries']} alerts each triggered a hunt automatically; "
        f"{r['historical_candidate_rows_examined']:,} historical candidates were examined, all "
        f"{r['hunting_on_alerts_preserved']} triggering alerts were preserved and "
        f"{spe['additional_detection_alerts_created']} new alerts were created.",
        f"Recency retrieved {rec['unique_attack_labeled_evidence_events']} distinct attack-labelled "
        f"observations (evidence precision {pct(rec['unique_evidence_attack_precision'])}, "
        f"discovery recall {pct(rec['discovery_recall_over_queried_eligible_attack_events'])}).",
        f"Specialist ranking retrieved {spe['unique_attack_labeled_evidence_events']} "
        f"(precision {pct(spe['unique_evidence_attack_precision'])}, recall "
        f"{pct(spe['discovery_recall_over_queried_eligible_attack_events'])}): the hypothesis "
        "that specialist scores rank evidence better than recency is not supported.",
        "Workflow autonomy (alert → search → ranked evidence, no analyst query) is demonstrated; "
        "a retrieval advantage and earlier-than-signature detection are not.",
    ]


def _f_adapt():
    d = ev.adaptation()
    fz = [r["frozen"] for r in d["rows"]]
    ad = [r["adaptive"] for r in d["rows"]]
    return [
        f"Frozen policies: F1 {min(x['f1'] for x in fz):.3f}–{max(x['f1'] for x in fz):.3f}, "
        f"FPR {pct(min(x['fpr'] for x in fz))}–{pct(max(x['fpr'] for x in fz))}.",
        f"Adaptive policies (label delay {d['delay']} windows): F1 "
        f"{min(x['f1'] for x in ad):.4f}–{max(x['f1'] for x in ad):.4f}, FPR "
        f"{pct(min(x['fpr'] for x in ad), 1)}–{pct(max(x['fpr'] for x in ad), 1)}.",
        f"Adaptive F1 was lower than frozen F1 in "
        f"{sum(a['f1'] < f['f1'] for a, f in zip(ad, fz))} of {len(fz)} configurations.",
        "Post-hoc anchoring reduced the alarm saturation but was designed after these outcomes "
        "were seen, so it is diagnostic only.",
    ]


def _f_voting():
    v = ev.voting()
    p = v["policies"]
    return [f"Isolated lead {p['isolated_lead']['alerts']}, any specialist "
            f"{p['any_specialist']['alerts']}, two of five {p['two_of_five']['alerts']}, majority "
            f"(three of five) {p['majority_three_of_five']['alerts']} alerts over "
            f"{v['scenarios']} scripted scenarios.",
            "Strict consensus silenced every alert because the specialists alert at very "
            "different rates; these are alert counts, not detection accuracy."]


def _f_cross():
    c = ev.cross_site()
    ok = sum(bool(v) for v in c["checks"].values())
    return [f"{ok} of {len(c['checks'])} recorded acceptance checks passed (overall: "
            f"{'PASS' if c['passed'] else 'FAIL'}).",
            f"Positive alerts {c['off']['positive_alert_count']} without and "
            f"{c['on']['positive_alert_count']} with collaboration; "
            f"{c['on']['routed_context_count']} context messages routed; "
            f"{c['on']['corroborated_count']} alerts gained corroboration metadata."]


def _f_assoc():
    arms = ev.association()
    t = arms["original_frozen_RL"]
    return [
        f"{t['episodes']} constructed episodes ({t['attack_episodes']} attack/decoy, "
        f"{t['benign_episodes']} benign) with fixed specialist decisions: {t['alerts']} alerts, "
        f"{t['alerts_after']} preserved.",
        f"Basic linking: {t['baseline_correct']} correct, {t['baseline_incorrect']} incorrect "
        f"(precision {pct(t['baseline_precision'])}).",
        f"Ambiguity-aware linking: {t['strict_correct']} correct, {t['strict_incorrect']} incorrect "
        f"(precision {pct(t['strict_precision'])}); {t['withheld_incorrect']} incorrect and "
        f"{t['withheld_correct']} correct links withheld.",
        f"Detection coverage unchanged: {t['attack_episodes_with_alert']}/{t['attack_episodes']} "
        f"attack or decoy episodes and {t['benign_episodes_with_alert']}/{t['benign_episodes']} "
        "benign episodes contain an alert in both modes.",
        f"Across all {len(arms)} configurations, association precision improved in "
        f"{sum(x['strict_precision'] is not None and x['baseline_precision'] is not None and x['strict_precision'] > x['baseline_precision'] for x in arms.values())} "
        "link-producing configurations. Each retains its own alerts; different heads may raise different alerts. "
        "The zero-alert configuration has undefined link precision.",
    ]


def _f_optc():
    o = ev.optc()
    return [f"{o['full_total_views']:,} specialist-view rows were built from OpTC "
            f"({o['full_dataset_dates']}).",
            f"Compatible original-checkpoint predictions: {o['frozen_original_predictions']}. "
            f"Reason recorded: {o['zero_predictions_reason']}",
            "This is a completed data-contract check, not a failed detection result."]


# ----------------------------------------------------------------- catalogue

EXPERIMENTS = [
    Experiment(
        "E1", "Source-native specialist evaluation", ("RQ1",), "Thesis Tables 4.1–4.2",
        ev.REPOSITORY + " (V16 recomputation); execution counts: " + ev.TRANSCRIBED,
        ("final_v16/end_to_end_report.json", "coordination/closure_002/REPORTED_SUMMARY.json"),
        "Do RL specialists, evaluated on their own telemetry, detect better than compatible "
        "isolated, federated and centralised detector heads?",
        ["Five frozen checkpoints (DQN, PPO, SAC, DQN, GAT + actor-critic), each on its own dataset.",
         "Paired cohorts: 5,000 test units per source, 1,340 for ADFA-LD; same events for every arm.",
         "Thresholds selected on validation at ≤ 1% false-positive rate or alert budget, then frozen.",
         "Arms: original RL policy, isolated two-feature head, FedAvg head, central joint head."],
        ["Binary sources (UNSW-NB15, ADFA-LD, SILRAD): F1, precision, recall, FPR.",
         "Positive-unlabelled sources (CERT, LANL): coverage of known positives; unlabelled "
         "alert fraction is not an FPR."],
        "A higher F1 with a higher FPR is a trade-off, not unqualified superiority. PU coverage cannot "
        "be converted into precision or specificity.",
        _f_native,
        ["Test sets were inspected during development: comparisons are exploratory.",
         "Execution counts come from a reported summary (closure 002), not raw exports.",
         "Datasets are distinct; no record is a view of the same incident."]),
    Experiment(
        "E2", "Original vs retrained checkpoints and lateral-movement ablations", ("RQ1",),
        "Thesis Table 4.4", ev.REPOSITORY,
        tuple(f"specialists/{n}" for n in ev.SPECIALIST_PAIRS),
        "Does validation-selected retraining, or removing GAT or temporal features, change "
        "a specialist's operating point on identical test events?",
        ["Same test events scored by two checkpoints of the same specialist.",
         "Retrained checkpoints selected on validation only.",
         "Lateral Movement ablations remove the GAT embedding or temporal features."],
        ["TP, FP, FN, TN, recall, FPR, F1 on binary sources; known-positive coverage on LANL."],
        "On ADFA-LD and SILRAD, retraining raised recall at the cost of more false alerts; the "
        "Traffic Monitor change was small. No variant changed LANL known-positive coverage.",
        _f_retrained,
        ["Historical test outcomes were already viewed; not prospective confirmation."],
        lambda: sorted({l for r in ev.retrained_pairs() for l in r["limitations"]})),
    Experiment(
        "E3", "Centralised DNN vs federated DQN on UNSW-NB15", ("RQ1", "RQ3"), "Thesis Table 4.5",
        ev.REPOSITORY, ("federation/unsw_centralized_dnn_report.json", "federation/unsw_dp_sweep.json"),
        "On the official UNSW-NB15 holdout, how does a five-client federated DQN compare with a "
        "pooled centralised neural network?",
        ["Official external test split, 82,332 flows; seeds 42–46 for both systems.",
         "Centralised: 192 → 128 → 128 → 1 DNN, threshold maximising Youden's J on validation.",
         "Federated: five clients, FedAvg over compatible DQN replicas, greedy decision rule."],
        ["F1, recall, false-positive rate, PR-AUC; mean ± sample SD over seeds."],
        "This compares configured systems. Architecture, objective and threshold policy "
        "differ, so the F1 gap cannot be attributed to federation alone.",
        _f_central, [], lambda: ev.central_vs_federated()["limitations"]),
    Experiment(
        "E4", "Update-noise privacy sweep", ("RQ3",), "Thesis Table 4.10", ev.REPOSITORY,
        ("federation/unsw_dp_sweep.json",),
        "What utility does the federated Traffic Monitor lose when clipped updates are noised?",
        ["Noise multipliers σ ∈ {0, 0.5, 1, 1.5, 2, 11}, five seeds each, clip norm 1.0.",
         "Five clients, 5 rounds of 2,000 local steps; simulated SecAgg+ (5 shares, threshold 3).",
         "Site-level Rényi-DP accounting under replacement adjacency, δ = 1e-5."],
        ["Test F1, recall, precision, FPR and PR-AUC per σ; ε upper bound per setting."],
        "ε is a conditional site-level bound under stated assumptions, not a system-wide or "
        "record-level guarantee. Compare each row with the all-positive reference, which "
        "alerts on every flow.",
        _f_noise,
        ["Exact aggregation weights and effective aggregate noise could not be re-verified from "
         "the saved record; ε values are conditional."]),
    Experiment(
        "E5", "Robust aggregation under sign-flip corruption", ("RQ3",), "Thesis Table 4.11",
        ev.REPOSITORY, ("federation/robustness/report.json",),
        "Does a robust aggregator preserve detection when some client updates are corrupted?",
        ["Five real clipped client deltas from the UNSW DQN; one aggregation round.",
         "0, 1 or 2 corrupted sites flip and scale their update (×3); every site combination.",
         "Aggregators: FedAvg, coordinate-wise median, trimmed mean (β = 1)."],
        ["Test F1 mean, SD and worst run per condition."],
        "The coordinate-wise median was the only rule that stayed near its clean F1 with two "
        "corrupted sites in this one-round setting.",
        _f_robust, [], lambda: ev.robustness()["limitations"]),
    Experiment(
        "E6", "Matched central, federated and site-noise detector heads (V16)", ("RQ3", "RQ5"),
        "docs/FINAL_V16_EVIDENCE.md", ev.REPOSITORY, ("final_v16/end_to_end_report.json",),
        "With all five roles contributing, does a federated head match a central head trained "
        "on the same inputs, and what does site-level noise cost?",
        ["Frozen specialist scores plus Isolation Forest scores → two source-relative rank features.",
         "Shared head: two weights and a bias; 80 rounds; clip 2; fixed public weights.",
         "Noise arms target ideal ε = 1, 3, 8 (δ = 1e-5), one noise draw each.",
         "All arms scored on the same 11,340 binary-labelled records and the same 350 episodes."],
        ["Native binary accuracy, F1 and FPR (UNSW, ADFA-LD, SILRAD pooled).",
         "Constructed-episode accuracy and link counts (see E10)."],
        "Matching outputs here reflect this one-step weighted configuration. Noise arms are "
        "single realisations, so no utility inference is drawn from them.",
        _f_joint, [], lambda: ev.joint_heads()["privacy"]["limitations"]),
    Experiment(
        "E7", "Alert-triggered retrospective threat hunting", ("RQ2",), "Thesis Tables 4.8–4.9",
        ev.SOFTWARE + " on frozen synthetic scores", ("coordination/offline_hunting_report.json",),
        "When a specialist alerts, can the system automatically retrieve relevant earlier "
        "evidence, and does specialist ranking beat simple recency?",
        ["5,500 events over five seeds; every calibrated specialist alert triggers a hunt.",
         "Each hunt looks back 10 sample steps and returns 3 earlier non-alert events.",
         "Recency baseline: most recent events. Specialist: ranked by score minus role threshold.",
         "Labels are hidden from the hunt and used only by the evaluator."],
        ["Distinct attack-labelled evidence retrieved, evidence precision, discovery recall, "
         "alerts preserved and alerts created."],
        "This defines 'autonomous threat hunting' at workflow level: an alert starts and "
        "completes a search with no analyst query. It says nothing about earlier-than-"
        "signature detection, which needs a matched signature IDS.",
        _f_hunt, [], lambda: ev.hunting()["limitations"]),
    Experiment(
        "E8", "Delayed-label adaptation (AIT-LDS)", ("RQ4",), "Thesis Table 4.12",
        ev.REPOSITORY + " (exploratory)",
        ("adaptation/ait_lds_prequential_summary.json", "adaptation/ait_lds_counterfactual.json"),
        "Does continuing to update a DQN as delayed labels arrive improve detection over the "
        "frozen policy?",
        ["Six configurations: two label definitions (timing, similarity) × three AIT-LDS views "
         "(auth access, HTTP activity, auth privilege), seeds 42–44.",
         "Chronological prequential scoring; labels revealed after a fixed delay.",
         "Adaptive arm: one-step TD update per revealed label (learning rate 1e-4).",
         "Post-hoc anchored rule re-scored the same predictions (diagnostic)."],
        ["Precision, recall, F1 and FPR for frozen, adaptive and anchored policies."],
        "Adaptation is judged against the frozen policy on the same windows; positives are "
        "very rare, so F1 rests on a handful of events.",
        _f_adapt, [], lambda: ["Recorded as not established: "
                                + "; ".join(x.lower() for x in ev.adaptation()["unestablished"]) + "."]),
    Experiment(
        "E9", "Decision-fusion voting rules and cross-site acceptance test", ("RQ5",),
        "Thesis Table 4.15 and Section 4.8.5", ev.TRANSCRIBED + " and " + ev.SOFTWARE,
        ("coordination/closure_002/REPORTED_SUMMARY.json", "coordination/cross_site_demo.json"),
        "What do fixed fusion rules do to alert volume, and does cross-site context routing "
        "preserve every original decision?",
        ["200 scripted scenarios, each assigned saved native decisions from the five specialists.",
         "Rules: isolated lead, any specialist, two of five, majority (three of five).",
         "Separate five-segment fixture with authorised and forbidden routes."],
        ["Alert counts and decision changes per rule; pass/fail of each acceptance check."],
        "Scripted labels are not native ground truth, so no F1, FPR or latency is computed.",
        lambda: _f_voting() + _f_cross(),
        ["The 200-scenario labels are scripted and not linked to the original model inputs."],
        lambda: ["Claims excluded by the fixture itself: "
                 + ", ".join(x.replace("_", " ") for x in ev.cross_site()["excluded_claims"]) + "."]),
    Experiment(
        "E10", "Ambiguity-aware incident association (350 episodes)", ("RQ5",),
        "Thesis Table 4.16 and Section 4.8.6", ev.REPOSITORY + " (frozen scores, constructed episodes)",
        ("final_v16/end_to_end_report.json",),
        "Can the coordinator link alerts from different specialists into incidents more "
        "precisely without suppressing any alert?",
        ["350 episodes over five seeds: full, partial, missing-stage, delayed, decoy and benign.",
         "Source-native frozen decisions; incident membership and timing are constructed.",
         "Basic rule: same token, authorised pair, 300-second window.",
         "Ambiguity-aware rule: withhold a link if another alert from either specialist shares "
         "the token within the window."],
        ["Correct and incorrect links, link precision, withheld links, alerts preserved, "
         "episodes with an alert."],
        "This measures link quality, not detection: both rules see exactly the same alerts.",
        _f_assoc,
        ["Episode membership is constructed and source records are reused across seeds.",
         "Whether stricter links save analyst time on real incidents is untested."]),
    Experiment(
        "E11", "DARPA OpTC input-compatibility gate", ("RQ1", "RQ5"), "Thesis Table 4.17",
        ev.TRANSCRIBED, ("coordination/closure_002/REPORTED_SUMMARY.json",),
        "Can an external dataset feed the original checkpoints without breaking their input "
        "contracts?",
        ["OpTC host data turned into five specialist-like views.",
         "Each view checked for semantic, not just dimensional, compatibility with the saved encoders."],
        ["Rows per view; number of compatible original-checkpoint predictions."],
        "Rejecting incompatible input is the intended behaviour of the routing gate.",
        _f_optc, ["Counts come from a reported summary (closure 002)."]),
]
