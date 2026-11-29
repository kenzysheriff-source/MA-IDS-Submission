"""Deterministic agent-dropout ablation on already verified specialist predictions.

No model training or score invention. Applies every planned agent-availability
mask to the SAME original source-linked predictions and incident definitions.
A missing specialist is an abstention, not a negative vote. Reports coverage,
stability, and changed decisions ONLY; never accuracy without ground truth.
"""
from __future__ import annotations
from itertools import combinations
from ma_ids.integration.availability_aware_collaboration import AGENTS,collaborate

def dropout_ablation(definitions,evidence,*,required_agents=AGENTS,policy="majority",max_dropped=5):
    agents=tuple(required_agents)
    if not agents or len(set(agents))!=len(agents):
        raise ValueError("Duplicate/empty required agents")
    if type(max_dropped) is not int or not 0<=max_dropped<=len(agents):
        raise ValueError("Invalid maximum agent drop count")
    # Validate original evidence and links even before applying masks.
    baseline=collaborate(definitions,evidence,required_agents=agents,policy=policy)
    keys=[(d.site_id,d.incident_id) for d in baseline]
    if len(keys)!=len(set(keys)):
        raise ValueError("Duplicate incident identity")
    scenarios=[]
    for removed_count in range(max_dropped+1):
        for dropped in combinations(agents,removed_count):
            gone=set(dropped)
            retained=[e for e in evidence if e.agent not in gone]
            outcomes=collaborate(definitions,retained,required_agents=agents,policy=policy)
            count=len(outcomes)
            comparable=changed=lost=0
            for original,current in zip(baseline,outcomes):
                if original.decision is not None and current.decision is not None:
                    comparable+=1
                    changed+=int(original.decision!=current.decision)
                elif original.decision is not None and current.decision is None:
                    lost+=1
            scenarios.append({
                "dropped_agents":list(dropped),
                "drop_count":removed_count,
                "incidents":count,
                "mean_evidence_coverage":sum(d.coverage for d in outcomes)/count if count else None,
                "collaborative_incidents":sum(len(d.available_agents)>=2 for d in outcomes),
                "standalone_incidents":sum(len(d.available_agents)==1 for d in outcomes),
                "insufficient_incidents":sum(len(d.available_agents)==0 for d in outcomes),
                "ties":sum(d.status=="tie_review" for d in outcomes),
                "decided_incidents":sum(d.decision is not None for d in outcomes),
                "paired_decided_incidents":comparable,
                "decision_flips_among_paired_decisions":changed,
                "baseline_decisions_lost_to_abstention_or_tie":lost,
                "incident_outcomes":[{
                    "site_id":d.site_id,
                    "incident_id":d.incident_id,
                    "status":d.status,
                    "decision":d.decision,
                    "coverage":d.coverage,
                    "positive_agents":list(d.positive_agents),
                    "abstaining_agents":list(d.abstaining_agents),
                } for d in outcomes],
            })
    return {
        "schema":"maids_original_agents_dropout_policy_ablation_v1",
        "status":"POLICY_STABILITY_ONLY_NO_GROUND_TRUTH",
        "required_agents":list(agents),"policy":policy,
        "number_of_scenarios":len(scenarios),
        "baseline_incidents":len(baseline),
        "baseline_decided_incidents":sum(d.decision is not None for d in baseline),
        "baseline_available_specialist_counts":{str(n):sum(len(d.available_agents)==n for d in baseline)
                                                 for n in range(len(agents)+1)},
        "scenarios":scenarios,
        "ground_truth_scored":False,
        "no_detection_performance_claim":True,
        "limits":[
            "Only source-linked, precomputed specialist decisions are consumed.",
            "No new incident links are discovered, inferred from time or invented.",
            "Agent dropout is an observational masking ablation, not evidence of network failure or communication latency.",
            "Missing specialist evidence abstains; it is never assigned decision zero.",
            "Decision stability is not precision, F1, recall, false-positive rate or causal messaging benefit.",
            "If only one specialist is available, status is standalone, not collaboration.",
        ],
    }
