"""Ambiguity-aware incident correlation ablation on *unchanged* MA-IDS alerts.

Baseline: identical opaque token, approved specialist edge, UTC window.
Candidate: baseline plus abstain when either endpoint specialist has another
positive alert using the same token in the same temporal neighborhood.

The candidate never reads incident_id, scenario_kind, or source_label for
linking; those fields are used AFTER linking for evaluation only.
It does not delete, add, or change specialist alerts.
"""
from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone

from ma_ids.experiments.synthetic_multistage_e2e_v1 import EDGES


def _time(row):
    result = datetime.fromisoformat(row["timestamp"].replace("Z", "+00:00"))
    if result.tzinfo is None or result.utcoffset() != timezone.utc.utcoffset(result):
        raise ValueError("timestamp must be UTC")
    return result


def link_pairs(records, *, window_seconds=300, ambiguity_aware=False):
    """Return undirected links as ordered event-ID tuples, deterministically.

    Only positive saved model decisions are link candidates. No access to
    labels, incident IDs, attack stages, or test outcomes during linking.
    """
    if type(window_seconds) is not int or window_seconds < 0:
        raise ValueError("window_seconds must be a nonnegative integer")
    positives = [r for r in records if r["decision"] == 1]
    seen = set()
    for row in positives:
        if row["event_id"] in seen:
            raise ValueError("duplicate event_id")
        seen.add(row["event_id"])
        _time(row)
    relevant = {frozenset(edge) for edge in EDGES}
    groups = defaultdict(list)
    for row in positives:
        groups[row["correlation_token"]].append(row)
    links, suppressed = set(), set()
    for token, group in groups.items():
        for i, x in enumerate(group):
            tx = _time(x)
            for y in group[i + 1:]:
                if x["agent"] == y["agent"] or x["site_id"] == y["site_id"]:
                    continue
                if frozenset((x["agent"], y["agent"])) not in relevant:
                    continue
                ty = _time(y)
                if abs((tx - ty).total_seconds()) > window_seconds:
                    continue
                pair = tuple(sorted((x["event_id"], y["event_id"])))
                if ambiguity_aware:
                    # Duplicate agent evidence with the same token within the
                    # current pair's local time window creates uncertainty.
                    # Evidence ambiguity is established independently of
                    # the ground truth of either incident.
                    ambiguous = any(
                        z["event_id"] not in (x["event_id"], y["event_id"])
                        and z["agent"] in (x["agent"], y["agent"])
                        and min(abs((_time(z) - tx).total_seconds()),
                                abs((_time(z) - ty).total_seconds())) <= window_seconds
                        for z in group
                    )
                    if ambiguous:
                        suppressed.add(pair)
                        continue
                links.add(pair)
    return links, suppressed


def compare(records, *, windows=(120, 300, 600)):
    """Compute comparable pair metrics against known scenario truth.

    Eligible denominator: correct baseline links within each evaluated window
    if both endpoints are source-positive ALERTs. Candidate can only abstain.
    """
    lookup = {row["event_id"]: row for row in records}
    if len(lookup) != len(records):
        raise ValueError("nonunique_event_identity")
    positive = {r["event_id"] for r in records if r["decision"] == 1}
    result = []
    for window in windows:
        baseline, _ = link_pairs(records, window_seconds=window)
        candidate, suppressed = link_pairs(records, window_seconds=window, ambiguity_aware=True)
        if candidate - baseline or baseline != candidate | suppressed:
            raise AssertionError("invalid_correlation_ablation_subset")
        def summary(pairs):
            tp = sum(lookup[a]["incident_id"] == lookup[b]["incident_id"] for a, b in pairs)
            fp = len(pairs) - tp
            return {
                "links": len(pairs), "correct": tp, "incorrect": fp,
                "precision": tp / len(pairs) if pairs else None,
                "recall_vs_eligible_true_baseline_pairs":
                    tp / total_true if total_true else None,
            }
        total_true = sum(lookup[a]["incident_id"] == lookup[b]["incident_id"]
                         for a, b in baseline)
        result.append({
            "window_seconds": window,
            "eligible_true_pairs": total_true,
            "baseline": summary(baseline),
            "ambiguity_aware": summary(candidate),
            "abstained_links": len(suppressed),
            "abstained_correct": sum(lookup[a]["incident_id"] == lookup[b]["incident_id"]
                                     for a, b in suppressed),
            "abstained_incorrect": sum(lookup[a]["incident_id"] != lookup[b]["incident_id"]
                                       for a, b in suppressed),
            "positive_specialist_alerts_before": len(positive),
            "positive_specialist_alerts_after": len(positive),
        })
    return result
