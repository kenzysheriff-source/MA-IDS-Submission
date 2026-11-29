#!/usr/bin/env python3
"""Summarise original five-agent scenario-stage recognition and threat hunting.

Consumes existing saved native seed reports and does not retrain/reinfer models.
Macro summaries use per-case proportions, with absent detection explicitly
counted in no-first-alert cases. Outputs per-seed and pooled descriptive tables.
"""
from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path


def summarize(directory: Path):
    paths = sorted(directory.glob("seed_*_report.json"))
    if not paths:
        raise FileNotFoundError(f"No native seed reports found: {directory}")
    aggregate = defaultdict(list)
    per_seed = []
    for path in paths:
        report = json.loads(path.read_text(encoding="utf-8"))
        if report.get("mode") != "verified_original_frozen_native_scores_validation_recalibrated":
            raise ValueError(f"Not a saved original-model native score report: {path}")
        cases = report["cases"]
        if not cases:
            raise ValueError("Empty scenarios")
        seed = report["seed"]
        per_seed.append(seed)
        for row in cases:
            aggregate[row["kind"]].append(row)

    by_kind = {}
    for kind, rows in sorted(aggregate.items()):
        stages = sum(r["labelled_positive_stages"] for r in rows)
        detected = sum(r["recognised_labelled_stages"] for r in rows)
        lead = [r["first_alert_after_simulated_onset_s"] for r in rows
                if r["first_alert_after_simulated_onset_s"] is not None]
        positives = sum(r["positive_specialist_alerts_preserved"] for r in rows)
        token_hits = sum(r["token_hunt_true_synthetic_stages_at_budget5"] for r in rows)
        recency_hits = sum(r["recency_true_synthetic_stages_at_budget5"] for r in rows)
        token_false = sum(r["token_hunt_false_links_at_budget5"] for r in rows)
        by_kind[kind] = {
            "scenarios": len(rows),
            "labelled_positive_stage_observations": stages,
            "recognized_labelled_stage_observations": detected,
            "stage_recognition_fraction": detected / stages if stages else None,
            "scenarios_with_first_alert": len(lead),
            "scenarios_without_first_alert": len(rows) - len(lead),
            "median_first_alert_offset_seconds_when_present":
                statistics.median(lead) if lead else None,
            "original_positive_alerts": positives,
            "token_hunt_hits_at_budget5": token_hits,
            "recency_hits_at_budget5": recency_hits,
            "token_hunt_false_links_at_budget5": token_false,
        }
    return {
        "schema": "maids_native_multistage_stage_hunting_summary_v1",
        "source_report_seeds": per_seed,
        "by_scenario_kind": by_kind,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite: {args.output}")
    result = summarize(args.input)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
