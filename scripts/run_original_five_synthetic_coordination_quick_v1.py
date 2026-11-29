#!/usr/bin/env python3
"""Quick synthetic-coordination DEMONSTRATION using actual original frozen RL decisions.

This is a software/integration stress test, NOT five-model same-incident
detection validation. Samples come from DIFFERENT original source datasets.
Synthetic incident IDs are artificial groupings, NOT evidence of a campaign.
No ground-truth labels or F1/FPR are invented. No model is retrained.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

AGENTS = ("traffic_monitor", "behavior_analyst", "privilege_escalation",
          "file_integrity", "lateral_movement")
EXPECTED = {
    "traffic_monitor": ("unsw_nb15_official", "frozen_UNSW_DQN"),
    "behavior_analyst": ("cert_r4_2", "frozen_CERT_PPO_50000"),
    "privilege_escalation": ("adfa_ld", "frozen_ADFA_SAC"),
    "file_integrity": ("silrad", "frozen_SILRAD_DQN"),
    "lateral_movement": ("lanl_agent5_v1", "frozen_LANL_GAT_actor_critic_v3"),
}


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_native(root):
    summary_path = root / "summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError(f"Missing native run summary: {summary_path}")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if summary.get("all_five_on_same_incident") is not False:
        raise ValueError("Native summary must explicitly declare no verified shared incident")
    if summary.get("successful_agents") != 5:
        raise ValueError("All five original specialists must have scored successfully")
    decisions = {}
    checksums = {"summary": digest(summary_path)}
    for agent in AGENTS:
        manifest = summary["agents"].get(agent, {})
        dataset, identity = EXPECTED[agent]
        if manifest.get("status") != "scored" or manifest.get("model") != identity:
            raise ValueError(f"{agent}: original frozen checkpoint identity not confirmed")
        path = root / f"{agent}.jsonl"
        if not path.is_file():
            raise FileNotFoundError(path)
        seen = set()
        rows = []
        with path.open(encoding="utf-8") as stream:
            for number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                row = json.loads(line)
                if row.get("agent") != agent or row.get("dataset_id") != dataset:
                    raise ValueError(f"{agent}:{number}: incorrect dataset/agent provenance")
                if row.get("ground_truth_used_in_inference") is not False:
                    raise ValueError(f"{agent}:{number}: ground truth may have entered inference")
                if row.get("verified_event_alignment") is not False:
                    raise ValueError(f"{agent}:{number}: unexpected verified event alignment")
                if type(row.get("decision")) is not int or row["decision"] not in (0, 1):
                    raise ValueError(f"{agent}:{number}: decision must be binary")
                event_id = row.get("event_id")
                if not event_id or event_id in seen:
                    raise ValueError(f"{agent}:{number}: invalid/duplicate native event ID")
                seen.add(event_id)
                rows.append({"event_id": event_id, "dataset_id": dataset,
                             "decision": row["decision"], "model": row.get("model")})
        if not rows:
            raise ValueError(f"{agent}: no frozen native decisions")
        if len(rows) != manifest.get("predictions"):
            raise ValueError(f"{agent}: exported prediction count mismatch")
        if sum(x["decision"] for x in rows) != manifest.get("alerts"):
            raise ValueError(f"{agent}: exported alert count mismatch")
        decisions[agent] = rows
        checksums[agent] = digest(path)
    return decisions, checksums


def pool_rates(decisions):
    """Alert fraction of each agent's pool of frozen native decisions."""
    return {a: sum(r["decision"] for r in rows) / len(rows) for a, rows in decisions.items()}


def at_least_k_probability(rates, k):
    """P(at least k of the agents alert) if votes are drawn independently
    (Poisson-binomial). Under this script's resampling, every fusion count is
    fully determined by these marginal rates, up to sampling noise."""
    dist = [1.0]
    for p in rates:
        nxt = [0.0] * (len(dist) + 1)
        for j, q in enumerate(dist):
            nxt[j] += q * (1 - p)
            nxt[j + 1] += q * p
        dist = nxt
    return float(sum(dist[max(int(k), 0):]))


def native_sampling(root):
    """Record-selection mode of the native run; legacy runs did not record it."""
    summary = json.loads((Path(root) / "summary.json").read_text(encoding="utf-8"))
    mode = summary.get("sampling", "head_legacy_unrecorded")
    warning = None
    if mode != "random":
        warning = ("Native decisions are a first-N slice of each test partition, not a "
                   "representative sample; per-agent alert rates (e.g. zero alerts) may "
                   "reflect the slice, not the checkpoint. Re-run the native scorer with "
                   "--sampling random before interpreting agent alert rates.")
    return {"mode": mode, "sample_seed": summary.get("sample_seed"),
            "max_records_per_agent": summary.get("max_records_per_agent"), "warning": warning}


def simulate(decisions, count, seed, lead, threshold=None):
    """Mix *real frozen decisions* into artificial cases, without invented truth."""
    if threshold is None:
        threshold = len(AGENTS) // 2 + 1        # simple majority of the agents
    if not 1 <= threshold <= len(AGENTS):
        raise ValueError(f"threshold must be in 1..{len(AGENTS)}")
    rng = random.Random(seed)
    results = []
    for idx in range(count):
        votes = {}
        sources = {}
        for agent in AGENTS:
            row = rng.choice(decisions[agent])
            votes[agent] = row["decision"]
            sources[agent] = {"original_event_id": row["event_id"],
                              "original_dataset": row["dataset_id"]}
        isolated = votes[lead]
        collaborative = int(sum(votes.values()) >= threshold)
        results.append({"synthetic_case_id": f"SYNTHETIC-{idx+1:05d}",
                        "synthetic_pairing_only": True,
                        "verified_shared_incident": False,
                        "votes": votes, "source_references": sources,
                        "isolated": isolated, "collaborative": collaborative,
                        "decision_changed": isolated != collaborative})
    return results


def summarize(rows, decisions=None, threshold=None, lead=None):
    n = len(rows)
    changed = sum(r["decision_changed"] for r in rows)
    expected = None
    if decisions is not None:
        rates = pool_rates(decisions)
        expected = {"pool_alert_rates": rates,
                    "pool_sizes": {a: len(v) for a, v in decisions.items()},
                    "collaboration_on_alerts_if_independent":
                        n * at_least_k_probability(list(rates.values()), threshold),
                    "collaboration_off_alerts_if_independent": n * rates[lead]}
    return {
        "expected_under_independent_resampling": expected,
        "synthetic_scenarios": n,
        "collaboration_on_alerts": sum(r["collaborative"] for r in rows),
        "collaboration_off_alerts": sum(r["isolated"] for r in rows),
        "on_off_decision_changes": changed,
        "on_off_change_fraction": changed / n,
        "labelled_positives": None, "f1": None, "fpr": None,
        "latency_ms": None,
        "reason_metrics_unavailable": (
            "Synthetic pairing is not independently labelled same-incident truth. "
            "The actual checkpoints scored DIFFERENT source-native datasets; "
            "no valid accuracy/F1/FPR or coordination-latency conclusions follow.")
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-dir", type=Path,
                        help="Existing successful five-original source-native inference folder")
    parser.add_argument("--run-native", action="store_true",
                        help="Invoke unchanged native scorer to generate actual frozen predictions")
    parser.add_argument("--max-records", type=int, default=50,
                        help="Source-native predictions per agent when running checkpoints")
    parser.add_argument("--scenarios", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lead-agent", choices=AGENTS, default="traffic_monitor")
    parser.add_argument("--vote-threshold", type=int, default=len(AGENTS) // 2 + 1,
                        help="ON alerts when at least this many agents vote alert (default: majority)")
    parser.add_argument("--sampling", choices=("random", "head"), default="random",
                        help="Native record selection when --run-native (default random)")
    parser.add_argument("--sample-seed", type=int, default=42)
    parser.add_argument("--output", type=Path,
                        default=Path("results/maids_integrated/original_five_synthetic_coordination_quick_v1"))
    args = parser.parse_args(argv)
    if args.scenarios < 1 or args.max_records < 1:
        parser.error("--scenarios and --max-records must be positive")
    if args.run_native and args.native_dir:
        parser.error("Choose --run-native or --native-dir, not both")
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {output}")
    if args.run_native:
        native_dir = output / "native_checkpoint_outputs"
        # Native scorer manages its own output and refuses to overwrite.
        subprocess.run([sys.executable, "-m", "scripts.run_ma_ids_all_five_native_v2",
                        "--max-records", str(args.max_records),
                        "--sampling", args.sampling, "--sample-seed", str(args.sample_seed),
                        "--output", str(native_dir)], check=True)
    else:
        native_dir = args.native_dir
        if native_dir is None:
            parser.error("Provide --native-dir or --run-native; never synthesize model decisions")
    try:
        decisions, hashes = read_native(native_dir.resolve())
    except ValueError as exc:
        raise SystemExit(
            f"BLOCKED: {exc}. Check {native_dir / 'summary.json'} for individual agent errors. "
            "If UNSW official splits are not configured, set UNSW_NB15_TRAIN_PATH and "
            "UNSW_NB15_TEST_PATH to the actual files before retrying with a NEW output directory. "
            "Alternatively use --native-dir with the already successful five-agent native run."
        ) from exc
    rows = simulate(decisions, args.scenarios, args.seed, args.lead_agent, args.vote_threshold)
    sampling = native_sampling(native_dir.resolve())
    report = {
        "schema": "maids_original_five_synthetic_coordination_quick_v1",
        "status": "COMPLETE_SYNTHETIC_DECISION_FUSION_STRESS_TEST",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "experiment_type": "Artificial pairing of genuine five frozen source-native model outputs",
        "original_model_training": False,
        "original_five_models_inference": bool(args.run_native),
        "native_outputs_reused_when_not_rerun": not args.run_native,
        "all_five_same_real_incident": False,
        "synthetic_features_fed_to_checkpoints": False,
        "checkpoint_dataset_provenance_sha256": hashes,
        "lead_agent": args.lead_agent,
        "vote_threshold": args.vote_threshold,
        "native_sampling": sampling,
        "seed": args.seed,
        "metrics": summarize(rows, decisions, args.vote_threshold, args.lead_agent),
        "interpretation": (
            "PASS if all original model outputs validate and ON/OFF fused decisions "
            "are reproducible. A zero decision-change count is a valid NULL RESULT. "
            "Neither sign nor size of a change establishes improved detection."),
        "limitations": [
            "Randomly combined observations are from unrelated actual datasets.",
            "No synthetic feature vectors are inferred by frozen checkpoints in this script.",
            "No matched multi-stage incident labels, real timestamps, F1, FPR or lead-time.",
            "This tests fusion logic, not real five-agent collaboration or learned advantage.",
            "For true compatible synthetic inference, each specialist needs a separately validated native semantic feature generator.",
        ],
    }
    output.mkdir(parents=True, exist_ok=args.run_native)
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    with (output / "synthetic_cases.jsonl").open("w", encoding="utf-8") as dest:
        for row in rows:
            dest.write(json.dumps(row, sort_keys=True) + "\n")
    print(json.dumps(report["metrics"], indent=2))
    print("REPORT:", output / "report.json")
    if sampling["warning"]:
        print("WARNING:", sampling["warning"])
    print("SYNTHETIC REPLAY ONLY: no measured F1/FPR or genuine shared-incident benefit.")


if __name__ == "__main__":
    main()
