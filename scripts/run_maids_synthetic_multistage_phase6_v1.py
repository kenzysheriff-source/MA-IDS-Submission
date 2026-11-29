#!/usr/bin/env python3
"""Construct synthetic MA-IDS multi-stage incidents using frozen original
DQN/PPO/SAC/DQN/GAT-A3C source-native SCORES, not scripted decisions.

Every source score, split and checkpoint is checked against the original
five-agent score manifest. Thresholds are computed using the original source's
VALIDATION split only, with an explicitly configured control alert budget.

The frozen neural policies are not run here: this is a verified native-score
replay plus synthetic cross-dataset scenario composition. Synthetic incident
membership and timestamps do not reflect real common historical attacks.

Run from the directory containing original MA-IDS results and source files:
 python /path/to/worktree/scripts/run_maids_synthetic_multistage_phase6_v1.py \
   --root . --seeds 42 43 44 45 46 \
   --repeats 10 --output results/synthetic_multistage_native_v1
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

SCRIPT_ROOT = Path(__file__).resolve().parents[1]
if str(SCRIPT_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPT_ROOT))

from ma_ids.experiments.synthetic_multistage_e2e_v1 import (
    ORDER, construct_cases, evaluate,
)
from scripts.run_maids_five_original_multifeature_fl_pu_v1 import (
    source_records, choose_cutoff, sha,
)

DEFAULT_CENTRAL = Path(
    "results/maids_integrated/central_question_end_to_end_v1/LATEST_REPORT.json"
)


def _rooted(root: Path, path: Path) -> Path:
    return path if path.is_absolute() else root / path


def _read_json(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"Required native-source evidence missing: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def source_pools(root: Path, central_report: Path, validation_budget: float):
    """Read verified original native scores; choose a validation-only cutoff.

    This implementation does NOT use the archived Phase6 replay module,
    because that optional legacy module is not present in the current main
    branch. No model decision is fabricated or chosen using test labels.
    """
    if not 0 < validation_budget <= 0.05:
        raise ValueError("validation_control_budget_must_be_in_(0,0.05]")
    central = _read_json(central_report)
    export = central.get("frozen_native_split_score_export", {})
    ref = export.get("source_report_path")
    if not isinstance(ref, str) or not ref:
        raise ValueError("missing_native_source_report_reference")
    source_path = _rooted(root, Path(ref))
    if not source_path.is_file():
        raise FileNotFoundError(
            f"Missing original frozen checkpoint-native source report: {source_path}"
        )
    expected = export.get("sha256")
    if expected and sha(source_path) != expected:
        raise ValueError("central_report_source_manifest_hash_mismatch")
    manifest = _read_json(source_path)
    if manifest.get("schema") != "maids_five_frozen_native_score_export_v1":
        raise ValueError("wrong_original_five_native_score_manifest")
    if set(manifest.get("segments", {})) != set(ORDER):
        raise ValueError("not_exactly_five_original_specialists")

    # The original source_records() independently SHA-verifies each of the
    # three split files, checkpoint, encoder manifest and inference report,
    # and rejects source-group leakage between train, validation and test.
    splits = source_records(manifest)
    pools, provenance = {}, {}
    for agent in ORDER:
        mode = "PU" if agent in ("behavior_analyst", "lateral_movement") else "BINARY"
        validation = splits[agent]["validation"]
        test = splits[agent]["test"]
        values = [row["native_score"] for row in validation]
        labels = [row["label"] for row in validation]
        cutoff, status = choose_cutoff(
            values, labels, mode, validation_budget=validation_budget
        )
        pool = []
        for row in test:
            value = row["native_score"]
            if type(value) not in (float, int) or not math.isfinite(value):
                raise ValueError(f"invalid_native_score:{agent}")
            # Compare the SAME original frozen model score to the cutoff
            # chosen without any test-score or test-label optimization.
            decision = int(float(value) > cutoff)
            label = row["label"]
            if mode == "PU" and label not in (None, 1):
                raise ValueError(f"PU_label_misinterpreted:{agent}")
            if mode == "BINARY" and (type(label) is not int or label not in (0, 1)):
                raise ValueError(f"invalid_binary_label:{agent}")
            pool.append({
                "source_event_id": row["source_event_id"],
                "source_label": label,
                "decision": decision,
            })
        if not any(item["source_label"] == 1 for item in pool):
            raise ValueError(f"no_confirmed_positive_source_records:{agent}")
        pools[agent] = pool
        checkpoint = manifest["segments"][agent]["checkpoint"]
        provenance[agent] = {
            "source": "frozen_original_native_score_export",
            "dataset": manifest["segments"][agent].get("dataset"),
            "model_checkpoint_sha256": checkpoint["sha256"],
            "native_score_file_sha256":
                manifest["segments"][agent]["raw_score_files"]["test"]["sha256"],
            "source_report_sha256": sha(source_path),
            "validation_cutoff": "NO_ALERT" if math.isinf(cutoff) else float(cutoff),
            "validation_cutoff_method": "source_native_validation_only",
            "validation_control_budget": validation_budget,
            "validation_cutoff_status": status,
            "heldout_test_rows": len(pool),
            "model_forward_pass_in_this_run": False,
            "feature_vector_digest_available_here": False,
            "source_test_cohort_previously_inspected": True,
            "model_decisions_used_for_scenario_selection": False,
        }
    return pools, provenance


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path.cwd())
    ap.add_argument("--central-report", type=Path, default=DEFAULT_CENTRAL)
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44, 45, 46])
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--validation-control-budget", type=float, default=0.01)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    if args.repeats < 1 or len(set(args.seeds)) != len(args.seeds):
        ap.error("repeats must be positive; seed numbers must be distinct")
    root = args.root.expanduser().resolve()
    original_cwd = Path.cwd()
    if original_cwd.resolve() != root:
        # The legacy source_records() resolves manifest paths relative to
        # the working directory. Require the caller to run in --root instead
        # of changing process-global CWD invisibly.
        raise ValueError("run_from_root_directory_matching_--root")
    pools, provenance = source_pools(
        root, _rooted(root, args.central_report), args.validation_control_budget
    )
    dest = _rooted(root, args.output)
    if dest.exists():
        raise FileExistsError(f"Refusing to overwrite scientific evidence: {dest}")
    dest.mkdir(parents=True)
    reports = []
    for seed in args.seeds:
        cases = construct_cases(pools, seed, args.repeats)
        result = evaluate(cases)
        result.update({
            "mode": "verified_original_frozen_native_scores_validation_recalibrated",
            "seed": seed,
            "repeats": args.repeats,
            "source_provenance": provenance,
        })
        report_file = dest / f"seed_{seed}_report.json"
        report_file.write_text(
            json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        (dest / f"seed_{seed}_scenarios.json").write_text(
            json.dumps(cases, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        reports.append({
            "seed": seed, "report": str(report_file), "totals": result["totals"]
        })
    summary = {
        "schema": "maids_synthetic_multistage_from_original_native_scores_v2",
        "mode": "verified_frozen_native_scores",
        "validation_control_budget": args.validation_control_budget,
        "seed_reports": reports,
        "limitations": [
            "Original independent public datasets have no shared observed incident.",
            "Constructed incident identities/times are synthetic.",
            "Neural models were executed in original native-export pipelines, not here.",
            "Thresholds reselected from original validation scores, not test data.",
            "Repeat seeds vary scenario composition, not RL checkpoint training.",
            "Cross-source token association may link separate artificial incidents.",
            "Native-source test cohorts were previously inspected.",
        ],
    }
    (dest / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
