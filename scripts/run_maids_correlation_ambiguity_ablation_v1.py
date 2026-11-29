#!/usr/bin/env python3
"""Evaluate ambiguity-aware correlation against exact saved native scenarios.

Does not rerun trained models, change decisions or overwrite source reports.
Reads data-driven seed_*_scenarios.json, compares identical inputs/decisions,
and writes side-by-side results for multiple independently configured windows.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ma_ids.experiments.correlation_ambiguity_ablation_v1 import compare


def run(input_dir: Path, output_dir: Path, windows: tuple[int, ...]):
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite results: {output_dir}")
    paths = sorted(input_dir.glob("seed_*_scenarios.json"))
    if not paths:
        raise FileNotFoundError(f"No saved data-driven seed scenarios: {input_dir}")
    reports = []
    for path in paths:
        cases = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(cases, list) or not cases:
            raise ValueError(f"Invalid scenario manifest: {path}")
        records = [record for case in cases for record in case["records"]]
        result = compare(records, windows=windows)
        seed = path.name.removeprefix("seed_").removesuffix("_scenarios.json")
        reports.append({
            "seed": seed,
            "input_scenario_manifest": str(path),
            "scenario_count": len(cases),
            "window_comparisons": result,
        })
    summary = {
        "schema": "maids_token_ambiguity_correlation_ablation_v1",
        "policy": "Abstain from linking ambiguous same-token same-agent observations",
        "seed_reports": reports,
        "evaluation_note": "Same frozen specialist decisions in all conditions",
    }
    output_dir.mkdir(parents=True)
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--windows", nargs="+", type=int, default=[120, 300, 600])
    args = parser.parse_args()
    if len(set(args.windows)) != len(args.windows) or any(x < 0 for x in args.windows):
        parser.error("Window lengths must be distinct nonnegative integers")
    run(args.input, args.output, tuple(args.windows))


if __name__ == "__main__":
    main()
