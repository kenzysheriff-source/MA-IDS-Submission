#!/usr/bin/env python3
"""Offline consistency checks for the curated MA-IDS thesis release.

This validates transcribed totals and manuscript consistency. It does NOT
rerun model inference or verify raw WSL artifacts.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "evaluation/coordination/closure_002/REPORTED_SUMMARY.json"
EVIDENCE = ROOT / "evaluation"


def main() -> None:
    data = json.loads(REPORT.read_text(encoding="utf-8"))
    source = data["source_native"]
    assert source["records_per_model"] * source["models_scored"] == 2500
    assert sum(source["alert_counts"].values()) == source["total_alerts"] == 491
    assert source["cross_dataset_shared_incident_verified"] is False

    final = data["final_four_rule_closure"]
    counts = [final["policies"][name]["alerts"] for name in
              ("isolated_lead", "any_specialist", "two_of_five",
               "majority_three_of_five")]
    assert counts == [149, 156, 31, 0]
    assert final["synthetic_scenarios"] == 200
    assert final["f1"] is None and final["false_positive_rate"] is None
    assert final["reported_status"] == "PASS_SOFTWARE_INTEGRATION_NO_DETECTION_EFFICACY_CLAIM"

    optc = data["optc"]
    assert sum(optc["full_view_rows"].values()) == optc["full_total_views"] == 338159
    assert sum(optc["subset_view_rows"].values()) == optc["subset_total_views"] == 338129
    assert optc["full_total_views"] - optc["subset_total_views"] == 30

    for line in (EVIDENCE / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        expected, report_path = line.split("  ", 1)
        actual = hashlib.sha256((EVIDENCE / report_path).read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"Evidence checksum mismatch: {report_path}")

    print("PASS: recorded closure totals and bundled evidence checksums")


if __name__ == "__main__":
    main()
