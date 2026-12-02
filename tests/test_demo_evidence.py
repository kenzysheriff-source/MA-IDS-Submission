"""The demo shows only digest-verified repository results (no Streamlit import needed)."""
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "demo"), str(ROOT)]

import evidence as ev  # noqa: E402
import experiments as ex  # noqa: E402


def test_every_evidence_file_verifies():
    rows = ev.integrity_report()
    assert rows and all(r["verified"] for r in rows), [r["file"] for r in rows if not r["verified"]]


def test_key_values_match_thesis():
    assert ev.native_execution()["decisions"] == 2500 and ev.native_execution()["alerts"] == 491
    m = {r["metric"]: r for r in ev.central_vs_federated()["rows"]}
    assert round(m["f1"]["central_mean"], 3) == 0.894 and round(m["f1"]["federated_mean"], 3) == 0.828
    rec = ev.hunting()["results"]["methods"]
    assert ev.hunting()["results"]["total_hunt_queries"] == 704
    assert rec["recency"]["unique_attack_labeled_evidence_events"] == 315
    assert rec["specialist"]["unique_attack_labeled_evidence_events"] == 216
    t = ev.association()["original_frozen_RL"]
    assert (t["baseline_correct"], t["baseline_incorrect"], t["strict_correct"], t["strict_incorrect"]) == (120, 44, 85, 9)
    assert [p["alerts"] for p in ev.voting()["policies"].values()] == [149, 156, 31, 0]


def test_every_experiment_renders_findings_from_verified_files():
    for e in ex.EXPERIMENTS:
        assert e.findings(), e.key
        for f in e.files:
            ev.load(f)


def test_tampered_file_is_rejected(tmp_path, monkeypatch):
    copy = tmp_path / "evaluation"
    shutil.copytree(ev.EVAL, copy)
    target = copy / "federation" / "robustness" / "report.json"
    target.write_text(target.read_text().replace("0.7", "0.9", 1))
    monkeypatch.setattr(ev, "EVAL", copy)
    ev.load.cache_clear()
    try:
        with pytest.raises(ev.EvidenceError):
            ev.load("federation/robustness/report.json")
    finally:
        monkeypatch.undo()
        ev.load.cache_clear()


def test_v16_matched_heads_and_pu_coverage():
    rows = {(r["agent"], r["arm"]): r for r in ev.source_native_arms()}
    keys = ("original_frozen_RL", "isolated_two_feature_head",
            "federated_two_feature_head", "centralized_joint_head")
    assert [rows[("behavior_analyst", k)]["known_detected"] for k in keys] == [9, 8, 6, 6]
    assert [rows[("lateral_movement", k)]["known_detected"] for k in keys] == [38] * 4
    assert all("fpr" not in rows[("behavior_analyst", k)] for k in keys)
    d = ev.joint_heads()["native"]
    assert d["centralized_joint_head"] == d["federated_two_feature_head"]
    assert d["federated_site_noise_eps1"]["f1"] == 0
    arms = ev.association()
    assert arms["centralized_joint_head"] == arms["federated_two_feature_head"]
    assert len(arms) == 9
    assert all(t["alerts_after"] == t["alerts"] for t in arms.values())
    assert arms["federated_site_noise_eps1"]["strict_precision"] is None
    assert sum(t["strict_precision"] is not None and t["strict_precision"] > t["baseline_precision"]
               for t in arms.values()) == 8
    assert "FedAvg head 6/157" in " ".join(ex._f_native())
    assert "no private release demonstrated" in " ".join(ex._f_joint())
