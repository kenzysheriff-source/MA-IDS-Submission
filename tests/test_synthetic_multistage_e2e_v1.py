"""Synthetic end-to-end MA-IDS experiment acceptance checks.

Run: python -m pytest -q tests/test_synthetic_multistage_e2e_v1.py
These tests verify scenario and coordinator contracts, NOT trained RL accuracy.
"""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from ma_ids.experiments.synthetic_multistage_e2e_v1 import (
    ORDER, construct_cases, evaluate, load_native_exports, run, scripted_pools,
)


class SyntheticMultistageTests(unittest.TestCase):
    def setUp(self):
        self.pools, self.source = scripted_pools()

    def test_reproducible_seed_and_scope(self):
        a = construct_cases(self.pools, 42, 2)
        b = construct_cases(self.pools, 42, 2)
        self.assertEqual(a, b)
        self.assertEqual(len(a), 14)
        self.assertEqual({x["kind"] for x in a}, {
            "full_five", "partial_two", "partial_three",
            "missing_stage", "delayed", "benign", "decoy",
        })
        self.assertEqual(len(a[0]["records"]), 5)
        self.assertEqual(len(a[1]["records"]), 2)
        self.assertEqual(len(a[2]["records"]), 3)
        self.assertEqual(len(a[3]["records"]), 4)
        self.assertEqual(len(a[4]["records"]), 5)
        self.assertEqual(len(a[5]["records"]), 3)

    def test_no_decision_based_selection(self):
        cases = construct_cases(self.pools, 43, 6)
        positives = [r for c in cases if c["kind"] != "benign"
                     for r in c["records"] if r["source_label"] == 1]
        self.assertTrue(any(r["decision"] == 0 for r in positives))
        self.assertTrue(any(r["decision"] == 1 for r in positives))

    def test_two_and_three_agent_partial_cases(self):
        cases = construct_cases(self.pools, 44, 1)
        x = next(c for c in cases if c["kind"] == "partial_two")
        y = next(c for c in cases if c["kind"] == "partial_three")
        self.assertEqual({z["agent"] for z in x["records"]}, {
            "traffic_monitor", "lateral_movement",
        })
        self.assertEqual({z["agent"] for z in y["records"]}, {
            "behavior_analyst", "privilege_escalation", "file_integrity",
        })

    def test_real_coordination_no_suppression_and_decoy_diagnostic(self):
        result = evaluate(construct_cases(self.pools, 42, 2))
        totals = result["totals"]
        self.assertTrue(totals["all_original_positive_alerts_preserved"])
        self.assertEqual(totals["positive_specialist_alerts_off"],
                         totals["positive_specialist_alerts_on"])
        self.assertEqual(totals["unique_specialists"], 5)
        self.assertEqual(totals["cases"], 14)
        self.assertTrue(all(not r["verified_ground_truth"] for r in result["routes"]))
        self.assertEqual(result["truth_scope"],
                         "constructed_synthetic_scenarios_not_observed_real_incidents")

    def test_delayed_and_decoy_cases_are_explicit(self):
        cases = construct_cases(self.pools, 45, 1)
        delayed = next(c for c in cases if c["kind"] == "delayed")
        decoy = next(c for c in cases if c["kind"] == "decoy")
        self.assertEqual(len(delayed["records"]), 5)
        self.assertTrue(decoy["known_token_collision"])
        full = next(c for c in cases if c["kind"] == "full_five")
        self.assertEqual(decoy["records"][0]["correlation_token"],
                         full["records"][0]["correlation_token"])
        self.assertNotEqual(decoy["incident_id"], full["incident_id"])

    def test_runs_repeatably_and_writes_provenance(self):
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td)
            result = run(manifest=None, repeats=1, seeds=[42, 43], output=folder)
            self.assertEqual(len(result["seed_reports"]), 2)
            one = json.loads((folder / "seed_42_report.json").read_text())
            self.assertEqual(one["mode"], "scripted_mock_control")
            self.assertFalse(one["native_inference_in_this_evaluator"])
            self.assertTrue((folder / "seed_42_scenario_manifest.json").exists())
            self.assertTrue((folder / "summary.json").exists())

    def test_reject_invalid_repeat(self):
        with self.assertRaises(ValueError):
            construct_cases(self.pools, 42, 0)


class NativeExportManifestTests(unittest.TestCase):
    def _fixture(self, root: Path):
        manifest = []
        for agent in ORDER:
            cp = root / f"{agent}.ckpt"
            cp.write_bytes(("fictional test checkpoint " + agent).encode())
            name = f"{agent}.jsonl"
            record = {
                "source_event_id": "source_row_1", "source_label": 1, "decision": 0,
                "feature_sha256": hashlib.sha256(agent.encode()).hexdigest(),
            }
            (root / name).write_text(json.dumps(record) + "\n", encoding="utf-8")
            from ma_ids.experiments.synthetic_multistage_e2e_v1 import DEPLOYMENTS
            manifest.append({
                "agent": agent,
                "dataset": DEPLOYMENTS[agent][1],
                "checkpoint_path": cp.name,
                "checkpoint_sha256": hashlib.sha256(cp.read_bytes()).hexdigest(),
                "predictions_file": name,
            })
        location = root / "manifest.json"
        location.write_text(json.dumps(manifest), encoding="utf-8")
        return location, manifest

    def test_native_export_manifest_verifies_bytes(self):
        with tempfile.TemporaryDirectory() as td:
            path, _ = self._fixture(Path(td))
            pools, provenance = load_native_exports(path)
            self.assertEqual(len(pools), 5)
            self.assertTrue(all(v["checkpoint_bytes_verified"] for v in provenance.values()))
            self.assertTrue(all(not v["native_model_executed_within_this_runner"]
                                for v in provenance.values()))

    def test_native_export_manifest_rejects_changed_checkpoint(self):
        with tempfile.TemporaryDirectory() as td:
            path, manifest = self._fixture(Path(td))
            (Path(td) / manifest[0]["checkpoint_path"]).write_bytes(b"tampered")
            with self.assertRaisesRegex(ValueError, "checkpoint_missing_or_hash_mismatch"):
                load_native_exports(path)

    def test_native_export_manifest_rejects_fake_binary_negatives_for_pu(self):
        with tempfile.TemporaryDirectory() as td:
            path, manifest = self._fixture(Path(td))
            target = Path(td) / "behavior_analyst.jsonl"
            bad = {"source_event_id": "row2", "source_label": 1, "decision": True,
                   "feature_sha256": "a" * 64}
            target.write_text(json.dumps(bad) + "\n")
            with self.assertRaisesRegex(ValueError, "invalid_label_or_decision_type"):
                load_native_exports(path)


if __name__ == "__main__":
    unittest.main()
