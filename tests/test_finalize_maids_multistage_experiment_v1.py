"""Final experiment evidence audit tests (small invented fixtures only).

Run: python -m unittest tests.test_finalize_maids_multistage_experiment_v1 -v
"""
import json
import tempfile
import unittest
from pathlib import Path

from scripts.finalize_maids_multistage_experiment_v1 import summarize, markdown_summary


def stage(agent, event, label, decision):
    return {"agent": agent, "event_id": event, "source_label": label,
            "decision": decision}


class FinalMultistageTests(unittest.TestCase):
    def fixture(self, root, *, damage=False):
        raw = root / "native"
        raw.mkdir()
        cases = [
            {"kind": "benign", "incident_id": "benign1",
             "records": [stage("traffic_monitor", "t1", 0, 1),
                         stage("file_integrity", "f1", 0, 0)]},
            {"kind": "full_five", "incident_id": "incident1",
             "records": [stage("traffic_monitor", "t2", 1, 1),
                         stage("behavior_analyst", "b2", 1, 0),
                         stage("lateral_movement", "l2", 1, 1),
                         stage("privilege_escalation", "p2", 1, 0),
                         stage("file_integrity", "f2", 1, 0)]},
        ]
        rows = [
            {"kind": "benign", "incident_id": "benign1",
             "first_alert_after_simulated_onset_s": None,
             "token_hunt_true_synthetic_stages_at_budget5": 0,
             "recency_true_synthetic_stages_at_budget5": 0,
             "token_hunt_false_links_at_budget5": 0},
            {"kind": "full_five", "incident_id": "incident1",
             "first_alert_after_simulated_onset_s": 0.0,
             "token_hunt_true_synthetic_stages_at_budget5": 1,
             "recency_true_synthetic_stages_at_budget5": 1,
             "token_hunt_false_links_at_budget5": 0},
        ]
        (raw / "seed_42_scenarios.json").write_text(json.dumps(cases))
        (raw / "seed_42_report.json").write_text(json.dumps({
            "seed": 42, "mode": "verified_original_frozen_native_scores_validation_recalibrated",
            "cases": rows, "totals": {
                "positive_specialist_alerts_on": 4 if damage else 3,
                "positive_specialist_alerts_off": 4 if damage else 3,
            },
        }))
        corr = root / "correlation.json"
        corr.write_text(json.dumps({
            "schema": "maids_token_ambiguity_correlation_ablation_v1",
            "seed_reports": [{"seed": "42", "window_comparisons": [{
                "window_seconds": 300,
                "baseline": {"links": 2, "correct": 1, "incorrect": 1},
                "ambiguity_aware": {"links": 1, "correct": 1, "incorrect": 0},
                "abstained_correct": 0, "abstained_incorrect": 1,
                "positive_specialist_alerts_before": 3,
                "positive_specialist_alerts_after": 3,
            }]}],
        }))
        return raw, corr

    def test_counts_benign_false_alert_instead_of_hiding_it(self):
        with tempfile.TemporaryDirectory() as directory:
            raw, corr = self.fixture(Path(directory))
            x = summarize(raw, corr)
            self.assertEqual(x["scenario_count"], 2)
            self.assertEqual(x["original_positive_alerts"], 3)
            self.assertEqual(x["by_scenario"]["benign"]["any_alert_cases"], 1)
            self.assertEqual(x["by_scenario"]["benign"]["benign_alerts"], 1)
            self.assertEqual(x["by_agent"]["traffic_monitor"]["benign_alerts"], 1)
            self.assertEqual(x["by_agent"]["lateral_movement"]["recognized_stages"], 1)
            self.assertEqual(x["correlation_windows"]["300"]["baseline_precision"], 0.5)
            self.assertEqual(x["correlation_windows"]["300"]["ambiguity_aware_precision"], 1)
            self.assertIn("3 original alerts retained.", markdown_summary(x))

    def test_rejects_alert_count_mismatch(self):
        with tempfile.TemporaryDirectory() as directory:
            raw, corr = self.fixture(Path(directory), damage=True)
            with self.assertRaisesRegex(ValueError, "alert_count_mismatch"):
                summarize(raw, corr)

    def test_rejects_changed_mode(self):
        with tempfile.TemporaryDirectory() as directory:
            raw, corr = self.fixture(Path(directory))
            path = raw / "seed_42_report.json"
            x = json.loads(path.read_text())
            x["mode"] = "scripted_mock_control"
            path.write_text(json.dumps(x))
            with self.assertRaisesRegex(ValueError, "wrong_native_model_mode"):
                summarize(raw, corr)


if __name__ == "__main__":
    unittest.main()
