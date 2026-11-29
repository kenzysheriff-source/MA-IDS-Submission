"""Offline unit tests for original-five synthetic fusion; no model training."""
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/run_original_five_synthetic_coordination_quick_v1.py"
SPEC = importlib.util.spec_from_file_location("quick_five", SCRIPT)
mod = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(mod)


class SyntheticCoordinationContracts(unittest.TestCase):
    def test_determinism_and_no_invented_metrics(self):
        source = {}
        for index, agent in enumerate(mod.AGENTS):
            source[agent] = [
                {"event_id": f"{agent}-1", "dataset_id": mod.EXPECTED[agent][0], "decision": index % 2},
                {"event_id": f"{agent}-2", "dataset_id": mod.EXPECTED[agent][0], "decision": 1},
            ]
        a = mod.simulate(source, 20, 42, mod.AGENTS[0])
        b = mod.simulate(source, 20, 42, mod.AGENTS[0])
        self.assertEqual(a, b)
        self.assertTrue(all(not row["verified_shared_incident"] for row in a))
        metrics = mod.summarize(a)
        self.assertIsNone(metrics["f1"])
        self.assertIsNone(metrics["fpr"])
        self.assertIsNone(metrics["latency_ms"])
        self.assertEqual(metrics["on_off_decision_changes"],
                         sum(row["collaborative"] != row["isolated"] for row in a))

    def test_requires_all_original_agent_provenance(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            summary = {
                "all_five_on_same_incident": False, "successful_agents": 5,
                "agents": {}}
            for agent in mod.AGENTS:
                dataset, identity = mod.EXPECTED[agent]
                summary["agents"][agent] = {
                    "status": "scored", "model": identity,
                    "predictions": 1, "alerts": 1}
                row = {"agent": agent, "dataset_id": dataset,
                       "ground_truth_used_in_inference": False,
                       "verified_event_alignment": False,
                       "event_id": f"{agent}-0", "decision": 1,
                       "model": "checkpoint"}
                (root / f"{agent}.jsonl").write_text(json.dumps(row) + "\n")
            (root / "summary.json").write_text(json.dumps(summary))
            rows, hashes = mod.read_native(root)
            self.assertEqual(len(rows), 5)
            self.assertEqual(len(hashes), 6)
            bad = json.loads((root / "lateral_movement.jsonl").read_text())
            bad["ground_truth_used_in_inference"] = True
            (root / "lateral_movement.jsonl").write_text(json.dumps(bad) + "\n")
            with self.assertRaises(ValueError):
                mod.read_native(root)

    def test_vote_threshold_configurable_and_expected_counts(self):
        source = {a: [{"event_id": f"{a}-{j}", "dataset_id": mod.EXPECTED[a][0],
                       "decision": int(j == 0)} for j in range(4)] for a in mod.AGENTS}
        for k in (1, 5):
            rows = mod.simulate(source, 50, 1, mod.AGENTS[0], k)
            self.assertTrue(all(r["collaborative"] == int(sum(r["votes"].values()) >= k) for r in rows))
        default = mod.simulate(source, 10, 1, mod.AGENTS[0])
        self.assertTrue(all(r["collaborative"] == int(sum(r["votes"].values()) >= 3) for r in default))
        with self.assertRaises(ValueError):
            mod.simulate(source, 5, 1, mod.AGENTS[0], 0)
        m = mod.summarize(default, source, 3, mod.AGENTS[0])
        self.assertAlmostEqual(m["expected_under_independent_resampling"]["collaboration_off_alerts_if_independent"], 2.5)


if __name__ == "__main__":
    unittest.main()
