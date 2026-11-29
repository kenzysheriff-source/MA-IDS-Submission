"""Regression tests: correlation refinement is blind to synthetic incident truth."""
import tempfile
import unittest
from pathlib import Path

from ma_ids.experiments.correlation_ambiguity_ablation_v1 import link_pairs, compare
from ma_ids.experiments.synthetic_multistage_e2e_v1 import scripted_pools, construct_cases
from scripts.run_maids_correlation_ambiguity_ablation_v1 import run


def row(agent, event_id, incident, timestamp, token="opaque_token_123456789abcdef"):
    return {
        "agent": agent,
        "site_id": {
            "traffic_monitor": "segment_network",
            "behavior_analyst": "segment_users",
            "lateral_movement": "segment_identity",
        }[agent],
        "event_id": event_id,
        "incident_id": incident,
        "decision": 1,
        "timestamp": timestamp,
        "correlation_token": token,
    }


class AmbiguityTests(unittest.TestCase):
    def records(self):
        return [
            row("traffic_monitor", "t", "A", "2026-11-01T10:00:00Z"),
            row("behavior_analyst", "b", "A", "2026-11-01T10:01:00Z"),
            row("lateral_movement", "l", "A", "2026-11-01T10:03:00Z"),
            row("lateral_movement", "d", "B", "2026-11-01T10:01:05Z"),
        ]

    def test_abstains_only_ambiguous_agent_pairs(self):
        before, _ = link_pairs(self.records(), window_seconds=300)
        after, skipped = link_pairs(self.records(), window_seconds=300, ambiguity_aware=True)
        self.assertIn(("b", "t"), before)
        self.assertIn(("b", "t"), after)
        self.assertNotIn(("l", "t"), after)
        self.assertNotIn(("d", "t"), after)
        self.assertEqual(before, after | skipped)

    def test_same_truth_id_is_not_used_by_linker(self):
        original = self.records()
        changed = [dict(r, incident_id="UNRELATED" if r["event_id"] == "l" else "A")
                   for r in original]
        self.assertEqual(link_pairs(original, ambiguity_aware=True),
                         link_pairs(changed, ambiguity_aware=True))

    def test_positive_alerts_unchanged_and_truth_errors_counted(self):
        result = compare(self.records(), windows=(300,))[0]
        self.assertEqual(result["baseline"]["incorrect"], 1)
        self.assertEqual(result["ambiguity_aware"]["incorrect"], 0)
        self.assertGreater(result["abstained_correct"], 0)
        self.assertEqual(result["positive_specialist_alerts_before"], 4)
        self.assertEqual(result["positive_specialist_alerts_after"], 4)

    def test_does_not_change_unambiguous_pairs(self):
        first = self.records()[:3]
        x, _ = link_pairs(first)
        y, dropped = link_pairs(first, ambiguity_aware=True)
        self.assertEqual(x, y)
        self.assertFalse(dropped)

    def test_wrong_time_and_permission_never_link(self):
        first = [
            row("traffic_monitor", "t", "A", "2026-11-01T10:00:00Z"),
            row("behavior_analyst", "b", "A", "2026-11-01T11:00:00Z"),
        ]
        self.assertFalse(link_pairs(first, window_seconds=300)[0])
        # No edge between behavior_analyst and lateral_movement in policy.
        self.assertFalse(link_pairs([self.records()[1], self.records()[2]])[0])

    def test_scripted_cases_work_with_ablation(self):
        pools, _ = scripted_pools()
        cases = construct_cases(pools, seed=42, repeats=2)
        records = [r for c in cases for r in c["records"]]
        outcomes = compare(records, windows=(120, 300, 600))
        self.assertEqual(len(outcomes), 3)
        for item in outcomes:
            self.assertLessEqual(item["ambiguity_aware"]["links"], item["baseline"]["links"])
            self.assertEqual(item["positive_specialist_alerts_before"],
                             item["positive_specialist_alerts_after"])

    def test_rerun_from_saved_manifests(self):
        import json
        pools, _ = scripted_pools()
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            incoming = folder / "native"
            incoming.mkdir()
            scenarios = construct_cases(pools, seed=42, repeats=1)
            (incoming / "seed_42_scenarios.json").write_text(json.dumps(scenarios))
            out = folder / "ablation"
            response = run(incoming, out, (120, 300))
            self.assertEqual(len(response["seed_reports"]), 1)
            self.assertTrue((out / "summary.json").is_file())
            with self.assertRaises(FileExistsError):
                run(incoming, out, (120, 300))


if __name__ == "__main__":
    unittest.main()
