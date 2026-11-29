"""Software-only tests; generated labels are NOT evidence of detection accuracy."""
import importlib.util
import unittest
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
SPEC=importlib.util.spec_from_file_location("final_synthetic", ROOT/"scripts"/"run_final_original_five_synthetic_closure_v1.py")
mod=importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(mod)


class FinalClosureTests(unittest.TestCase):
    def sample(self):
        return {agent:[
            {"event_id":agent+"-0","dataset_id":agent,"decision":0},
            {"event_id":agent+"-1","dataset_id":agent,"decision":1},
        ] for agent in mod.AGENTS}

    def test_reproducible_and_frozen(self):
        a=mod.make_episodes(self.sample(), scenarios=20, seed=42)
        b=mod.make_episodes(self.sample(), scenarios=20, seed=42)
        self.assertEqual(a,b)
        self.assertEqual(sum(x["scripted_label_not_sensor_truth"] for x in a),10)
        self.assertTrue(all(not x["native_source_label_alignment_verified"] for x in a))
        self.assertTrue(all(not x["true_shared_attack_observed"] for x in a))
        self.assertEqual(set(a[0]["votes"]),set(mod.AGENTS))
        metrics=mod.audit(a)
        for key in ("detection_precision","detection_recall","detection_f1","detection_fpr","attack_detection_lead_time"):
            self.assertIsNone(metrics[key])

    def test_vote_rules_and_limits(self):
        d={a:[{"event_id":a,"dataset_id":a,"decision":int(a in mod.AGENTS[:2])}] for a in mod.AGENTS}
        rows=mod.make_episodes(d,scenarios=2,seed=1)
        for row in rows:
            self.assertEqual(row["policy_decisions"]["isolated_lead"],1)
            self.assertEqual(row["policy_decisions"]["any_specialist"],1)
            self.assertEqual(row["policy_decisions"]["two_of_five"],1)
            self.assertEqual(row["policy_decisions"]["majority_three_of_five"],0)
        with self.assertRaises(ValueError):
            mod.make_episodes(d,scenarios=3,seed=1)

    def test_expected_counts_match_brute_force_and_committed_rates(self):
        import itertools
        rates=[.875,0,.165,0,0]
        for k in range(1,6):
            brute=sum(
                (lambda v:__import__("math").prod(p if b else 1-p for p,b in zip(rates,v)))(v)
                for v in itertools.product((0,1),repeat=5) if sum(v)>=k)
            self.assertAlmostEqual(mod.at_least_k_probability(rates,k),brute)
        # committed run: 178 'any' and 30 'two_of_five' alerts out of 200
        self.assertAlmostEqual(200*mod.at_least_k_probability(rates,1),179.1,places=1)
        self.assertAlmostEqual(200*mod.at_least_k_probability(rates,2),28.9,places=1)

    def test_per_label_counts_and_expectations_reported(self):
        d=self.sample()
        rows=mod.make_episodes(d,scenarios=40,seed=3)
        m=mod.audit(rows,d)
        for name,v in m["policies"].items():
            self.assertEqual(v["alerts_scripted_attack"]+v["alerts_scripted_benign"],v["alerts"])
        exp=m["expected_under_independent_resampling"]
        self.assertEqual(set(exp["alerts_if_independent"]),set(m["policies"]))
        self.assertEqual(exp["pool_sizes"],{a:2 for a in mod.AGENTS})

    def test_thresholds_lead_and_timing_configurable(self):
        d=self.sample()
        rows=mod.make_episodes(d,scenarios=4,seed=1,thresholds=[4,1],lead="privilege_escalation",
                               episode_spacing_s=30,stage_gap_s=5)
        self.assertEqual(set(rows[0]["policy_decisions"]),{"isolated_lead","any_specialist","four_of_five"})
        self.assertEqual(rows[0]["policy_decisions"]["isolated_lead"],rows[0]["votes"]["privilege_escalation"])
        t=[x["synthetic_timestamp_utc"] for x in rows[1]["stage_timeline"]]
        self.assertTrue(t[0].endswith("00:00:30+00:00") and t[1].endswith("00:00:35+00:00"))
        for bad in ([0],[6]):
            with self.assertRaises(ValueError):
                mod.make_episodes(d,scenarios=2,seed=1,thresholds=bad)

    def _native(self,root,sampling):
        import json
        quick=__import__("scripts.run_original_five_synthetic_coordination_quick_v1",fromlist=["EXPECTED"])
        summary={"all_five_on_same_incident":False,"successful_agents":5,"agents":{}}
        if sampling:
            summary.update(sampling=sampling,sample_seed=7)
        for i,agent in enumerate(mod.AGENTS):
            ds,model=quick.EXPECTED[agent]
            rows=[{"agent":agent,"dataset_id":ds,"ground_truth_used_in_inference":False,
                   "verified_event_alignment":False,"event_id":f"{agent}-{j}",
                   "decision":int(j<i),"model":"m"} for j in range(4)]
            (root/f"{agent}.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
            summary["agents"][agent]={"status":"scored","model":model,"predictions":4,"alerts":min(i,4)}
        (root/"summary.json").write_text(json.dumps(summary))

    def test_main_flags_first_n_native_samples(self):
        import json,tempfile,sys
        sys.path.insert(0,str(ROOT))
        for sampling,status in ((None,"NOT_ESTABLISHED_FIRST_N_SLICE"),("random","PASS")):
            with tempfile.TemporaryDirectory() as tmp:
                native=Path(tmp)/"native";native.mkdir();self._native(native,sampling)
                out=Path(tmp)/"out"
                mod.main(["--native-dir",str(native),"--output",str(out),"--scenarios","20"])
                rep=json.loads((out/"FINAL_REPORT.json").read_text())
                self.assertEqual(rep["closure_decisions"]["representative_native_decision_sample"],status)
                self.assertEqual(rep["native_sampling"]["warning"] is None,sampling=="random")
                header=(out/"POLICY_COUNTS.csv").read_text().splitlines()[0]
                self.assertIn("expected_alerts_if_independent",header)


if __name__=="__main__":
    unittest.main()
