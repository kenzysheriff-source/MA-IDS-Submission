import importlib.util
import io
import json
import tempfile
import unittest
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[1] / 'scripts' / 'run_ma_ids_all_five_native_v2.py'
spec = importlib.util.spec_from_file_location('five_native_v2', SOURCE)
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)

class NativeV2ContractTests(unittest.TestCase):
    def test_selected_models_bound(self):
        self.assertIn('seed4.zip', runner.DEFAULTS['agent1_checkpoint'])
        self.assertIn('ppo_50000.zip', runner.DEFAULTS['agent2_checkpoint'])
        self.assertIn('a3c_v3', runner.DEFAULTS['agent5_model_dir'])
        self.assertEqual(set(runner.RUNNERS), set(runner.AGENTS))

    def test_keeps_dataset_provenance_no_alignment_claim(self):
        f=io.StringIO()
        runner.put(f, agent='behavior_analyst', dataset='cert_r4_2',
                   event='row_3', decision=1, score=0.7, score_kind='prob',
                   model='saved_policy', threshold=0.6)
        item=json.loads(f.getvalue())
        self.assertFalse(item['verified_event_alignment'])
        self.assertFalse(item['ground_truth_used_in_inference'])
        self.assertEqual(item['dataset_id'], 'cert_r4_2')

    def test_rejects_infinite_and_bad_decisions(self):
        for decision, score in ((2,.1),(True,.1),(1,float('nan'))):
            with self.assertRaises(ValueError):
                runner.put(io.StringIO(),agent='a', dataset='d', event='1',
                           decision=decision, score=score, score_kind='s',model='m')

    def test_runner_has_no_cross_dataset_collaboration(self):
        source=SOURCE.read_text()
        self.assertIn('"collaboration_on_off_evaluated": False',source)
        self.assertIn('"cross_dataset_correlation_performed": False',source)
    def test_sampling_is_seeded_whole_partition_and_head_is_legacy(self):
        cfg={'sampling':'random','sample_seed':42}
        a=runner.pick(10000,100,cfg,'behavior_analyst')
        self.assertTrue((a==runner.pick(10000,100,cfg,'behavior_analyst')).all())
        self.assertEqual(len(set(a.tolist())),100)
        self.assertGreater(a.max(),5000)          # not confined to the file start
        self.assertFalse((a==runner.pick(10000,100,{**cfg,'sample_seed':43},'behavior_analyst')).all())
        self.assertFalse((a==runner.pick(10000,100,cfg,'lateral_movement')).all())
        self.assertEqual(runner.pick(3,10,cfg,'traffic_monitor').tolist(),[0,1,2])
        self.assertEqual(runner.pick(10,4,{'sampling':'head'},'traffic_monitor').tolist(),[0,1,2,3])
        with self.assertRaises(ValueError):
            runner.pick(10,4,{'sampling':'other','sample_seed':1},'traffic_monitor')

    def test_lanl_selection_only_heldout_days_and_seeded(self):
        import pandas as pd
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'a.csv'
            pd.DataFrame({'day':[i%60 for i in range(600)],'f':range(600)}).to_csv(path,index=False)
            for mode in ('random','head'):
                cfg={'sampling':mode,'sample_seed':1}
                chunks,idx=runner.select_lanl_rows(path,25,cfg,['f'],chunksize=37)
                self.assertEqual(len(idx),25)
                self.assertTrue(all(22<=i%60<=57 for i in idx))
                self.assertEqual(sum(len(c) for c in chunks),25)
                self.assertEqual([int(v) for c in chunks for v in c[:,0]],idx)
            r1=runner.select_lanl_rows(path,25,{'sampling':'random','sample_seed':1},['f'],chunksize=37)[1]
            self.assertEqual(r1,runner.select_lanl_rows(path,25,{'sampling':'random','sample_seed':1},['f'],chunksize=91)[1])
            self.assertGreater(max(r1),300)

    def test_sampling_recorded_in_summary(self):
        source=SOURCE.read_text()
        self.assertIn('"sampling": args.sampling', source)
        self.assertIn('default="random"', source)

if __name__ == '__main__': unittest.main()
