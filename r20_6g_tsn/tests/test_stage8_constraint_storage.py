"""Evidence encoding must preserve every causal context, not only metrics."""
import copy
import unittest
from tools.replay_constraint_active_compact import compact,expand
from r20_6g_tsn.experiments.stage8_constraint_active import make_case,rollout
from r20_6g_tsn.model.config import load_model_config
from r20_6g_tsn.experiments.run_stage8 import normalized


class ConstraintStorageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        c=load_model_config();s,t=make_case('heterogeneous_SLA',8,17)
        cls.report=rollout(s,c,t,'L1')[0]

    def test_real_event_history_roundtrip(self):
        self.assertEqual(expand(compact(self.report)),self.report)

    def test_nonprefix_history_rejected(self):
        r=copy.deepcopy(self.report)
        row=next(row for row in r['decisions'] if row['context']['feedback_history'])
        row['context']['feedback_history'][0]['success']=not row['context']['feedback_history'][0]['success']
        with self.assertRaises(ValueError):compact(r)

    def test_bad_reference_rejected(self):
        r=copy.deepcopy(compact(self.report))
        r['decisions'][0]['context']['feedback_history_prefix_length']=999999
        with self.assertRaises(ValueError):expand(r)

    def test_encoding_is_idempotent(self):
        r=compact(self.report);self.assertEqual(compact(r),r)

if __name__=='__main__':unittest.main()
