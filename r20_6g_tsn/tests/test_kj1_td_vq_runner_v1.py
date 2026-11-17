"""Pure private journal and integration-boundary checks; no business run."""
from fractions import Fraction
import pickle
import unittest
from types import SimpleNamespace
from collections import Counter
from r20_6g_tsn.research.kj1_td_vq_runner_v1 import DeliveryJournalMap, TDRunner, TDSession


class RunnerJournalTests(unittest.TestCase):
    def test_future_finish_and_dedup_survive_restore(self):
        value=DeliveryJournalMap();value['a']=50;value['b']=40;value['b']=40
        self.assertEqual(value.drain(39), [])
        restored=pickle.loads(pickle.dumps(value))
        self.assertEqual(restored.sequence, 2)
        self.assertEqual(restored.drain(40), [('b',40)])
        self.assertEqual(restored.drain(49), [])
        self.assertEqual(restored.drain(50), [('a',50)])
        self.assertEqual(restored.drain(500), [])
        self.assertEqual(dict(restored), dict(value))
        with self.assertRaises(ValueError):restored['a']=51

    def test_exact_deadline_late_and_private_label_only(self):
        value=DeliveryJournalMap();value['a']=50;value['b']=51
        runner=TDRunner.__new__(TDRunner)
        runner.runtime=SimpleNamespace(_cqf=SimpleNamespace(core=SimpleNamespace(deliveries=value)))
        runner._source_rows={k:dict(generation_tick=0,deadline_tick=50,class_id='E2') for k in ('a','b')}
        runner.endpoint_log=[];runner.endpoint_counts=Counter();runner.paid_timely=0
        runner._drain_endpoint(50)
        self.assertEqual(runner.paid_timely,1)
        runner._drain_endpoint(51)
        self.assertEqual(runner.paid_timely,1)
        self.assertEqual([x['timely'] for x in runner.endpoint_log],[True,False])
        self.assertFalse(hasattr(runner,'public'))

    def test_one_reward_on_closed_control_full_denominator(self):
        session=TDSession.__new__(TDSession)
        session.runner=SimpleNamespace(paid_timely=2)
        session.loop={'paid_cursor':0}
        session.rows=[dict(kind='small',reward=Fraction(0)),dict(kind='advance',reward=Fraction(0))]
        session._pay_previous()
        self.assertEqual(session.rows[-1]['reward'],Fraction(2,11500))
        self.assertEqual(session.rows[0]['reward'],0)
        self.assertEqual(session.loop['paid_cursor'],2)

    def test_partial_replay_refused(self):
        session=TDSession.__new__(TDSession);session.loop={'complete':False}
        with self.assertRaisesRegex(ValueError,'partial'):session.replay()


if __name__=='__main__':unittest.main()
