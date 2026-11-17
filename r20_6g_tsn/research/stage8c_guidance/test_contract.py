"""Focused deterministic tests; intentionally do not discover training smoke."""
import copy
from fractions import Fraction as F
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).parent))
from contract_review import ReceiverPacket,downtime,reports,ingest
from opportunity_review import Opportunity,protected,h_values
from exact_control import ExactWindow,Packet,frozen_inputs

class ReceiverContractTests(unittest.TestCase):
    def setUp(self):
        self.T=61440;self.D=30720;self.S=61440
        self.pp=[ReceiverPacket('a',self.D,None),ReceiverPacket('b',self.T+self.D,None),
                 ReceiverPacket('c',2*self.T+self.D,2*self.T+19200)]
        self.rr=reports(self.pp,self.S,3*self.T,3840,3840)
    def test_equal_deadline_is_success(self):
        rr=reports([ReceiverPacket('a',30720,30720)],61440,61440,3840,3840)
        self.assertEqual(ingest(rr,65280)['M'],0)
    def test_late_never_erases_miss(self):
        rr=reports([ReceiverPacket('a',30720,30721)],61440,61440,3840,3840)
        self.assertEqual(ingest(rr,65280)['M'],1)
    def test_status_watermark(self):
        self.assertEqual(ingest(self.rr,3840)['watermark'],0)
        self.assertEqual(ingest(self.rr,7680)['watermark'],3840)
    def test_future_suffix_not_visible(self):
        alt=reports([*self.pp[:2],ReceiverPacket('c',2*self.T+self.D,2*self.T+30720)],self.S,3*self.T,3840,3840)
        self.assertEqual(ingest(self.rr,96000),ingest(alt,96000))
    def test_time_units_additive(self):
        pieces=sum(downtime(self.pp,self.S,k,k+3840) for k in range(0,3*self.T,3840))
        self.assertEqual(pieces,downtime(self.pp,self.S,0,3*self.T))
        self.assertEqual(pieces,49919)
    def test_nonnegative_reflection(self):
        result=ingest(self.rr,3*self.T+3840)
        self.assertGreaterEqual(F(result['Z']),0);self.assertGreaterEqual(F(result['Y_time_ticks']),0)
    def test_all_due_packets_denominator(self):
        self.assertEqual(ingest(self.rr,3*self.T+3840)['N'],3)
    def test_simultaneous_batch_independent_of_packet_id(self):
        a=reports([ReceiverPacket('a',30720,None),ReceiverPacket('b',30720,19200)],61440,61440,3840,3840)
        b=reports([ReceiverPacket('b',30720,None),ReceiverPacket('a',30720,19200)],61440,61440,3840,3840)
        self.assertEqual(ingest(a,65280)['Z'],'4/5')
        self.assertEqual(ingest(a,65280)['Z'],ingest(b,65280)['Z'])
    def test_reject_bad_duration(self):
        bad=copy.deepcopy(self.rr);bad[0]['U_ticks']=3841
        with self.assertRaises(ValueError):ingest(bad,3*self.T+3840)
    def test_reject_fractional_event_time(self):
        bad=copy.deepcopy(self.rr);bad[0]['end']=F(3841,2)
        with self.assertRaises(ValueError):ingest(bad,3*self.T+3840)
    def test_reject_duplicate(self):
        bad=copy.deepcopy(self.rr);at=next(r for r in bad if r['outcomes']);at['outcomes']*=2
        with self.assertRaises(ValueError):ingest(bad,3*self.T+3840)
    def test_reject_unknown_old_or_future_outcome(self):
        bad=copy.deepcopy(self.rr);bad[0]['outcomes']=[dict(packet_id='x',deadline=30720,M=1,N=1)]
        with self.assertRaises(ValueError):ingest(bad,3*self.T+3840)
    def test_reject_invalid_count_and_target(self):
        with self.assertRaises(ValueError):ingest(self.rr,3*self.T+3840,epsilon=F(2))
    def test_reject_noninteger_receiver(self):
        with self.assertRaises(ValueError):downtime([ReceiverPacket('x',1.1,None)],61440,0,30720)
    def test_survival_equality(self):
        p=[ReceiverPacket('x',30720,None),ReceiverPacket('y',92160,92160)]
        self.assertEqual(downtime(p,61440,0,122880),0)

class JointOpportunityTests(unittest.TestCase):
    def setUp(self):
        self.t=frozen_inputs();self.ops=self.t.opportunities(60000)
        self.w=ExactWindow(self.t,[Packet('A',0,deadline=61440),Packet('B',1,deadline=56400),Packet('C',2,deadline=56400)],self.ops)
    def test_known_h_same_O_different(self):
        self.assertTrue(all(h_values(self.w,0,self.w.initial,j)==(2,2) for j in range(3)))
        self.assertEqual(Opportunity(self.w).select(0,self.w.initial,(F(11,10),F(1),F(1))),1)
    def test_preserve_last_chance(self):
        w=ExactWindow(self.t,[Packet('A',0,deadline=19200),Packet('B',1,deadline=61440)],self.ops)
        self.assertEqual(protected(w,0,w.initial),(0,))
        self.assertEqual(Opportunity(w).select(0,w.initial,(F(1),F(20))),0)
    def test_unreachable_debt_not_served(self):
        w=ExactWindow(self.t,[Packet('A',0,deadline=7687),Packet('B',1,deadline=19200)],self.ops)
        self.assertEqual(Opportunity(w).select(0,w.initial,(F(100),F(1))),1)
    def test_reject_future_generation(self):
        with self.assertRaises(ValueError):ExactWindow(self.t,[Packet('x',0,generation=8000)],self.ops)
    def test_reject_unobserved_feedback(self):
        with self.assertRaises(ValueError):ExactWindow(self.t,[Packet('x',0)],((7688,2192),(10000,2192)))
    def test_no_independent_maxima(self):
        O=Opportunity(self.w)
        # The selected common policy's row is feasible. Individual .99 caps
        # cannot simply replace it; the shared window can yield less.
        self.assertLess(sum(O.row(0,self.w.initial,0)),F(297,100))

if __name__=='__main__':unittest.main()
