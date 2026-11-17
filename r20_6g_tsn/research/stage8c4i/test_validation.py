import unittest
from itertools import product
from fractions import Fraction as F
from dataclasses import replace
from .common import *
from .feasibility import cohort_region, availability_bound
from .horizons import diagnose
from .analyze import benefit,stable_alternative
from ...structured_rl.contracts import make_contract
from ...structured_rl.observer import PublicPacket
from ...structured_rl.receiver import ReceiverMonitor
from ..stage8c3c.test_structured import fixture,MODEL
from ...baselines.base_scheduler import FeedbackObservation

class FeasibilityMathTests(unittest.TestCase):
    def test_region_is_joint_not_independent_maxima(self):
        rr=cohort_region(('A','B'),2)
        self.assertIn((F(99,100),F(81,100)),rr)
        self.assertNotIn((F(99,100),F(99,100)),rr)
        self.assertTrue(all(sum(v)<=F(18,10) for v in rr))
    def test_one_slot_capacity(self):
        self.assertTrue(all(sum(v)<=F(9,10) for v in cohort_region(('A','B','C'),1)))
    def test_ack_tree_retry_gain(self):
        self.assertIn((F(99,100),),cohort_region(('A',),2))
    def test_zero_failure_limit(self):
        self.assertEqual(availability_bound(61440,30720,19200,30720,F(0)),0)
    def test_renewal_independent_receiver_enumeration(self):
        # Enumerate 27 physical outcome histories; compare actual frozen monitor integral.
        c=make_contract('A','A');P=c.period;D=c.deadline;expected=F(0)
        distribution=((19200,F(9,10)),(30720,F(9,100)),(None,F(1,100)))
        for history in product(distribution,repeat=3):
            receiver=ReceiverMonitor([c]);prob=F(1)
            for n,(delay,pr) in enumerate(history):
                prob*=pr;p=PublicPacket(str(n),'A',n*P,n*P+D,n*P+7124)
                receiver.register(p)
                if n==2:
                    receiver.advance('A',2*P);prefix=receiver.state['A']['total_U']
                if delay is not None:receiver.delivered(str(n),n*P+delay)
                receiver.deadline(str(n),n*P+D)
            receiver.advance('A',3*P)
            expected+=prob*(receiver.state['A']['total_U']-prefix)/P
        self.assertEqual(expected,availability_bound(P,D,19200,30720))
    def test_fractional_expected_not_rounded_target(self):
        r=next(v for v in read(OUT/'feasibility.json')['rows'] if v['family']=='dev-recovery')['ideal_full_bound']
        self.assertEqual(F(r['minimum_required_expectation']),F(5184,5))
        self.assertEqual(r['minimum_required'],1038)
        self.assertEqual(F(r['expected_deficit']),F(384,5))
    def test_all_pressure_certified_even_ideal_radio(self):
        rr=[v for v in read(OUT/'feasibility.json')['rows'] if v['classification']=='Infeasible']
        self.assertEqual(len(rr),4)
        self.assertTrue(all(F(v['ideal_full_bound']['expected_deficit'])>0 for v in rr))
    def test_boundary_has_causal_all_constraint_witness(self):
        rr=[v for v in read(OUT/'feasibility.json')['rows'] if v['classification']=='Boundary']
        self.assertEqual(len(rr),2)
        for r in rr:
            w=r['causal_witness'];self.assertLessEqual(F(w['A_unavailability_expected_upper']),F(1,10000))
            self.assertLessEqual(F(w['B_expected_miss']),F(1,5));self.assertTrue(w['ACK_before_retry'])
    def test_region_cohorts_share_no_UL_slots(self):
        self.assertTrue(all(v['cohort_slots_disjoint'] for v in read(OUT/'feasibility.json')['rows']))

class HorizonCausalityTests(unittest.TestCase):
    def test_diagnostic_preserves_production_input_settings(self):
        ob,ct,O=fixture();settings_sha=sha(ROOT/'configs/stage8c3c.json')
        r=diagnose(MODEL,ob,ct,O);self.assertEqual([v['depth'] for v in r['rows']],[2,4,6,8])
        self.assertEqual(sha(ROOT/'configs/stage8c3c.json'),settings_sha)
    def test_future_feedback_rejected(self):
        ob,ct,O=fixture();ct=replace(ct,feedback_history=(FeedbackObservation('A',ct.tick+1,1,True),))
        with self.assertRaises(ValueError):diagnose(MODEL,ob,ct,O)
    def test_future_generated_packet_rejected(self):
        ob,ct,O=fixture()
        with self.assertRaises(ValueError):replace(ob,packets=(replace(ob.packets[0],generation=ct.tick+1),))
    def test_every_multi_state_covered(self):self.assertEqual(read(OUT/'horizon_summary.json')['states'],2773)
    def test_official_four_O_and_kernel_unchanged(self):
        self.assertTrue(all(v['H_and_four_O_exact'] and v['actions_identical'] and v['G4_events_identical'] and
            v['metrics_identical'] for v in read(OUT/'horizon_summary.json')['scenarios']))
    def test_accounting_horizon_separated_from_search_depth(self):
        r=read(OUT/'horizon_summary.json')
        self.assertGreater(r['natural_disagreement'],0);self.assertEqual(r['common_end_disagreement'],0)
    def test_horizons_never_generate_future_arrivals(self):
        self.assertTrue(all(v['known_future_arrivals_added']==0 for v in read(OUT/'horizon_summary.json')['scenarios']))

class OracleAndGateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.s=read(OUT/'terminal_summary.json');cls.a=read(OUT/'analysis.json')
    def test_all_original_roots(self):self.assertEqual(self.s['roots'],36)
    def test_all_legal_actions_in_each_tape(self):
        self.assertTrue(all({b['action'] for b in r['branches']}==set(r['legal_actions']) for r in self.s['rows']))
        self.assertEqual(self.s['suffix_runs'],224)
    def test_two_original_tapes_only(self):self.assertEqual({r['replica'] for r in self.s['rows']},{0,1})
    def test_terminal_only_released_public_state(self):
        for r in self.s['rows']:
            for b in r['branches']:
                ob=b['terminal']['public_observation'];self.assertEqual(ob['tick'],r['cut'])
                self.assertTrue(all(v['watermark']<=ob['tick'] for v in ob['flows']))
                self.assertTrue(all(p['generation']<=ob['tick'] for p in ob['packets']))
                self.assertNotIn('private_TB_outcomes',ob)
    def test_additive_units_preserved(self):
        self.assertTrue(all(v['sum_Z_verified'] for r in self.s['rows'] for b in r['branches'] for v in b['perfect_tail']))
        self.assertNotIn('scalar_short_G_plus_satisfied_ratio',self.a)
    def test_same_U_accounting_end(self):
        self.assertTrue(all(b['short_U_accounting_end']==r['cut'] for r in self.s['rows'] for b in r['branches']))
    def test_metric_directions(self):
        a=dict(on_time_ratio='9/10',satisfied_ratio='1/2',average_excess='1/10')
        b=dict(on_time_ratio='91/100',satisfied_ratio='3/4',average_excess='1/20')
        self.assertEqual(benefit(a,b,'on_time_ratio'),F(1,100))
        self.assertEqual(benefit(a,b,'average_excess'),F(1,20))
    def test_benefit_on_one_tape_not_stable(self):
        def met(x):return dict(on_time_ratio=1,average_excess=x,worst_flow_miss=x,satisfied_ratio=1,time_excess=0)
        rr=[dict(short_action='a',legal_actions=['a','b'],branches=[dict(action='a',metrics=met(F(1,2))),dict(action='b',metrics=met(x))]) for x in (F(1,4),F(3,4))]
        self.assertEqual(stable_alternative(rr),[])
    def test_SLA_infeasible_excluded_from_primary_gate(self):self.assertEqual(self.a['all_action_oracle']['primary_roots'],12)
    def test_principal_terminal_tail_has_no_action_difference(self):
        v=self.a['terminal_incremental'];self.assertEqual(v['primary_label_count'],24)
        self.assertEqual(v['primary_tail_sensitive'],0);self.assertTrue(v['primary_tail_only_TH_zero'])
    def test_hybrid_score_improvement_not_mislabelled_terminal_benefit(self):
        v=self.a['terminal_incremental'];self.assertGreater(v['hybrid_stable_primary_roots'],0)
        self.assertEqual(self.a['all_action_oracle']['primary_stable_roots'],0)
    def test_global_ELR_not_extrapolated_from_root_sample(self):
        self.assertIsNone(self.a['ELW']['all_decision_ELR'])
        self.assertTrue(self.a['ELW']['unlabelled_structural_candidates_not_extrapolated'])
    def test_no_predictor_after_oracle_nogo(self):
        self.assertFalse(self.a['terminal_probe']['executed'])
        self.assertIsNone(self.a['terminal_probe']['C_physical_Z_Y_EV'])
    def test_no_training_and_no_certification(self):
        self.assertEqual(self.s['policy_updates'],0);self.assertFalse(self.s['certification_access'])
        self.assertFalse(self.a['held_out_used']);self.assertFalse(self.a['Stage8C5_allowed']);self.assertFalse(self.a['G8'])
    def test_preregistered_protocol_and_V2_unchanged(self):
        e=read(OUT/'entry.json')
        self.assertEqual(e['protocol_sha'],sha(ROOT/'docs/STAGE8C4I_PROTOCOL.md'))
        self.assertEqual(e['V2_sha'],sha(V2));self.assertEqual(e['V2_trace_sha'],sha(PRE/'development_V2_traces.json'))

if __name__=='__main__':unittest.main()
