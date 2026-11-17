import unittest
from fractions import Fraction as F
from dataclasses import replace
from r20_6g_tsn.research.stage8c3c.test_structured import fixture,MODEL
from r20_6g_tsn.structured_rl.opportunity import JointOpportunity
from rl_training.stage8c4_diagnostic_probe import cross_validate,current_features
from .common import *
from .exact import Window
from .predictability import returns

class DiagnosticTests(unittest.TestCase):
    def test_exact_reference_services_single_attempt(self):
        m=replace(MODEL,max_attempts=1);ob,ctx,_=fixture(z=(1,1));o=JointOpportunity(m).calculate(ob,ctx);w=Window(m,ob,ctx,o)
        self.assertEqual(max(w.root_q('services').values()),F(9,5));self.assertEqual(w.root_q('services')['idle'],F(9,10))
    def test_exact_reference_joint_overload(self):
        ob,ct,op=fixture(deadlines=(30720,)*3,z=(1,)*3);w=Window(MODEL,ob,ct,op)
        self.assertEqual(max(w.root_q('services').values()),F(9,5))
    def test_retry_and_O_independent_match(self):
        ob,ct,op=fixture(deadlines=(30720,61440),attempts=(1,0));w=Window(MODEL,ob,ct,op)
        w.analyse(next(a for a,ok in zip(op.action_ids,op.legal_mask) if ok))
    def test_time_integral_independent_match(self):
        ob,ct,op=fixture(deadlines=(80640,92160),classes=('A','B'),z=(1,1),y=(61440,0),generations=(49920,61440),first=(19200,None),origin=61440,L=1)
        ops=tuple(q for q in MODEL.opportunities(ct.tick) if q.start_tick==ct.tick)
        w=Window(MODEL,ob,ct,op,ops_override=ops);w.analyse('A')
    def test_pending_coordinate_is_unknown(self):
        ob,ct,op=fixture(classes=('A','B'));ob=replace(ob,flows=(replace(ob.flows[0],time_opportunity_safe=False),ob.flows[1]));op=JointOpportunity(MODEL).calculate(ob,ct)
        d=Window(MODEL,ob,ct,op).analyse('A');self.assertIsNone(d['leverage_Y'][0]);self.assertIn('A',d['time_unknown'])
    def test_single_action_unknown_timer_still_zero_action_difference(self):
        ob,ct,op=fixture(deadlines=(19200,),classes=('A',),z=(1,));ob=replace(ob,flows=(replace(ob.flows[0],time_opportunity_safe=False),));op=JointOpportunity(MODEL).calculate(ob,ct)
        self.assertEqual(Window(MODEL,ob,ct,op).analyse('A')['leverage_Y'][0],0)
    def test_no_false_ClassB_time_constraint(self):
        ob,ct,op=fixture();self.assertEqual(Window(MODEL,ob,ct,op).analyse('A')['time_unknown'],[])
    def test_nonnegative_branch_variance(self):
        ob,ct,op=fixture();d=Window(MODEL,ob,ct,op).analyse('A');self.assertTrue(all(v>=0 for row in d['branch_variance'].values() for v in row))
    def test_X_identity_for_Z_pairwise(self):
        ob,ct,op=fixture();w=Window(MODEL,ob,ct,op);mm=w.moments();n=2
        for j in range(n):self.assertEqual(mm['A'][0][2*n+j]-mm['B'][0][2*n+j],-(op.X[0][j]-op.X[1][j]))
    def test_no_future_packet_in_reference(self):
        ob,ct,op=fixture();self.assertTrue(all(p.generation<=ct.tick for p in Window(MODEL,ob,ct,op).pp))
    def test_tau_mask_restores_after_delivery(self):
        ob,ct,op=fixture(deadlines=(80640,92160),classes=('A','B'),z=(1,1),y=(61440,0),generations=(49920,61440),first=(19200,None),origin=61440)
        w=Window(MODEL,ob,ct,op);g=w.successors(0,w.state,0)[0][1]
        self.assertLess(w.unavailable_interval(g,'A',ct.tick,w.end),w.unavailable_interval(w.state,'A',ct.tick,w.end))
    def test_cost_interval_before_earliest_delivery_unaffected(self):
        ob,ct,op=fixture(deadlines=(80640,92160),classes=('A','B'),z=(1,1),y=(61440,0),generations=(49920,61440),first=(0,None),origin=61440)
        w=Window(MODEL,ob,ct,op);end=MODEL.optimistic_delivery(ct.end_tick)-1
        q=w.expected_target(lambda s:w.unavailable_interval(s,'A',ct.tick,end));self.assertEqual(max(q.values()),min(q.values()))
    def test_reported_prefix_changes_boundary_objective_not_model(self):
        ob,ct,op=fixture(z=(0,0),classes=('A','B'));ob=replace(ob,flows=(replace(ob.flows[0],N=2,M=0),replace(ob.flows[1],N=1,M=0)))
        w=Window(MODEL,ob,ct,op);self.assertNotEqual(w.root_q('sla_excess')['A'],w.root_q('sla_excess')['B'])
    def test_frozen_full_value_not_greater_than_DP(self):
        ob,ct,op=fixture(deadlines=(61440,56400,56400),z=(F(11,10),1,1));w=Window(MODEL,ob,ct,op)
        for goal in ('drift','services','sla_excess','sla_satisfied'):self.assertLessEqual(w.frozen_pressure_rule_value(goal,'B'),max(w.root_q(goal).values()))
    def test_discount_terminal_exact(self):self.assertEqual(returns([0,1,2]),[F(63,25),F(14,5),F(2)])
    def test_knn_fold_no_self_target(self):
        r=cross_validate([[0],[0],[1],[1]],[0,0,1,1],['a','a','b','b']);self.assertEqual(r['predictions'],[1,1,0,0])
    def test_certification_reader_blocked_before_file_access(self):
        with self.assertRaises(PermissionError):read(OUT/'certification_nonexistent_guard_probe.json')
    def test_feature_dimension_stable(self):
        x=current_features(*self._feature_fixture(2));y=current_features(*self._feature_fixture(4));self.assertEqual(len(x),len(y))
    def _feature_fixture(self,n):
        ob,ct,op=fixture(deadlines=(30720,)*n,z=(1,)*n);return ob,op,ct
    def test_O_budget_kept_immutable(self):
        from r20_6g_tsn.structured_rl.contracts import load_settings
        self.assertEqual(load_settings()['opportunity']['depth'],4)
    def test_semantic_decode_roundtrip(self):
        row=read(OLD/'eval/7/dev-normal_A5.json')['decisions'][0];ob,ct,op=restore(row)
        self.assertEqual(canonical(ob),canonical(row['observation']));self.assertEqual(canonical(ct),canonical(row['context']));self.assertEqual(canonical(op),canonical(row['O']))

if __name__=='__main__':unittest.main()
