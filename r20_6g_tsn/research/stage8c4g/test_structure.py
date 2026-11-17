import unittest
from dataclasses import replace
from fractions import Fraction as F
from copy import deepcopy
from r20_6g_tsn.structured_rl.opportunity import JointOpportunity,OpportunityBudgetError
from r20_6g_tsn.structured_rl.contracts import load_settings
from r20_6g_tsn.research.stage8c3c.test_structured import fixture
from rl_training.stage8c4f_approximator import MODEL,public_state,np
from rl_training.stage8c4g_residual import Fit
from .exact import ExactOpportunity,identical,calendar_after
from .structure import graph,isolated,analytical,coordinate_bounds,certified_action
from .common import *

class ExactTests(unittest.TestCase):
    def test_all_saved_coordinates(self):self.assertTrue(read(OUT/'structure_audit.json')['Fraction_coordinate_identity'])
    def test_idle_denominator(self):
        ob,ct,op=fixture(deadlines=(80640,80640));self.assertTrue(identical(op,ExactOpportunity(MODEL).calculate(ob,ct)))
    def test_retry_at_limit(self):
        ob,ct,op=fixture(deadlines=(30720,61440),attempts=(1,0));self.assertTrue(identical(op,ExactOpportunity(MODEL).calculate(ob,ct)))
    def test_big_F(self):
        ob,ct,op=fixture(deadlines=(245760,)*8,z=(1,)*8);self.assertTrue(identical(op,ExactOpportunity(MODEL).calculate(ob,ct)))
    def test_probability_exact(self):
        ob,ct,_=fixture(deadlines=(61440,61440));m=replace(MODEL,tb_failure_probability=F(1,7))
        self.assertTrue(identical(JointOpportunity(m).calculate(ob,ct),ExactOpportunity(m).calculate(ob,ct)))
    def test_fraction_no_float(self):
        ob,ct,_=fixture();op=ExactOpportunity(MODEL).calculate(ob,ct)
        self.assertTrue(all(isinstance(v,F) for row in op.X+op.U for v in row))
    def test_feedback_pending(self):
        ob,ct,_=fixture();pp=replace(ob.packets[0],feedback_pending=True);oo=replace(ob,packets=(pp,*ob.packets[1:]),candidate_ids=tuple(c.packet_id for c in ct.candidates[1:]));cc=replace(ct,candidates=ct.candidates[1:])
        self.assertTrue(identical(JointOpportunity(MODEL).calculate(oo,cc),ExactOpportunity(MODEL).calculate(oo,cc)))
    def test_stale(self):
        ob,ct,_=fixture()
        with self.assertRaises(ValueError):ExactOpportunity(MODEL).calculate(ob,replace(ct,tick=ct.tick+1))
    def test_node_limit(self):
        ob,ct,_=fixture();s=deepcopy(load_settings());s['opportunity']['max_nodes']=1
        with self.assertRaises(OpportunityBudgetError):ExactOpportunity(MODEL,s).calculate(ob,ct)
    def test_all_scaling_exact(self):self.assertEqual(len(read(OUT/'scaling.json')['rows']),24)
    def test_fast_calendar_identical_at_late_tick(self):
        tick=MODEL.ticks_per_ms*1000+7688;last=tick+2*MODEL.calendar_period_ticks
        self.assertEqual(tuple(calendar_after(MODEL,tick,last)),tuple(q for q in MODEL.opportunities(last) if q.start_tick>=tick))

class BoundaryTests(unittest.TestCase):
    def test_full_deadline_end_kept(self):
        ob,ct,op=fixture(deadlines=(19200,19200),L=1);ops=tuple(q for q in MODEL.opportunities(19200) if q.start_tick>=ct.tick)[:1];s=public_state(ob,ct,window_override=ops)
        self.assertTrue(identical(op,analytical(MODEL,ob,ct,s,ops)))
    def test_availability_corner(self):
        ob,ct,op=fixture(deadlines=(80640,92160),classes=('A','B'),z=(1,1),y=(61440,0),first=(19200,None),generations=(49920,61440),origin=61440,L=1)
        ops=tuple(q for q in MODEL.opportunities(92160) if q.start_tick>=ct.tick)[:1];s=public_state(ob,ct,window_override=ops)
        self.assertTrue(identical(op,analytical(MODEL,ob,ct,s,ops)))
    def test_no_incorrect_terminal_bypass(self):
        ob,ct,_=fixture(deadlines=(245760,245760));s=public_state(ob,ct);self.assertIsNone(analytical(MODEL,ob,ct,s))
    def test_terminal_precondition_enforced(self):
        ob,ct,_=fixture(deadlines=(245760,245760))
        with self.assertRaises(ValueError):ExactOpportunity(MODEL).calculate(ob,ct,terminal_only=True)
    def test_four_errors_fixed(self):self.assertTrue(all(m['prior_four_errors_fixed'] for m in read(OUT/'audit.json')['models']))
    def test_bounds_no_violations(self):self.assertEqual(read(OUT/'structure_audit.json')['bounds_violations'],0)
    def test_zero_weight_not_strict_winner(self):
        ob,ct,_=fixture(deadlines=(61440,61440),z=(0,0));s=public_state(ob,ct)
        a,_=certified_action(ob,s,coordinate_bounds(MODEL,ob,ct,s));self.assertIsNone(a)
    def test_decomposition_identity(self):self.assertTrue(all(d['decomposition_max_roundoff']<1e-10 for d in read(OUT/'audit.json')['decomposition']))
    def test_local_window_unchanged(self):
        ob,ct,_=fixture(deadlines=(19200,245760));s=public_state(ob,ct);p=isolated(MODEL,ob,ct,s)
        self.assertEqual(len(p),len(s['action_ids']));self.assertTrue(all(len(r)==len(ob.flows) for r in p))

class GraphAndFitTests(unittest.TestCase):
    def test_no_observed_missing_edge(self):self.assertEqual(read(OUT/'structure_audit.json')['graph_false_negative'],0)
    def test_graph_debt_invariant(self):
        ob,ct,_=fixture();oo=replace(ob,flows=tuple(replace(v,Z=F(1000),Y=F(100) if v.Y is not None else None) for v in ob.flows));self.assertEqual(graph(MODEL,ob,ct),graph(MODEL,oo,ct))
    def test_shared_opportunity_edge(self):
        ob,ct,_=fixture();self.assertEqual(graph(MODEL,ob,ct)['direct'][0][1],1)
    def test_model_permutation(self):self.assertTrue(all(v['permutation'] for v in read(OUT/'model_integrity.json')))
    def test_saved_supervised_equal(self):self.assertTrue(all(v['save_load_equal'] for v in read(OUT/'model_integrity.json')))
    def test_model_debt_invariant(self):self.assertTrue(all(v['O_debt_invariant'] for v in read(OUT/'model_integrity.json')))
    def test_label_free_forward(self):
        r=read(OUT/'dataset.json')['core'][4];r.pop('target');r.pop('G');fit=Fit.load(OUT/'full_supervised_diagnostic.pt',[r]);p=fit.predict([r])[r['id']];self.assertTrue(np.isfinite(p).all())
    def test_cross_validation_no_geometry_leak(self):
        c=read(OUT/'comparison.json');self.assertTrue(all(f['geometry_overlap']==0 and not(set(f['train_groups'])&set(f['valid_groups'])) for r in c['results'] for f in r['fits']))
    def test_no_policy_or_V2(self):
        r=read(OUT/'entry.json');self.assertEqual(r['policy_updates'],0);self.assertFalse(r['certification_semantic_access']);self.assertFalse(r['V2_generated'])
    def test_fallback_label_free(self):self.assertTrue(all(t['actual_forward_labels_absent'] for r in read(OUT/'timing.json')['results'] for t in r['rows']))
    def test_history_unchanged(self):self.assertEqual(changes(),[])

if __name__=='__main__':unittest.main()
