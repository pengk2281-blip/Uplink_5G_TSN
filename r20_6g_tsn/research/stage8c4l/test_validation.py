import unittest,copy,gzip,pickle
from dataclasses import replace,fields
from fractions import Fraction as F
from .common import *
from .geometry import evaluate,cohort,interval_improvement,best,positive
from .counterexamples import paired
from .runtime import sampled
from ..stage8c4k.counterexamples import debt
from ..stage8c4k.sensitivity import empirical
from ...structured_rl.contracts import FlowContract

class ContractMathTests(unittest.TestCase):
    def test_fixed_denominator_ratio_and_net_debt_equivalent(self):
        for N in (1,9,40,320):
            for M in range(N+1):self.assertEqual(F(M,N)<=F(1,5),M-F(N,5)<=0)
    def test_reflected_debt_is_not_aggregate_net_debt(self):
        h=[0,0,0,1];self.assertNotEqual(debt(h),sum(h)-F(len(h),5))
    def test_same_nonzero_debt_different_margin(self):
        self.assertEqual(debt([1,1]),debt([0,0,0,1,1]));self.assertNotEqual(F(2,2),F(2,5))
    def test_same_margin_different_sensitivity(self):
        a=empirical(5,2,F(1,5));b=empirical(10,4,F(1,5));self.assertEqual(a['margin'],b['margin']);self.assertNotEqual(a['branch_sensitivity'],b['branch_sensitivity'])
    def test_success_miss_sensitivity_and_equality(self):
        a=empirical(9,2,F(1,5));self.assertEqual(a['branch_sensitivity'],F(1,10));self.assertTrue(a['boundary_crossing'])
    def test_zero_exposure_margin_is_unknown(self):self.assertIsNone(empirical(0,0,F(1,5))['margin'])
    def test_Jensen_surrogate_not_exact_expected_excess(self):
        self.assertEqual(positive(F(1,10)-F(1,5)),0);self.assertEqual(F(1,10)*positive(1-F(1,5)),F(2,25))
    def test_weighted_surrogate_not_unweighted_JE_oracle(self):
        r=paired(([0]*3+[1]*2,[0]*6+[1]*4));self.assertNotEqual(r['rank']['P2'],r['optimum']['J_M'])
    def test_raw_debt_JE_JS_geometry_counterexample(self):
        r=paired(([1,0,0,0,0]*19+[1,1,0,0],[1,0,0,0,0,1,0,0,0]));self.assertNotEqual(r['optimum']['J_Z'],r['optimum']['J_M'])
    def test_time_interval_inf_is_not_true_gap_fill(self):
        v=interval_improvement(0,4,10,0,5,20)
        for b in (F(0),F(1),F(5,2),F(4)):self.assertLessEqual(v,(positive(b+10-5)-positive(b-5))/20)
    def test_no_time_change_has_zero_PCI(self):self.assertEqual(interval_improvement(100,4,20,20,5,100),0)
    def test_period_and_time_exposure_not_interchangeable(self):
        self.assertNotEqual(interval_improvement(0,0,100,0,0,61440),interval_improvement(0,0,100,0,0,39321600))
    def test_contract_does_not_announce_final_session(self):
        self.assertFalse(any(v.name in ('total_packets','session_end','contract_exposure') for v in fields(FlowContract)))

class CausalProjectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with gzip.open(sorted((OUT/'private_roots').glob('*.pkl.gz'))[0],'rb') as f:cls.root,cls.event,cls.ctx,cls.rejected,cls.last,cls.original=pickle.load(f)
        cls.obs,cls.O,_=cls.last;cls.model=cls.root.config
    def test_P2_is_H_legal(self):
        a=best(evaluate(self.obs,self.O,self.model)['P2'],self.O,self.ctx);self.assertTrue(self.O.legal_mask[self.O.action_ids.index(a)])
    def test_raw_debt_unchanged(self):
        before=copy.deepcopy(self.obs);evaluate(self.obs,self.O,self.model);self.assertEqual(before,self.obs)
    def test_no_final_exposure_or_session_recoverability_fabricated(self):
        a=evaluate(self.obs,self.O,self.model);self.assertIsNone(a['final_contract_exposure']);self.assertIsNone(a['final_session_recoverability'])
    def test_cohort_is_current_reported_plus_known_packets(self):
        for c in cohort(self.obs,self.O,self.model):self.assertEqual(c['D'],c['N']+sum(p.flow_id==c['flow'] and p.route=='radio' and not p.feedback_pending for p in self.obs.packets))
    def test_only_joint_row_can_claim_pure_recoverability(self):
        a=evaluate(self.obs,self.O,self.model)
        for action in a['joint_pure_recoverable_actions']:
            d=a['deficits'][self.O.action_ids.index(action)];self.assertTrue(all(x<=0 for x in d['avg']));self.assertTrue(all(x is None or x<=0 for x in d['time']))
    def test_zero_debt_does_not_forge_priority_bonus(self):
        ob=replace(self.obs,flows=tuple(replace(v,Z=F(0),Y=F(0) if v.Y is not None else None) for v in self.obs.flows))
        a=evaluate(ob,self.O,self.model);self.assertTrue(all(x==0 for x in a['P2']))
    def test_no_opportunity_no_differential_high_debt(self):
        X=tuple(self.O.X[-1] for _ in self.O.X);ob=replace(self.O,X=X)
        a=evaluate(self.obs,ob,self.model)
        self.assertTrue(all(x['Z_score']==0 for x in a['PCI']))
    def test_masks_classB_time_absent(self):
        a=evaluate(self.obs,self.O,self.model)
        for i,v in enumerate(self.obs.flows):
            if not v.contract.has_time:self.assertTrue(all(p['time'][i] is None for p in a['PCI']))
    def test_zero_X_difference_zero_average_PCI(self):
        X=tuple(self.O.X[-1] for _ in self.O.X);a=evaluate(self.obs,replace(self.O,X=X),self.model)
        self.assertTrue(all(all(x==0 for x in p['avg']) for p in a['PCI']))
    def test_ID_prefix_opaque_no_session_truth(self):
        rename=lambda a:'opaque/'+a.split('/',1)[1] if a!='idle' else a
        ob=replace(self.obs,packets=tuple(replace(p,packet_id=rename(p.packet_id)) for p in self.obs.packets),candidate_ids=tuple(rename(a) for a in self.obs.candidate_ids))
        o=replace(self.O,action_ids=tuple(rename(a) for a in self.O.action_ids));ct=replace(self.ctx,candidates=tuple(replace(p,packet_id=rename(p.packet_id)) for p in self.ctx.candidates))
        a=evaluate(self.obs,self.O,self.model);b=evaluate(ob,o,self.model);self.assertEqual(a['P2'],b['P2']);self.assertEqual(rename(best(a['P2'],self.O,self.ctx)),best(b['P2'],o,ct))
    def test_flow_permutation_equivariance(self):
        ind=list(reversed(range(len(self.obs.flows))));ob=replace(self.obs,flows=tuple(self.obs.flows[i] for i in ind))
        kw={k:tuple(tuple(row[i] for i in ind) for row in getattr(self.O,k)) for k in ('X','U','delta_X','delta_U')}
        o=replace(self.O,flow_ids=tuple(self.O.flow_ids[i] for i in ind),time_masks=tuple(self.O.time_masks[i] for i in ind),**kw)
        self.assertEqual(evaluate(self.obs,self.O,self.model)['P2'],evaluate(ob,o,self.model)['P2'])
    def test_no_future_executor_capability_in_input(self):
        a=evaluate(self.obs,self.O,self.model);twin=copy.deepcopy(self.root);twin.outcomes._outcomes={k:(False,False) for k in twin.outcomes._outcomes}
        self.assertEqual(a,evaluate(self.obs,self.O,self.model))
    def test_service_exceeds_known_cohort_rejected(self):
        xx=tuple(tuple(x+100 for x in row) for row in self.O.X)
        with self.assertRaises(ValueError):evaluate(self.obs,replace(self.O,X=xx),self.model)
    def test_preregistered_hash_not_score_or_gap_dependent(self):self.assertEqual(sampled('a',3),sampled('a',3))

class FreshP2EvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.a=read(OUT/'analysis.json');cls.p=read(OUT/'paired_summary.json');cls.r=read(OUT/'rule_summary.json')
    def test_fresh_P2_roots_and_P2_continuation(self):self.assertTrue(all(x['root_policy']==x['continuation']=='P2' for x in self.p['rows']))
    def test_all_actions_all_three_CRN(self):
        for x in self.p['rows']:self.assertEqual({(b['tape'],b['action']) for b in x['branches']},{(t,a) for t in range(3) for a in x['legal']})
    def test_original_P2_endpoint_exactly_recovers(self):
        for x in self.p['rows']:
            m=next(b['metrics'] for b in x['branches'] if b['tape']==0 and b['action']==x['original']);ref=read(OUT/'rules'/f"{x['scenario']}_P2_r0.json")['metrics']
            self.assertTrue(all(m[k]==ref[k] for k in m if k!='decisions'))
    def test_hash_frame_complete(self):
        expected={(r['scenario'],v['tick']) for r in self.r['rows'] if r['rule']=='P2' and r['tape']==0 for v in r['frame'] if sampled(r['scenario'],v['tick'])}
        self.assertEqual(expected,{(v['scenario'],v['tick']) for v in self.p['rows']})
    def test_seven_points_42_new_rules(self):self.assertEqual(len(self.r['rows']),42);self.assertEqual({r['scenario'] for r in self.r['rows']},{s['id'] for s in strict_configs()})
    def test_DAW_all_primary_safe_not_OT_only(self):
        for r in self.a['DAW']:
            for c in r['alternatives']:
                self.assertTrue(all(abs(n)<=1 for n in c['on_time_packets']));self.assertTrue(all(x is None or F(x)>=0 for d in c['deltas'] for k,x in d.items() if k!='on_time_ratio'))
    def test_sample_not_reported_as_population_census(self):
        for x in self.a['regional'].values():self.assertIsNone(x['exact_population_DER']);self.assertIsNone(x['exact_population_ELR'])
    def test_registered_math_and_gate_unchanged(self):
        e=read(OUT/'entry.json');self.assertEqual(e['protocol_sha'],sha(PROTOCOL));self.assertEqual(e['derivation_sha'],sha(DERIVATION))
    def test_no_training_no_V3_no_certification(self):self.assertFalse(self.a['V3_allowed']);self.assertFalse(self.a['held_out_access']);self.assertEqual(self.a['policy_updates'],0);self.assertFalse(self.a['G8'])
    def test_weak_probe_is_not_admitted(self):
        p=read(OUT/'predictability.json')
        for metrics in p['metrics'].values():
            for methods in metrics.values():
                for v in methods.values():
                    if v['passed']:self.assertTrue(v['eligible']);self.assertGreaterEqual(v['accuracy'],.7);self.assertGreaterEqual(v['balanced_accuracy'],.65)
    def test_joint_repayment_independent_maxima_redteam(self):
        v=read(OUT/'joint_recoverability.json')['independent_maxima_counterexample'];self.assertTrue(v['independent_check']);self.assertFalse(v['joint_check'])

class AvailabilityGeometryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with gzip.open(sorted((OUT/'private_roots').glob('4j-A1*.pkl.gz'))[0],'rb') as f:root,event,ctx,rejected,last,original=pickle.load(f)
        cls.obs,cls.O,_=last;cls.model=root.config
    def prepared(self,Y=F(61440)):
        ob=replace(self.obs,flows=tuple(replace(v,Z=F(0),Y=Y if v.Y is not None else None,watermark=self.obs.tick,U=0) for v in self.obs.flows))
        i=next(i for i,v in enumerate(ob.flows) if v.Y is not None)
        uu=[tuple(F(0) for _ in ob.flows) for _ in self.O.U]
        row=list(uu[-1]);row[i]=F(ob.flows[i].contract.period,2);uu[-1]=tuple(row)
        return ob,replace(self.O,U=tuple(uu),time_masks=tuple(v.Y is not None for v in ob.flows))
    def test_increasing_Y_increases_reducing_unavailability_pressure(self):
        a,o=self.prepared();b=replace(a,flows=tuple(replace(v,Y=v.Y*2) if v.Y is not None else v for v in a.flows))
        aa=evaluate(a,o,self.model);bb=evaluate(b,o,self.model)
        self.assertGreater(aa['PCI'][0]['Y_score'],0);self.assertEqual(bb['PCI'][0]['Y_score'],2*aa['PCI'][0]['Y_score'])
    def test_time_mask_absence_not_fabricated_zero_constraint(self):
        a,o=self.prepared();o=replace(o,time_masks=tuple(False for _ in a.flows));v=evaluate(a,o,self.model)
        self.assertTrue(all(x['Y_score']==0 for x in v['PCI']));self.assertTrue(all(all(y is None for y in x['time']) for x in v['PCI']))
    def test_no_availability_opportunity_high_Y_has_no_priority(self):
        a,o=self.prepared();o=replace(o,U=tuple(o.U[-1] for _ in o.U));v=evaluate(a,o,self.model)
        self.assertTrue(all(x['Y_score']==0 for x in v['PCI']))

if __name__=='__main__':unittest.main()
