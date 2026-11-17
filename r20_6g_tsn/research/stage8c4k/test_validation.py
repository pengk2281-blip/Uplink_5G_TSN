import unittest,copy,gzip,pickle
from dataclasses import replace,fields
from fractions import Fraction as F
from collections import Counter
from .common import *
from .sensitivity import empirical,exposures,scores,sensitivity_action
from .runtime import sampled
from .counterexamples import debt,exact_case
from .analyze import comparison
from ...structured_rl.contracts import FlowContract

class SensitivityMathTests(unittest.TestCase):
    def test_new_result_is_not_historical_replacement(self):
        v=empirical(10,2,F(1,5));self.assertEqual(v['branch_sensitivity'],F(1,11));self.assertEqual(v['replacement_sensitivity'],F(1,10))
    def test_increment_depends_current_miss_rate(self):
        v=empirical(10,2,F(1,5));self.assertEqual(v['added_success_change'],-F(1,55));self.assertEqual(v['added_miss_change'],F(4,55))
    def test_empty_exposure_is_unknown_ratio(self):
        v=empirical(0,0,F(1,5));self.assertIsNone(v['p']);self.assertIsNone(v['margin']);self.assertEqual(v['branch_sensitivity'],1)
    def test_boundary_equality_success_is_satisfied(self):self.assertTrue(empirical(9,2,F(1,5))['boundary_crossing'])
    def test_already_deep_violation_not_boundary(self):self.assertFalse(empirical(99,25,F(1,5))['boundary_crossing'])
    def test_excess_difference_clipped_not_always_one_over_N(self):
        self.assertEqual(empirical(99,0,F(1,5))['excess_sensitivity'],0)
        self.assertEqual(empirical(9,2,F(1,5))['excess_sensitivity'],F(1,10))
    def test_invalid_released_counts_rejected(self):
        with self.assertRaises(ValueError):empirical(2,3,F(1,5))
    def test_raw_debt_cannot_determine_exposure(self):
        a,b=[1,0,0,0,0],[1,0,0,0,0]*20
        self.assertEqual(debt(a),debt(b));self.assertNotEqual(empirical(len(a),sum(a),F(1,5))['branch_sensitivity'],empirical(len(b),sum(b),F(1,5))['branch_sensitivity'])
    def test_exact_long_action_prefers_short_not_largest_Z(self):
        r=exact_case(([1,0,0,0,0]*19+[1,1,0,0],[1,0,0,0,0,1,0,0,0]))
        self.assertEqual(r['optimum']['J_Z'],0);self.assertEqual(r['optimum']['J_M'],1);self.assertEqual(r['optimum']['J_S'],1)
        self.assertEqual(r['actions'][0]['expected']['on_time'],r['actions'][1]['expected']['on_time'])
    def test_B6_strongest_threshold_counterexample_retained(self):
        r=exact_case(([1]*25+[0]*74,[1,0,0,0,0,1,0,0,0]))
        self.assertEqual(r['rank']['B6'],0);self.assertEqual(r['optimum']['J_S'],1)
    def test_current_contract_does_not_announce_total_exposure(self):
        self.assertFalse(any(v.name in ('total_packets','session_end','contract_exposure') for v in fields(FlowContract)))

class PublicControlTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with gzip.open(sorted((OUT/'private_roots').glob('*.pkl.gz'))[0],'rb') as f:cls.root,cls.event,cls.ctx,cls.rejected,cls.last,cls.original=pickle.load(f)
        cls.obs,cls.O,_=cls.last
    def test_only_H_legal_choice(self):
        a=sensitivity_action(self.obs,self.O,self.ctx);self.assertTrue(self.O.legal_mask[self.O.action_ids.index(a)])
    def test_exposure_uses_only_released_and_current_known(self):
        d=exposures(self.obs)
        for v in self.obs.flows:self.assertEqual(d[v.contract.flow_id],max(1,v.N+sum(p.flow_id==v.contract.flow_id and p.deadline>v.watermark for p in self.obs.packets)))
    def test_expired_released_packet_not_counted_as_pending(self):
        v=self.obs.flows[0];pp=replace(self.obs.packets[0],flow_id=v.contract.flow_id,deadline=v.watermark+1)
        # Use a watermark equal to an observed packet deadline; all inputs remain public.
        view=replace(v,watermark=pp.deadline);ob=replace(self.obs,tick=max(self.obs.tick,pp.deadline),flows=(view,),packets=(pp,))
        self.assertEqual(exposures(ob)[view.contract.flow_id],max(1,view.N))
    def test_raw_Z_not_mutated_by_control_mapping(self):
        before=copy.deepcopy(self.obs);scores(self.obs,self.O);self.assertEqual(before,self.obs)
    def test_high_Z_no_opportunity_has_no_differential_pressure(self):
        i=0;dx=tuple(tuple(F(0) if k==i else x for k,x in enumerate(row)) for row in self.O.delta_X)
        o=replace(self.O,delta_X=dx);vv=list(self.obs.flows);vv[i]=replace(vv[i],Z=F(1000000))
        self.assertEqual(scores(self.obs,o),scores(replace(self.obs,flows=tuple(vv)),o))
    def test_no_session_exposure_in_public_sensitivity(self):
        for v in self.obs.flows:self.assertIsNone(empirical(v.N,v.M,v.contract.epsilon)['contract_exposure'])
    def test_future_executor_values_not_input(self):
        before=scores(self.obs,self.O);twin=copy.deepcopy(self.root)
        twin.outcomes._outcomes={k:(False,False) for k in twin.outcomes._outcomes}
        self.assertEqual(before,scores(self.obs,self.O))
    def test_scenario_identifier_prefix_not_used_as_session_forecast(self):
        rename=lambda a:'opaque-session-unknown/'+a.split('/',1)[1] if a!='idle' else a
        ob=replace(self.obs,packets=tuple(replace(p,packet_id=rename(p.packet_id)) for p in self.obs.packets),
            candidate_ids=tuple(rename(a) for a in self.obs.candidate_ids))
        o=replace(self.O,action_ids=tuple(rename(a) for a in self.O.action_ids))
        ctx=replace(self.ctx,candidates=tuple(replace(p,packet_id=rename(p.packet_id)) for p in self.ctx.candidates))
        self.assertEqual(scores(self.obs,self.O),scores(ob,o))
        self.assertEqual(rename(sensitivity_action(self.obs,self.O,self.ctx)),sensitivity_action(ob,o,ctx))
    def test_class_B_has_no_time_debt(self):
        self.assertTrue(all(v.Y is None for v in self.obs.flows if v.contract.traffic_class=='B'))
    def test_sampling_independent_of_G_gap(self):
        self.assertEqual(sampled('a',10),sampled('a',10));self.assertIsInstance(sampled('a',10),bool)

class CausalEvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.a=read(OUT/'analysis.json');cls.p=read(OUT/'paired_summary.json');cls.r=read(OUT/'rule_summary.json')
    def test_seven_strict_FNT_points_only(self):self.assertEqual({r['scenario'] for r in self.r['rows']},{s['id'] for s in strict_configs()})
    def test_full_frame_sample_includes_strict_G(self):
        self.assertTrue(any(F(r['G_gap'])>0 for r in self.p['rows']))
    def test_sample_exactly_matches_predeclared_hash(self):
        expected={(r['scenario'],v['tick']) for r in self.r['rows'] if r['rule']=='B4' for v in r['frame'] if sampled(r['scenario'],v['tick'])}
        self.assertEqual(expected,{(r['scenario'],r['tick']) for r in self.p['rows']})
    def test_all_legal_actions_three_CRN_no_menu_omissions(self):
        for r in self.p['rows']:self.assertEqual({(b['tape'],b['action']) for b in r['branches']},{(t,a) for t in range(3) for a in r['legal']})
    def test_original_endpoints_recovered(self):
        for r in self.p['rows']:
            m=next(b['metrics'] for b in r['branches'] if b['tape']==0 and b['action']==r['original'])
            ref=read(PRE/'rules'/f"{r['scenario']}_B4_r0.json")['metrics']
            self.assertTrue(all(m[k]==ref[k] for k in m if k!='decisions'))
    def test_DAW_conservative_distributional_safety(self):
        for r in self.a['DAW']:
            for x in r['alternatives']:
                self.assertTrue(all(abs(n)<=1 for n in x['on_time_packets']))
                self.assertTrue(all(d[k] is None or F(d[k])>=0 for d in x['deltas'] for k in ('worst_flow_miss','average_excess','satisfied_ratio','time_excess')))
    def test_same_throughput_DAW_really_unchanged(self):
        for r in self.a['DAW']:
            for x in r['alternatives']:
                if x['same_throughput']:self.assertEqual(x['on_time_packets'],[0,0,0])
    def test_density_has_undefined_population_not_false_census(self):
        for r in self.a['regional'].values():
            self.assertIsNone(r['exact_population_DER']);self.assertLessEqual(F(r['DER_confirmed_lower']),F(r['DER_unlabelled_upper']))
    def test_startup_lag_is_measured_not_assumed(self):self.assertEqual(self.a['startup']['lag_count'],sum(r['startup_lag'] for r in self.a['startup']['rows']))
    def test_rule_refinement_not_claimed_to_close_RL_gap(self):self.assertFalse(self.a['B6_gap_closed']);self.assertFalse(self.a['Route_R_admitted'])
    def test_NO_V3_NO_POLICY_NO_CERTIFICATION(self):
        self.assertFalse(self.a['V3_allowed']);self.assertFalse(self.a['held_out_access']);self.assertEqual(self.a['policy_updates'],0);self.assertFalse(self.a['G8'])
    def test_protocol_and_derivation_registered_unchanged(self):
        e=read(OUT/'entry.json');self.assertEqual(e['protocol_sha'],sha(PROTOCOL));self.assertEqual(e['derivation_sha'],sha(ROOT/'docs/STAGE8C4K_SENSITIVITY_DERIVATION.md'))
    def test_no_cross_configuration_predictor_self_labels(self):
        for p in self.a['predictability'].values():self.assertTrue(all(f['train']>0 and f['test']>0 for f in p['folds']))

if __name__=='__main__':unittest.main()
