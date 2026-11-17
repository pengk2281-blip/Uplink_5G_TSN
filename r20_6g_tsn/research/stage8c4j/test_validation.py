import unittest
from fractions import Fraction as F
from copy import deepcopy
from collections import Counter
from .common import *
from .grid import build,scenario,outcomes,H
from .runtime import Executor,metrics,selected_sample,margin_action
from .analyze import stable,taxonomy
from .capacity import certificate
from ...model.config import load_model_config
from ..stage8c4.common import public_scenario
from ..stage8c4h.runtime import LeanReportedSimulator
from ...structured_rl.contracts import make_contract

class GridAndCertificateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.g=read(OUT/'grid.json');cls.f=read(OUT/'feasibility.json')
    def test_exact_registered_grid(self):self.assertEqual(canonical(build()),canonical(self.g));self.assertEqual(len(self.g),51)
    def test_grid_not_V2(self):self.assertTrue(all(s['scope'].startswith('4J') for s in self.g))
    def test_count_phase_activation_factorial(self):
        self.assertEqual(Counter(s['activation'] for s in self.g),dict(continuous=33,**{'480':9,'640':9}))
    def test_business_contracts_unchanged(self):
        for s in self.g:
            for c in s['contracts']:
                v=make_contract(c['flow_id'],c['contract']);self.assertEqual(v.deadline,30720)
                self.assertEqual(v.epsilon,F(1,10) if c['contract']=='A' else F(1,5))
    def test_periodic_activation_not_future_packet_exposure(self):
        for s in self.g:
            for p in s['packets']:
                session=s['sessions'][p['flow_id']];self.assertLess(p['generation_tick'],session['end_tick'])
                self.assertGreaterEqual(p['generation_tick'],session['start_tick'])
    def test_short_session_counts(self):
        for s in self.g:
            if s['activation']!='continuous':self.assertEqual(s['packet_counts']['B2'],40 if s['activation']=='480' else 80)
    def test_CRN_reproducibility(self):
        s=self.g[0];self.assertEqual(outcomes(s,1),outcomes(s,1));self.assertNotEqual(outcomes(s,1),outcomes(s,2))
    def test_two_attempts_and_p_fixed(self):
        m=load_model_config(require_verified_gates=False);self.assertEqual(m.max_attempts,2);self.assertEqual(m.tb_failure_probability,F(1,10))
    def test_region_certificates_all_closed(self):self.assertEqual(self.f['counts'],dict(F=12,B=4,I=35))
    def test_Gamma_interval_order(self):
        for r in self.f['rows']:
            if r['Gamma_L'] is not None:self.assertLessEqual(F(r['Gamma_L']),F(r['Gamma_U']))
    def test_infeasible_needs_outer_not_policy_failure(self):
        for r in self.f['rows']:
            if r['region']=='I':self.assertTrue(any(v['excludes'] for v in r['outer']));self.assertLess(F(r['Gamma_U']),0)
    def test_rational_inner_weights_sum_one(self):
        for r in self.f['rows']:
            if r['inner']:
                for ws in r['inner']['weights']:self.assertEqual(sum(map(F,ws)),1);self.assertTrue(all(F(w)>=0 for w in ws))
    def test_inner_service_and_slack_independently_recomputed(self):
        for r in self.f['rows']:
            if not r['inner']:continue
            service={i:F(0) for i in r['packet_counts']}
            for region,ww in zip(r['inner']['regions'],r['inner']['weights']):
                for v,w in zip(region['vertices'],ww):
                    for i,x in zip(region['flows'],v):service[i]+=region['cohorts']*F(w)*F(x)
            self.assertEqual(service,{i:F(x) for i,x in r['inner']['expected_service'].items()})
    def test_availability_required_service_exceeds_mean_SLA(self):
        r=next(v for v in self.f['rows'] if v['id']=='4j-A2B0-aligned0-continuous')
        self.assertEqual(r['region'],'I');self.assertTrue(all(F(v['max_expected_miss'])<64 for v in r['availability_necessary'].values()))
    def test_class_A_two_tick_units(self):
        for r in self.f['rows']:
            # Bad phase loses the first UL; earliest delivery is 30720-1024.
            delay=29696 if r['phase']=='aligned1024' else 19200
            for v in r['availability_necessary'].values():
                self.assertEqual(v['L_ticks'],61440+delay-30720-1)
                self.assertEqual(F(v['pair_factor']),F(1,100))
    def test_phase_loss_is_not_SLA_relaxation(self):
        r=next(v for v in self.f['rows'] if v['id']=='4j-A1B0-aligned1024-continuous');self.assertEqual(r['region'],'I')
    def test_1280ms_denominator(self):self.assertTrue(all(s['horizon_ticks']==H for s in self.g))
    def test_packet_cqf_gate_spacing(self):
        m=load_model_config(require_verified_gates=False);ops=list(m.opportunities(61440))
        self.assertTrue(all(b.start_tick-a.start_tick>m.cqf_cycle_ticks for a,b in zip(ops,ops[1:])))

class ExecutorTests(unittest.TestCase):
    def test_frozen_kernel_and_public_projection_equivalence(self):
        s=scenario(1,1,'aligned0','continuous');s['packets']=[p for p in s['packets'] if p['generation_tick']<8*30720]
        cc,pp=public_scenario(s);m=load_model_config(require_verified_gates=False);tt=outcomes(s,0)
        a=LeanReportedSimulator(m,cc,tt,'B4',horizon=8*30720,mirror=True);b=Executor(m,cc,tt,'B4',horizon=8*30720)
        a.add_trace(pp);b.add_trace(pp);a.run();b.run();self.assertEqual(a.log,b.log);self.assertEqual(a.observer._flows,b.observer._flows)
    def test_no_class_A_time_is_absent(self):
        s=scenario(0,1,'aligned0','continuous');s['packets']=s['packets'][:2];cc,pp=public_scenario(s)
        sim=Executor(load_model_config(require_verified_gates=False),cc,outcomes(s,0),horizon=8*30720)
        sim.add_trace(pp);sim.run();self.assertIsNone(metrics(sim)['time_excess']);self.assertIsNone(metrics(sim)['flows'][0]['Y'])
    def test_all_fair_trace_and_TB_hashes(self):self.assertTrue(read(OUT/'rule_analysis.json')['fairness_hashes'])
    def test_main_matrix_exact_coverage(self):self.assertEqual(len(read(OUT/'rule_summary.json')),275)
    def test_simple_rule_same_16_points_three_tapes(self):self.assertEqual(len(read(OUT/'simple_summary.json')),48)
    def test_no_H_illegal_idle(self):
        self.assertTrue(all(r['physical_illegal_idle']==0 for r in read(OUT/'rule_summary.json') if r['rule']!='B0'))
    def test_full_flush_deadline_denominator(self):
        for r in read(OUT/'rule_summary.json'):
            m=r['metrics'];self.assertEqual(m['generated'],sum(v['N'] for v in m['flows']))
            self.assertEqual(m['misses'],sum(v['M'] for v in m['flows']));self.assertGreater(m['final_release_tick'],m['accounting_tick'])
    def test_sample_hash_immutable(self):
        self.assertEqual(selected_sample('x',100),selected_sample('x',100));self.assertIsInstance(selected_sample('x',100),bool)

class PairAndAdmissionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.p=read(OUT/'paired_summary.json');cls.a=read(OUT/'analysis.json')
    def test_sample_matches_full_frame(self):
        rr=read(OUT/'rule_summary.json');self.assertEqual(self.p['roots'],sum(len(r['roots']) for r in rr))
        self.assertEqual(self.p['roots'],sum(sum(v['sampled'] for v in r['sample_frame']) for r in rr))
    def test_all_legal_actions_three_tapes(self):
        for r in self.p['rows']:
            self.assertEqual({(b['tape'],b['action']) for b in r['branches']},{(t,a) for t in range(3) for a in r['legal']})
    def test_original_endpoint_replay_exact(self):self.assertEqual(self.a['original_endpoint_verified'],self.p['roots'])
    def test_prefix_preserved_only_root_intervention(self):self.assertTrue(all(r['prefix_preserved'] and not r['actor_future_access'] for r in self.p['rows']))
    def test_survey_not_falsely_census(self):
        self.assertTrue(all(v['exact_population_ELR'] is None for v in self.a['regional'].values()))
    def test_I_ALW_not_treated_zero(self):self.assertIsNone(self.a['regional']['I']['confirmed_ALW']);self.assertIsNone(self.a['regional']['I']['ELR_sample_HT'])
    def test_ELR_bounds_order(self):
        for v in self.a['regional'].values():self.assertLessEqual(F(v['ELR_lower']),F(v['ELR_unlabelled_upper']))
    def test_ALW_tradeoff_not_mislabelled_safe(self):
        for r in self.a['ALW']:
            for a in r['alternatives']:
                for d in a['deltas']:
                    self.assertGreaterEqual(F(d['on_time_ratio']),-F(1,100))
                    self.assertTrue(all(v is None or F(v)>=0 for k,v in d.items() if k!='on_time_ratio'))
    def test_predictor_trace_config_split(self):
        for p in self.a['sign_probe'].values():self.assertTrue(all(v['train']>0 and v['test']>0 for v in p['folds']))
    def test_FNT_is_not_RL_admission(self):
        self.assertGreater(read(OUT/'rule_analysis.json')['FNT_configs'],0)
        self.assertEqual(self.a['Stage8C5_allowed'],all(v is True for v in self.a['admissibility'].values()))
    def test_no_training_no_certification_no_G8(self):
        self.assertEqual(self.a['policy_updates'],0);self.assertFalse(self.a['held_out_access']);self.assertFalse(self.a['G8'])
    def test_new_protocol_and_grid_bindings(self):
        self.assertEqual(read(OUT/'entry.json')['protocol_sha'],sha(ROOT/'docs/STAGE8C4J_PROTOCOL.md'))
        self.assertEqual(read(OUT/'grid_manifest.json')['grid_sha'],sha(OUT/'grid.json'))

if __name__=='__main__':unittest.main()
