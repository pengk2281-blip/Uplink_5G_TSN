"""Post-run evidence checks; never perform additional policy updates."""
import unittest
from fractions import Fraction as F
from .common import *
from .analyze import ni, interval, tv

class EvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c=read(CONFIG);cls.a=read(OUT/'analysis.json');cls.b=read(OUT/'benchmark.json')
    def test_N1_preceded_training(self):
        self.assertTrue(read(OUT/'N1_review.json')['passed'])
        self.assertEqual(read(OUT/'N1_review.json')['policy_optimizer_steps'],0)
    def test_full_registered_matrix(self):
        for v in self.c['variants']:
            for s in self.c['seeds']:
                prefix=OUT/v/f'seed{s}'
                self.assertEqual(len(list(prefix.glob('eval*.json'))),18)
                self.assertTrue(read(prefix/'complete.json')['checkpoint_roundtrip'])
    def test_budget_no_extra_episode(self):
        for v in self.c['variants']:
            for s in self.c['seeds']:
                prefix=OUT/v/f'seed{s}';comp=read(prefix/'complete.json')
                self.assertEqual(comp['episodes'],6)
                self.assertEqual(len(read(prefix/'training.json')),6)
                self.assertEqual(len(list(prefix.glob('trajectory*.json'))),0 if v=='B5' else 6)
                self.assertEqual(len(list(prefix.glob('checkpoint*.pt'))),3)
    def test_actual_finite_updates(self):
        for v in self.c['variants']:
            for s in self.c['seeds']:
                for r in read(OUT/v/f'seed{s}'/'training.json'):
                    u=r['update'];self.assertNotEqual(u['policy_hash_before'],u['policy_hash_after'])
                    self.assertTrue(all(__import__('math').isfinite(q) for q in u['losses_mean']))
    def test_supervised_baselines_disable_rewards(self):
        for v in ('B5','B6'):
            for s in self.c['seeds']:
                self.assertTrue(all(not r['update']['reward_used'] for r in read(OUT/v/f'seed{s}'/'training.json')))
    def test_RL_uses_real_rewards(self):
        for v in ('B1','B2','B3F','B3','B4'):
            for s in self.c['seeds']:
                self.assertTrue(all(r['update']['reward_used'] for r in read(OUT/v/f'seed{s}'/'training.json')))
    def test_matched_updates_and_exposures(self):
        for s in self.c['seeds']:
            cc=[read(OUT/v/f'seed{s}'/'complete.json') for v in ('B4','B5','B6')]
            self.assertEqual(len({r['optimizer_steps'] for r in cc}),1)
            self.assertEqual(len({r['teacher_exposures'] for r in cc}),1)
    def test_guidance_schedule_bound(self):
        for v in ('B3','B4'):
            for s in self.c['seeds']:
                values=[r['update']['lambda_guide'] for r in read(OUT/v/f'seed{s}'/'training.json')]
                self.assertEqual(values[0],1.);self.assertAlmostEqual(values[-1],.2)
                self.assertTrue(all(b<a for a,b in zip(values,values[1:])))
    def test_full_flush_and_denominator(self):
        for p in OUT.glob('*/seed*/eval*.json'):
            r=read(p);m=r['metrics'];self.assertTrue(r['full_FLUSH'])
            self.assertEqual(sum(q['N'] for q in m['flows']),m['generated'])
            self.assertEqual(sum(q['M'] for q in m['flows']),m['generated']-m['on_time'])
            self.assertGreater(m['final_release_tick'],m['accounting_tick'])
    def test_hard_masks_zero_error(self):
        for r in self.a['structural_errors']:
            if r['variant']!='B1':
                self.assertEqual(r['H_errors'],0);self.assertEqual(r['critical_errors'],0)
    def test_no_student_exact_calls(self):
        for p in OUT.glob('*/seed*/eval*.json'):
            self.assertEqual(read(p)['student_online_exact_calls'],0)
        self.assertEqual(self.b['exact_O_online_student_calls'],0)
    def test_BC_no_own_training_sample(self):
        for r in self.a['training_costs']:
            if r['variant']=='B5':self.assertEqual(r['own_N_env'],0)
    def test_ni_boundary_and_failure(self):
        ref=dict(on_time_ratio=.9,average_excess=0.,worst_flow_miss=.1,time_excess=0.,satisfied_ratio=1.)
        self.assertTrue(ni(ref,ref,self.c))
        row=dict(ref,on_time_ratio=.889);self.assertFalse(ni(row,ref,self.c))
        row=dict(ref,time_excess=.00011);self.assertFalse(ni(row,ref,self.c))
    def test_interval_degenerate(self):
        self.assertEqual(interval([0,0,0])['CI95'],[0,0])
    def test_distribution_shift_not_zeroed(self):
        self.assertEqual(tv({'a':1},{'b':1}),1)
        self.assertEqual(tv({'a':1},{'a':10}),0)
    def test_three_seed_analysis_not_packet_pseudoreplication(self):
        self.assertEqual(len(self.a['sample_efficiency']),21)
        self.assertEqual(len(self.a['seed_stability']),21)
        self.assertEqual(len(self.a['non_inferiority']),42)
    def test_no_gate_upgrade(self):
        self.assertFalse(self.a['G8']);self.assertFalse(self.a['Stage8C5_allowed']);self.assertFalse(self.a['V3_allowed'])
    def test_history_and_preregistered_sources(self):self.assertEqual(integrity(),[])
    def test_C1_identity_repair_preserves_original_and_no_updates(self):
        r=read(OUT/'C1_original_contract_check.json')
        self.assertTrue(r['legacy_contract']);self.assertTrue(r['reported_N_M_restored'])
        self.assertEqual([F(z) for z in r['Z']],[F(11,5),F(2),F(2)])
        self.assertEqual(r['policy_updates'],0);self.assertFalse(r['admission_criteria_changed'])
        self.assertEqual(len(self.b['core_C1']),21);self.assertEqual(len(r['rows']),21)

def main():
    from io import StringIO
    stream=StringIO();suite=unittest.defaultTestLoader.loadTestsFromTestCase(EvidenceTests)
    r=unittest.TextTestRunner(stream=stream,verbosity=2).run(suite)
    modules=['r20_6g_tsn.research.stage8c3c.test_structured',
             'r20_6g_tsn.research.stage8c4g.test_structure',
             'r20_6g_tsn.tests.test_event_contract',
             'r20_6g_tsn.tests.test_deadline_metrics',
             'r20_6g_tsn.tests.test_radio_cqf_events',
             'r20_6g_tsn.tests.test_resource_budget']
    logs=[]
    for module in modules:
        out=StringIO();rr=unittest.TextTestRunner(stream=out,verbosity=1).run(unittest.defaultTestLoader.loadTestsFromName(module))
        logs.append(dict(module=module,tests=rr.testsRun,passed=rr.wasSuccessful(),failures=len(rr.failures),errors=len(rr.errors),log=out.getvalue()))
    write('N2_tests.json',dict(new_tests=r.testsRun,passed=r.wasSuccessful() and all(q['passed'] for q in logs),
        failures=len(r.failures)+sum(q['failures'] for q in logs),errors=len(r.errors)+sum(q['errors'] for q in logs),
        log=stream.getvalue(),regressions=logs,fresh_regression_tests=sum(q['tests'] for q in logs),
        full_inventory_executed=False,additional_optimizer_steps=0))
    print(stream.getvalue(),flush=True)
    print('Fresh regressions',[(q['module'],q['tests'],q['passed']) for q in logs],flush=True)
    if not r.wasSuccessful() or not all(q['passed'] for q in logs):raise SystemExit(2)

if __name__=='__main__':main()
