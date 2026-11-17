import io
import unittest
from dataclasses import replace
from fractions import Fraction as F
from .common import *
from .audit import scale_scenarios, stable_winner, local_signature, predictability
from ..stage8c3c.test_structured import fixture, MODEL
from ..stage8c4n.structure import safety
from ..stage8c4n.analyze import ni
from ..stage8c4h.replay import tape

def met(x):return dict(on_time_ratio=.8,average_excess=x,worst_flow_miss=.2,time_excess=0.,satisfied_ratio=.5)

class FinalAuditTests(unittest.TestCase):
    def setUp(self):self.c=read(CONFIG)
    def test_scale_coverage_not_selected_by_outcomes(self):
        ss=scale_scenarios(self.c)
        self.assertEqual([(s['N'],s['A']) for s in ss],[(2,1),(4,1),(4,2),(4,3),(8,2),(8,4),(8,6)])
    def test_contracts_and_template_tapes_unchanged(self):
        settings=__import__('r20_6g_tsn.structured_rl.contracts',fromlist=['load_settings']).load_settings()
        for s in scale_scenarios(self.c):
            lookup={q['flow_id']:q['contract'] for q in s['contracts']}
            self.assertEqual(len(s['contracts']),s['N'])
            for p in s['packets']:
                k=settings['contracts'][lookup[p['flow_id']]]
                self.assertEqual(p['deadline_duration_ticks'],k['deadline_ticks'])
                self.assertEqual(p['payload_bytes'],k['payload_bytes'])
                self.assertIn(p['packet_id'],s['private_TB_outcomes'])
    def test_local_signature_excludes_debt_not_structure(self):
        ob,ct,O=fixture()
        twin=replace(ob,flows=tuple(replace(v,Z=v.Z+2) for v in ob.flows))
        self.assertEqual(local_signature(ob,ct,O,MODEL),local_signature(twin,ct,O,MODEL))
        pp=tuple(replace(p,deadline=p.deadline+3840) for p in ob.packets)
        self.assertNotEqual(local_signature(ob,ct,O,MODEL),local_signature(replace(ob,packets=pp),ct,O,MODEL))
    def test_hard_safety_nested(self):
        ob,ct,_=fixture();v=safety(MODEL,ob,ct)
        self.assertTrue(any(v.mask));self.assertTrue(all(not m or h for m,h in zip(v.mask,v.h_mask)))
    def test_stable_switch_requires_both_CRN(self):
        self.assertEqual(stable_winner([dict(metrics=[met(.1),met(.11)])]*2,self.c),0)
        self.assertIsNone(stable_winner([dict(metrics=[met(.1),met(.11)]),dict(metrics=[met(.12),met(.11)])],self.c))
    def test_switch_margin_and_guardrails(self):
        self.assertIsNone(stable_winner([dict(metrics=[met(.1),met(.1005)])]*2,self.c))
        a=met(.1);a['worst_flow_miss']=.5
        self.assertIsNone(stable_winner([dict(metrics=[a,met(.11)])]*2,self.c))
    def test_NI_boundary(self):
        a=met(.1);b=met(.1);a['time_excess']=.0001
        self.assertTrue(ni(a,b,self.c));a['time_excess']=.000101;self.assertFalse(ni(a,b,self.c))
    def test_no_label_no_predictability_claim(self):
        self.assertIsNone(predictability([])['accuracy'])
    def test_CRN_preserves_begun_unconsumed_attempt(self):
        class P:attempt_count=1
        class O:_outcomes={'p':(True,False)};consumed={}
        class S:outcomes=O();packets={'p':P()};scenario_id='diagnostic'
        self.assertEqual(tape(S(),1)['p'][0],True)
    def test_frozen_budget_and_no_policy_updates(self):
        self.assertEqual(self.c['training_updates'],0);self.assertEqual(self.c['seeds'],[42,7,19])
        self.assertEqual(self.c['state_pairs']['max_pairs_per_config'],2)
        self.assertEqual(self.c['checkpoint'],6)
    def test_migration_runtime_boundary(self):
        from ...check_migration import assess_readiness
        r=assess_readiness();self.assertTrue(r['preparation_valid']);self.assertEqual(r['errors'],[])
    def test_historical_protected_sources(self):
        from ..stage8c4n.common import integrity as old
        self.assertEqual(old(),[])

def main():
    stream=io.StringIO();result=unittest.TextTestRunner(stream=stream,verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(FinalAuditTests))
    regressions=[]
    for name in ('r20_6g_tsn.research.stage8c3c.test_structured','r20_6g_tsn.research.stage8c4g.test_structure'):
        s=io.StringIO();r=unittest.TextTestRunner(stream=s).run(unittest.defaultTestLoader.loadTestsFromName(name))
        regressions.append(dict(module=name,tests=r.testsRun,passed=r.wasSuccessful(),log=s.getvalue()))
    data=dict(tests=result.testsRun,passed=result.wasSuccessful() and all(q['passed'] for q in regressions),
        log=stream.getvalue(),fresh_regression_tests=sum(q['tests'] for q in regressions),regressions=regressions,policy_updates=0,full_inventory_executed=False)
    write('tests.json',data);print(stream.getvalue());print([(q['module'],q['tests'],q['passed']) for q in regressions],flush=True)
    if not data['passed']:raise SystemExit(2)

if __name__=='__main__':main()
