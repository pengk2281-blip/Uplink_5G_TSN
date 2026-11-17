import unittest
from types import SimpleNamespace as NS
from fractions import Fraction as F
from dataclasses import replace,fields
from .grid import build,probability,E,H
from .runtime import ReleasedEstimator,AdaptiveScheduler,Executor,uniform,run
from .analyze import stable_keys,effect,KEYS,aggregate,classify
from .common import *
from ..stage8c4.common import public_scenario
from ..stage8c4h.runtime import LeanReportedSimulator
from ..stage8c4j.runtime import metrics
from ...model.config import load_model_config

class MechanismTests(unittest.TestCase):
    def test_grid_complete(self):
        ss=build();self.assertEqual(len(ss),15);self.assertEqual(len({s['id'] for s in ss}),15)
    def test_channel_bounds_not_contract_changes(self):
        for s in build():
            for c in public_scenario(s)[0]:
                self.assertEqual(c.epsilon,F(1,10) if c.traffic_class=='A' else F(1,5))
                if c.has_time:self.assertEqual(c.eta_time,F(1,10000))
    def test_exact_switch(self):
        s=build()[1];self.assertEqual(probability(s['regimes'],E[1]-1),F(1,20))
        self.assertEqual(probability(s['regimes'],E[1]),F(1,5))
    def test_tail_uses_last_regime(self):
        self.assertEqual(probability(build()[1]['regimes'],H+100),F(1,20))
    def test_prior(self):
        e=ReleasedEstimator();self.assertEqual(e.sliding,F(1,10));self.assertEqual(e.ewma,F(1,10))
    def test_released_feedback_only(self):
        e=ReleasedEstimator()
        with self.assertRaises(ValueError):e.update(NS(tick=4,feedback_history=(NS(tick=5,success=False),)))
    def test_exact_count(self):
        e=ReleasedEstimator();ctx=NS(tick=3,feedback_history=(NS(tick=1,success=False),NS(tick=2,success=True)))
        e.update(ctx);self.assertEqual(e.sliding,F(2,12));self.assertEqual(e.total,2)
    def test_no_reconsumption(self):
        e=ReleasedEstimator();ctx=NS(tick=2,feedback_history=(NS(tick=1,success=False),));e.update(ctx)
        before=(e.ewma,e.sliding,e.total);e.update(ctx);self.assertEqual(before,(e.ewma,e.sliding,e.total))
    def test_regression_rejected(self):
        e=ReleasedEstimator();e.update(NS(tick=2,feedback_history=(NS(tick=1,success=True),)))
        with self.assertRaises(ValueError):e.update(NS(tick=3,feedback_history=()))
    def test_window_capacity(self):
        e=ReleasedEstimator();e.update(NS(tick=100,feedback_history=tuple(NS(tick=i,success=False) for i in range(100))))
        self.assertEqual(len(e.window),64);self.assertEqual(e.sliding,F(65,74))
    def test_EWMA_numeric_bound(self):
        e=ReleasedEstimator();e.update(NS(tick=100,feedback_history=tuple(NS(tick=i,success=i%3==0) for i in range(100))))
        self.assertLessEqual(e.ewma.denominator,1000);self.assertTrue(0<=e.ewma<=1)
    def test_private_uniform_key(self):
        self.assertEqual(uniform('s',0,'p',1),uniform('s',0,'p',1))
        self.assertNotEqual(uniform('s',0,'p',1),uniform('s',0,'p',2))
    def test_physical_copy(self):
        m=load_model_config(require_verified_gates=False);b=replace(m,tb_failure_probability=F(1,5))
        for f in fields(m):
            if f.name!='tb_failure_probability':self.assertEqual(getattr(m,f.name),getattr(b,f.name))
        self.assertEqual(m.tb_failure_probability,F(1,10))
    def test_scheduler_has_no_regime_schedule(self):
        s=AdaptiveScheduler(None,load_model_config(require_verified_gates=False),'C2W')
        self.assertFalse(hasattr(s,'_regimes'));self.assertFalse(hasattr(s,'outcomes'));self.assertFalse(hasattr(s,'_specs'))
    def test_nominal_executor_equals_original(self):
        s=build()[0];s['horizon_ticks']=8*30720
        s['packets']=[p for p in s['packets'] if p['generation_tick']<s['horizon_ticks']]
        cc,pp=public_scenario(s);m=load_model_config(require_verified_gates=False)
        new=Executor(m,cc,s,0,'C0');new.add_trace(pp);new.run()
        tape={p.packet_id:tuple(uniform(s['id'],0,p.packet_id,a)*10>=2**64 for a in (1,2)) for p in pp}
        old=LeanReportedSimulator(m,cc,tape,horizon=s['horizon_ticks']);old.add_trace(pp);old.run()
        self.assertEqual(metrics(new),metrics(old))
        self.assertEqual([r['action'] for r in new.scheduler.audit],[r['action'] for r in old.scheduler.audit])
        self.assertEqual([(e['event'],e['tick'],e['priority']) for e in new.log],
                         [(e['event'],e['tick'],e['priority']) for e in old.log])
    def test_TX_start_locks_probability(self):
        s=build()[0];s['horizon_ticks']=4*30720;s['packets']=s['packets'][:2]
        s['regimes']=[dict(start=0,end=1,p='0'),dict(start=1,end=H,p='1')]
        cc,pp=public_scenario(s);sim=Executor(load_model_config(require_verified_gates=False),cc,s,0,'C0')
        sim.add_trace(pp);sim.run();self.assertTrue(sim.locked)
        for x in sim.locked:self.assertEqual(x['p'],F(1));self.assertFalse(x['success'])
    def test_decode_does_not_resample_after_switch(self):
        s=build()[0];s['horizon_ticks']=4*30720;s['packets']=s['packets'][:1]
        cc,pp=public_scenario(s);m=load_model_config(require_verified_gates=False)
        baseline=Executor(m,cc,s,0,'C0');baseline.add_trace(pp);baseline.run()
        start=baseline.locked[0]['tick']
        # Force success at transmission and failure after it; decode must keep success.
        s['regimes']=[dict(start=0,end=start+1,p='0'),dict(start=start+1,end=H,p='1')]
        sim=Executor(m,cc,s,0,'C0');sim.add_trace(pp);sim.run()
        x=sim.locked[0];self.assertEqual(x['tick'],start);self.assertTrue(x['success'])
        self.assertTrue(sim.packets[x['packet']].attempts[0].success)
    def test_preserved_uniforms_and_no_H_violation(self):
        r=read(OUT/'analysis.json');self.assertTrue(all(x['identical_trace_uniforms'] and x['H_violations']==0 for x in r['behavior']))
    def test_matrix(self):self.assertEqual(read(OUT/'run_summary.json')['replays'],225)
    def test_traffic_truth_equivalence(self):
        a=read(OUT/'analysis.json');traffic={s['id'] for s in read(OUT/'grid.json') if s['factor'].startswith('traffic')}
        self.assertTrue(all(r['action_changes_vs_C0']==0 for r in a['behavior'] if r['scenario'] in traffic and r['controller']=='C1'))
    def test_signed_negative_gap(self):
        self.assertEqual(effect({'average_excess':F(1,10)},{'average_excess':F(1,5)},'average_excess'),-F(1,10))
    def test_zero_is_not_stable_gain(self):self.assertEqual(stable_keys({k:[F(0)]*3 for k in KEYS}),[])
    def test_opposite_CRN_rejected(self):
        d={k:[F(0)]*3 for k in KEYS};d['worst_flow_miss']=[F(1,10),F(-1,10),F(1,10)]
        self.assertEqual(stable_keys(d),[])
    def test_OT_safety_gate(self):
        d={k:[F(0)]*3 for k in KEYS};d['worst_flow_miss']=[F(1,10)]*3;d['on_time_ratio']=[-F(2,100)]*3
        self.assertEqual(stable_keys(d),[])
    def test_cross_constraint_safety_gate(self):
        d={k:[F(0)]*3 for k in KEYS};d['worst_flow_miss']=[F(1,10)]*3;d['time_excess']=[-F(1,10)]*3
        self.assertEqual(stable_keys(d),[])
    def test_empty_stat_is_NA(self):self.assertIsNone(aggregate([])['mean'])
    def test_nearest_regime_diagnostic(self):self.assertEqual(classify(F(19,100)),F(1,5))
    def test_heldout_and_training_absent(self):
        r=read(OUT/'analysis.json');self.assertEqual(r['policy_updates'],0);self.assertFalse(r['held_out_access'])
        self.assertFalse(r['V3_allowed']);self.assertFalse(r['G8'])
    def test_nonzero_probability_sensitivity_not_action_gain(self):
        r=read(OUT/'structure_audit.json')['totals']
        self.assertGreater(r['g_values_changed'],0)
        self.assertEqual(r['rank_sign_changes'],0);self.assertEqual(r['mask_changes'],0)
    def test_history_probe_disjoint_and_not_admission(self):
        r=read(OUT/'history_probe.json')
        self.assertTrue(r['posthoc_diagnostic']);self.assertTrue(all(x['trace_disjoint'] for x in r['rows']))
        self.assertFalse(r['absolute_clock_input']);self.assertFalse(r['regime_ID_input'])
        self.assertFalse(r['adaptive_action_target_probe']);self.assertEqual(r['policy_updates'],0)

if __name__=='__main__':unittest.main()
