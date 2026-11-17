import unittest
from dataclasses import replace
from fractions import Fraction as F
from ...structured_rl.contracts import load_settings
from ...structured_rl.optimized_opportunity import OptimizedJointOpportunity
from ...baselines.base_scheduler import FeedbackObservation
from ..stage8c3c.test_structured import fixture,MODEL
from ..stage8c4g.exact import identical
from .common import *
from .runtime import IncrementalObserver,guidance


class FrozenOTests(unittest.TestCase):
    def test_reference_coordinates(self):
        ob,ct,O=fixture();self.assertTrue(identical(O,OptimizedJointOpportunity(MODEL).calculate(ob,ct)))
    def test_official_depth_cannot_override(self):
        ob,ct,_=fixture()
        with self.assertRaises(TypeError):OptimizedJointOpportunity(MODEL).calculate(ob,ct,terminal_only=True)
    def test_limits_cannot_silently_change(self):
        settings=load_settings();settings['opportunity']['depth']=6
        with self.assertRaises(ValueError):OptimizedJointOpportunity(MODEL,settings)
    def test_real_V2_reference_identity(self):
        self.assertEqual(read(OUT/'online_identity.json')['states'],36)
        self.assertTrue(read(OUT/'online_identity.json')['passed'])
    def test_debt_O_decoupled(self):
        ob,ct,O=fixture();oo=replace(ob,flows=tuple(replace(v,Z=F(999)) for v in ob.flows))
        self.assertTrue(identical(O,OptimizedJointOpportunity(MODEL).calculate(oo,ct)))
    def test_guidance_changes_only_after_O(self):
        ob,ct,O=fixture();oo=replace(ob,flows=(replace(ob.flows[0],Z=F(100)),*ob.flows[1:]))
        self.assertNotEqual(guidance(ob,O),guidance(oo,O))
    def test_Class_B_time_channel_absent(self):
        ob,ct,O=fixture();self.assertTrue(all(v.Y is None for v in ob.flows));self.assertFalse(any(O.time_masks))


class PublicProjectionTests(unittest.TestCase):
    def setUp(self):
        self.ob,self.ct,_=fixture();self.observer=IncrementalObserver([v.contract for v in self.ob.flows],MODEL)
        for p in self.ob.packets:self.observer.register_generated(p,self.ct.tick)
    def test_future_feedback_rejected(self):
        ct=replace(self.ct,feedback_history=(FeedbackObservation('A',self.ct.tick+1,1,True),))
        with self.assertRaises(ValueError):self.observer.refresh(ct)
    def test_future_TX_rejected(self):
        ct=replace(self.ct,service_history=(('A',self.ct.tick+1,'future'),))
        with self.assertRaises(ValueError):self.observer.refresh(ct)
    def test_no_private_capability(self):
        self.assertFalse(set(self.observer.__dict__) & {'receiver','simulator','outcomes','future_trace','queue'})
    def test_all_old_DTOs_events_preserved(self):
        rows=read(OUT/'projection_equivalence.json');self.assertEqual(sum(r['DTO_checks'] for r in rows),180)
        self.assertTrue(all(r['event_trace_equal'] and r['VQ_equal'] and r['actions_equal'] for r in rows))
    def test_private_future_root_invariant(self):
        self.assertTrue(all(r['private_future_observation_invariant'] and r['private_future_O_invariant'] for r in read(OUT/'online_identity.json')['rows']))


class V2AccountingTests(unittest.TestCase):
    def test_generated_config_sha(self):self.assertEqual(read(OUT/'generation.json')['config_sha'],sha(V2))
    def test_trace_sha(self):self.assertEqual(read(OUT/'generation.json')['trace_sha'],sha(OUT/'development_V2_traces.json'))
    def test_1280ms_all_runs(self):
        self.assertTrue(all(r['metrics']['accounting_tick']==39321600 for r in read(OUT/'rule_summary.json')))
    def test_release_delay_not_denominator(self):
        self.assertTrue(all(r['metrics']['final_release_tick']==r['metrics']['accounting_tick']+3840 for r in read(OUT/'rule_summary.json')))
    def test_packet_outcomes_no_tail_loss(self):
        self.assertTrue(all(sum(v['N'] for v in r['metrics']['flows'])==r['metrics']['generated'] for r in read(OUT/'rule_summary.json')))
    def test_UL_calendar_complete(self):self.assertTrue(all(r['metrics']['decisions']==2560 for r in read(OUT/'rule_summary.json')))
    def test_late_not_automatic_drop(self):
        for r in read(OUT/'rule_summary.json'):
            m=r['metrics'];self.assertEqual(m['on_time']+m['late']+m['undelivered'],m['generated'])
    def test_same_environment_all_rules(self):
        rows=read(OUT/'rule_summary.json')
        for s in {r['scenario'] for r in rows}:
            rr=[r for r in rows if r['scenario']==s];self.assertEqual(len(rr),5)
            self.assertEqual(len({r['trace_hash'] for r in rr}),1);self.assertEqual(len({r['outcome_hash'] for r in rr}),1)
    def test_full_V2_repeat_event_actions_metrics(self):self.assertTrue(read(OUT/'deterministic_replay.json')['passed'])
    def test_physical_upper_bounds(self):
        a=read(OUT/'analysis.json')
        for b in a['physical_bounds']:
            for r in a['rule_results']:
                if r['scenario']==b['scenario']:self.assertLessEqual(r['metrics']['on_time'],b['perfect_radio_on_time_upper'])


class CounterfactualTests(unittest.TestCase):
    def test_all_preregistered_roots(self):self.assertEqual(read(OUT/'paired_summary.json')['roots'],36)
    def test_two_tapes_only(self):self.assertEqual(read(OUT/'paired_summary.json')['CRN_replicas'],2)
    def test_complete_suffix_runs(self):self.assertEqual(read(OUT/'paired_summary.json')['suffix_runs'],144)
    def test_original_suffix_reproduces_B4(self):self.assertEqual(read(OUT/'replay_integrity.json')['original_suffix_reproduces_B4'],36)
    def test_CRN_prefix_preserved(self):
        self.assertTrue(all(r['prefix_consumption_preserved'] and r['only_root_action_changed'] for r in read(OUT/'paired_summary.json')['rows']))
    def test_no_invalid_threshold_subtraction(self):
        for r in read(OUT/'paired_summary.json')['rows']:
            self.assertNotIn('residual_satisfied_ratio',r)
            self.assertEqual(tuple(F(x)-F(y) for x,y in zip(r['deltaM'],r['delta_O_M'])),tuple(F(x) for x in r['residual_M']))
    def test_public_features_have_no_outcome_keys(self):
        for r in read(OUT/'paired_summary.json')['rows']:
            self.assertTrue(all(isinstance(v,(int,float)) for v in r['public_state_features']))
            self.assertNotIn('future_TB',r['root_debts'][0])
    def test_probe_groups_isolated(self):
        for rr in read(OUT/'probes.json')['results'].values():
            for r in rr:
                for fold in r['folds']:self.assertNotIn(fold['valid_trace'],fold['train_traces'])
    def test_history_untouched(self):self.assertEqual(changes(),[])
    def test_no_policy_no_certification(self):
        self.assertEqual(read(OUT/'paired_summary.json')['policy_updates'],0)
        self.assertFalse(read(OUT/'paired_summary.json')['held_out_access'])

if __name__=='__main__':unittest.main()
