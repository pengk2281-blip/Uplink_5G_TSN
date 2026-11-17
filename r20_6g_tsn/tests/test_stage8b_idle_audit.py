"""Frozen-policy audit validity, isolation and causal-claim boundaries."""
import copy
from dataclasses import asdict, replace
from fractions import Fraction
import unittest

from tools.audit_stage8b_idle import softmax, physical_isolation, native_observation
from tools.intervene_stage8b_idle import clone_env, fork, labels, log_asdict, compact_log_serialization
from rl_training.stage8b_idle_diagnostics import greedy, audit_checkpoint
from rl_training.vq_native_runtime import NativeRL
from r20_6g_tsn.mechanisms.vq_native import NativeEnvironment
from r20_6g_tsn.model.config import load_model_config
from r20_6g_tsn.model.traffic import PacketSpec
from r20_6g_tsn.scenarios.scenario_trace import Scenario
from r20_6g_tsn.experiments.run_stage8 import normalized
from r20_6g_tsn.baselines.base_scheduler import FeedbackObservation


class IdleAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.c=load_model_config()

    def env(self,seq=(True,True),deadline=61440):
        ps=(PacketSpec('a',0,deadline,20,'f0','u0'),PacketSpec('b',0,61440,20,'f1','u1'))
        scenario=Scenario('idle_audit_unit','diagnostic isolation',ps,tuple((p.packet_id,seq) for p in ps))
        e=NativeEnvironment(self.c,'L2_Z',{'f0':'.1','f1':'.2'});o,_=e.reset(scenario)
        return e,o

    def snapshot(self,e):
        return copy.deepcopy(dict(now=e.base._sim.now,queue=e.base._sim.queue._heap,
            packets=e.base._sim.packets,local=e.base._sim._local,steps=e.base.steps,
            ledger_rows=e.ledger.rows,N=e.ledger.N,M=e.ledger.M,Z=e.ledger.Z))

    def drain(self,e):
        while not e.base.terminated:e.step(next((i for i,k in enumerate(e.observation.action_mask) if k and i),0))
        return normalized(e.base.report())

    def test_independent_softmax_extreme_and_masked_normalization(self):
        p=softmax((10000,9999,-10000),[True,True,False])
        self.assertAlmostEqual(sum(p),1);self.assertEqual(p[2],0);self.assertGreater(p[0],p[1])

    def test_common_logit_shift_does_not_explain_idle(self):
        p=softmax((3,2,1),[True]*3);q=softmax((103,102,101),[True]*3)
        self.assertEqual(p,q)

    def test_positive_debt_bias_cannot_raise_idle_conditional_on_fast_head(self):
        a=softmax((3,1,2),[True]*3);b=softmax((3,2,3),[True]*3)
        self.assertLess(b[0],a[0])

    def test_physical_spacing_is_a_scope_check_not_optimality_theorem(self):
        v=physical_isolation(self.c);self.assertEqual(v['min_UL_spacing_ticks'],13168)
        self.assertEqual(v['max_nominal_CQF_completion_from_start'],12504)
        self.assertTrue(v['radio_and_CQF_isolated'])
        crowded=replace(self.c,cqf_cycle_ticks=7680)
        self.assertFalse(physical_isolation(crowded)['radio_and_CQF_isolated'])

    def test_archived_observation_reconstruction_uses_current_features_only(self):
        e,o=self.env();r=e.records[-1];reconstructed=native_observation(r)
        self.assertEqual(reconstructed,replace(o,opportunity_id=None))
        changed=copy.deepcopy(r);changed['future_random_results']=[False]*50
        self.assertEqual(reconstructed,native_observation(changed))

    def test_cloned_runtime_does_not_mutate_original_prefix(self):
        e,_=self.env();old=self.snapshot(e);b=clone_env(e);b.step(1)
        self.assertEqual(self.snapshot(e),old)
        self.assertIsNot(b.base._sim.packets,e.base._sim.packets)
        self.assertIsNot(b.base._bridge,e.base._bridge)
        self.assertIs(b.base._sim.scheduler,b.base._bridge)

    def test_equal_action_clones_reproduce_full_event_result(self):
        e,_=self.env();b=clone_env(e);self.assertEqual(self.drain(e),self.drain(b))

    def test_alternative_future_is_not_injected_into_present_observation(self):
        _,a=self.env();_,b=self.env((False,False));self.assertEqual(a,b)
        actor=NativeRL(seed=7);self.assertEqual(greedy(actor,a),greedy(actor,b))

    def test_greedy_shortcut_equals_registered_deterministic_action(self):
        _,o=self.env();actor=NativeRL(seed=7)
        self.assertEqual(greedy(actor,o),actor.act(o,deterministic=True)[0])

    def test_paired_intervention_keeps_model_and_prefix_unchanged(self):
        e,_=self.env();actor=NativeRL(seed=7);digest=actor.parameter_digest();old=self.snapshot(e)
        result=fork(e,1,actor,e.targets)
        self.assertEqual(result['N'],2);self.assertEqual(digest,actor.parameter_digest())
        self.assertEqual(self.snapshot(e),old)

    def test_posthoc_effect_labels_cannot_hide_delivery_SLA_tradeoff(self):
        actual=dict(O=10,primary=.2,flows={'f0':dict(N=10,O=10)})
        alternate=dict(O=9,primary=.1,flows={'f0':dict(N=10,O=9)})
        v=labels(actual,alternate);self.assertTrue(v['improves_delivery'])
        self.assertTrue(v['worsens_SLA']);self.assertTrue(v['tradeoff']);self.assertFalse(v['no_effect'])

    def test_no_effect_requires_per_flow_equality_not_equal_total(self):
        a=dict(O=10,primary=.1,flows={'f0':dict(O=6),'f1':dict(O=4)})
        b=dict(O=10,primary=.1,flows={'f0':dict(O=5),'f1':dict(O=5)})
        self.assertFalse(labels(a,b)['no_effect'])

    def test_waiting_legal_does_not_mean_critical_idle_allowed(self):
        _,slack=self.env();_,critical=self.env(deadline=30720)
        self.assertTrue(slack.action_mask[0]);self.assertFalse(critical.action_mask[0])

    def test_gradient_audit_has_no_optimizer_or_cross_branch_update(self):
        e,o=self.env();actor=NativeRL(seed=7);obs=[];steps=[];ps=[]
        while not e.base.terminated:
            probs=actor.probabilities(o);a=max(range(5),key=lambda j:probs[j])
            obs.append(o);ps.append(probs);o=e.step(a)[0];steps.append(e.cost_steps[-1])
        digest=actor.parameter_digest();audit=audit_checkpoint(actor,obs,steps,ps)
        self.assertEqual(digest,actor.parameter_digest());self.assertEqual(actor.updates,0)
        self.assertEqual(audit['gradient']['fast_into_slow_norm'],0)
        self.assertEqual(audit['gradient']['slow_into_fast_norm'],0)

    def test_log_serializer_exact_with_nonempty_feedback_and_service_history(self):
        e,_=self.env();context=replace(e.base._context,
            feedback_history=tuple(FeedbackObservation(str(i),i,1,True) for i in range(300)),
            service_history=(('a',1,'UL'),))
        self.assertEqual(log_asdict(context),asdict(context))

    def test_log_serialization_shortcut_preserves_full_event_trace(self):
        e,_=self.env();b=clone_env(e);original=self.drain(e)
        with compact_log_serialization():compact=self.drain(b)
        self.assertEqual(original,compact)


if __name__=='__main__':unittest.main()
