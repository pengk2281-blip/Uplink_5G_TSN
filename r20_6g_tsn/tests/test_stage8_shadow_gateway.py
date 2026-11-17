"""Causal projection and attribution tests; never train/modify the frozen actor."""
import ast
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
import unittest

from r20_6g_tsn.baselines.base_scheduler import Candidate, Context, FeedbackObservation
from r20_6g_tsn.mechanisms.virtual_service import CausalSnapshot, KnownPacket, local_snapshot
from r20_6g_tsn.mechanisms.shadow_gateway import ShadowGateway, ShadowJob, project_jobs, preference, potential
from r20_6g_tsn.mechanisms.reachability_debt import CausalHistory
from r20_6g_tsn.model.config import load_model_config
from r20_6g_tsn.env import R20Environment
from r20_6g_tsn.model.traffic import PacketSpec
from r20_6g_tsn.scenarios.scenario_trace import Scenario
from r20_6g_tsn.experiments.stage8_shadow_gateway_probe import (
    probe_state, structural_bound, counterfactuals, old_mechanism_audit, replay,
    read, CHECKPOINTS, WORKSPACE, bindings, PPO, load_suite)


class ShadowGatewayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c = load_model_config()
        cls.cf = counterfactuals()

    def job(self, pid='a', entry=1, deadline=30720, bits=672):
        return ShadowJob(pid, 'f', entry, deadline, bits)

    def test_strict_boundary(self):
        r = project_jobs((self.job(entry=3840),), self.c)
        self.assertEqual(r['batches'], {'7680': ['a']})

    def test_boundary_minus_one_tick(self):
        r = project_jobs((self.job(entry=3839),), self.c)
        self.assertEqual(r['batches'], {'3840': ['a']})

    def test_deadline_equality(self):
        self.assertEqual(project_jobs((self.job(deadline=7680),), self.c)['loss_count'], 0)

    def test_deadline_one_tick_late(self):
        self.assertEqual(project_jobs((self.job(deadline=7679),), self.c)['late_count'], 1)

    def test_same_batch_buffer_gate(self):
        r = project_jobs((self.job('a', 1), self.job('b', 2)), self.c)
        self.assertEqual((r['drop_ids'], r['gate_excess_packets']), (['b'], 1))

    def test_separate_batches(self):
        self.assertEqual(project_jobs((self.job('a', 1), self.job('b', 3841)), self.c)['loss_count'], 0)

    def test_bits_capacity(self):
        self.assertEqual(project_jobs((self.job(bits=self.c.cqf_cycle_bits+1),), self.c)['drop_count'], 1)

    def test_invalid_units(self):
        with self.assertRaises(ValueError):
            project_jobs((self.job(entry=1.0),), self.c)

    def test_duplicate_packet(self):
        with self.assertRaises(ValueError):
            project_jobs((self.job(), self.job()), self.c)

    def test_ACK_controls_knowledge(self):
        s = ShadowGateway(self.c)
        p = KnownPacket('a', 'f', 0, 30720, 20)
        s.advance(CausalSnapshot(10976, (p,), ()))
        self.assertEqual(s.confirmed_jobs(), [])  # actual decode not an input.
        ack = FeedbackObservation('a', 13168, 1, True)
        s.advance(CausalSnapshot(13168, (p,), (ack,)))
        self.assertEqual(s.confirmed_jobs()[0].entry_tick, 12512)

    def test_future_feedback_rejected(self):
        s = ShadowGateway(self.c)
        with self.assertRaises(ValueError):
            s.advance(CausalSnapshot(100, (KnownPacket('a', 'f', 0, 30720, 20),),
                                     (FeedbackObservation('a', 101, 1, True),)))

    def test_future_generation_rejected(self):
        with self.assertRaises(ValueError):
            ShadowGateway(self.c).advance(CausalSnapshot(0, (KnownPacket('a', 'f', 1, 30720, 20),), ()))

    def test_invalid_attempt_rejected(self):
        with self.assertRaises(ValueError):
            ShadowGateway(self.c).advance(CausalSnapshot(1, (KnownPacket('a', 'f', 0, 30720, 20),),
                                          (FeedbackObservation('a', 1, 3, True),)))

    def test_integer_clock(self):
        with self.assertRaises(ValueError):
            ShadowGateway(self.c).advance(CausalSnapshot(0.0, (), ()))

    def test_reset_and_reproducibility(self):
        s = ShadowGateway(self.c)
        snap = CausalSnapshot(13168, (KnownPacket('a', 'f', 0, 30720, 20),),
                              (FeedbackObservation('a', 13168, 1, True),))
        s.advance(snap); first = s.state(); s.reset()
        self.assertEqual(s.state()['loss_count'], 0)
        s.advance(snap); self.assertEqual(s.state(), first)

    def test_unknown_attempt_not_actual_future_outcome(self):
        s = ShadowGateway(self.c)
        p = KnownPacket('a', 'f', 0, 61440, 20)
        s.advance(CausalSnapshot(9880, (p,), ()))
        context = Context(9880, 'unused', 9880, tuple(range(12)), 350, (), (), 1, (('a', 7688, '0:0'),))
        row = s.actions(context, {}, CausalHistory(), (1,))[0]
        self.assertEqual(row['unreported_attempt_ids'], ['a'])
        self.assertEqual(row['S2_new_path_loss_lower'], 0)
        self.assertEqual(len(s.pending_jobs(context)[0]), 1)

    def test_only_one_current_action_job(self):
        r = probe_state(self.c)
        # Two ready packets cannot be inserted into the same batch by one action.
        self.assertTrue(all(x['S3_gate_excess_upper'] == 0 for x in r['rows']))
        self.assertEqual(r['rows'][0]['S1_loss_delta_lower'], 0)

    def test_minimum_release_gap_proves_no_radio_congestion(self):
        b = structural_bound(self.c)
        self.assertEqual(b['minimum_radio_release_gap_ticks'], 13168)
        self.assertTrue(b['radio_only_no_gate_congestion'])
        self.assertTrue(b['at_most_one_packet_per_legal_TB'])

    def test_guard_separates_retry_from_single_success(self):
        r = probe_state(self.c)
        self.assertEqual((r['rows'][1]['H']['H_now'], r['rows'][1]['H']['H_skip']), (2, 1))
        self.assertEqual((r['rows'][2]['H']['H_now'], r['rows'][2]['H']['H_skip']), (2, 2))
        self.assertNotEqual(r['preferences']['guard_only'], r['preferences']['base'])

    def test_shadow_zero_preference_equals_PPO(self):
        r = probe_state(self.c)
        for rule in ('shadow_S1', 'shadow_S3'):
            self.assertEqual(r['preferences'][rule], r['preferences']['base'])

    def test_shadow_plus_guard_not_false_gateway_increment(self):
        r = probe_state(self.c)
        self.assertEqual(r['preferences']['guard_shadow'], r['preferences']['guard_only'])

    def test_phase_alone_changes_retry_budget_not_history(self):
        cf = self.cf['equal_history_different_CQF_phase']
        self.assertEqual(cf['phase0']['rows'][1]['H']['H_now'], 2)
        self.assertEqual(cf['phase1']['rows'][1]['H']['H_now'], 1)
        self.assertEqual(cf['phase0']['rows'][1]['Z'], cf['phase1']['rows'][1]['Z'])

    def test_feedback_timing_changes_retry_budget(self):
        cf = self.cf['equal_history_different_retry_timing']
        self.assertEqual(cf['base']['rows'][1]['H']['H_now'], 2)
        self.assertEqual(cf['feedback_plus565_ticks']['rows'][1]['H']['H_now'], 1)

    def test_same_shadow_different_historical_pressure(self):
        cf = self.cf['equal_shadow_different_history']
        self.assertNotEqual(cf['a_high']['preferences']['Z'], cf['b_high']['preferences']['Z'])
        self.assertTrue(all(r['S1_loss_delta_upper'] == 0 for side in cf.values() for r in side['rows']))

    def test_standalone_gateway_projection_matches_real_kernel(self):
        cf = self.cf['standalone_same_batch_gateway']
        self.assertFalse(cf['reachable_from_frozen_UL'])
        self.assertEqual(cf['projection']['drop_count'], cf['actual']['metrics']['undelivered'])

    def test_hidden_gateway_not_identifiable(self):
        cf = self.cf['hidden_gateway_occupancy_indistinguishability']
        self.assertEqual(*cf['same_legal_prediction'])
        actual = cf['offline_actual_reports']
        self.assertTrue(actual[0]['packets']['j2']['delivered'])
        self.assertFalse(actual[1]['packets']['j2']['delivered'])

    def test_publisher_ignores_future_outcomes(self):
        states = []
        for outcomes in ((True, True), (False, False)):
            e = R20Environment(self.c)
            e.reset(Scenario('same', 'same public prefix', (PacketSpec('a', 0, 30720, 20),), (('a', outcomes),)))
            states.append((local_snapshot(e), e._context))
        self.assertEqual(*states)

    def test_no_actual_queue_or_outcome_dependency_in_shadow_module(self):
        path = Path(__file__).resolve().parents[1]/'mechanisms/shadow_gateway.py'
        tree = ast.parse(path.read_text(encoding='utf-8'))
        names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
        self.assertTrue({'_sim', '_specs', 'cqf', '_queue', 'outcomes', 'delivery_tick'}.isdisjoint(names))

    def test_old_source_class_drop_demo(self):
        # 30 arrivals: cap24 drops6, serve9 in slots0..2, then15 become stale.
        audit = old_mechanism_audit()
        self.assertEqual(audit['standalone_30_arrivals_at_slot0_waste'], 21)
        self.assertEqual(audit['capacity'], 24)
        self.assertFalse(audit['old_checkpoint_replay_possible'])

    def test_fixed_actor_reward_replay_does_not_change_network(self):
        actor = PPO.load(WORKSPACE/CHECKPOINTS[42], expected_bindings=bindings())
        before = actor.parameter_digest(), actor.updates
        _, cases = load_suite(); scenario, c, *_ = cases[0]
        r = replay(actor, scenario, c)
        self.assertEqual(before, (actor.parameter_digest(), actor.updates))
        self.assertEqual(sum(v['values']['base'] for v in r['shadow_reward_replays']), r['metrics']['on_time'])
        self.assertTrue(all(v['values']['base'] == v['values']['shadow_S1'] for v in r['shadow_reward_replays']))


if __name__ == '__main__':
    unittest.main()
