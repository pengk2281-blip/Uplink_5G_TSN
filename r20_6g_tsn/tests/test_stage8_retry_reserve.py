"""Retry-compatible paths, causal control, historical objective counterexamples."""
from dataclasses import replace
from fractions import Fraction
import json
import unittest

from r20_6g_tsn.baselines.base_scheduler import Candidate, Context
from r20_6g_tsn.model.config import load_model_config
from r20_6g_tsn.model.traffic import PacketSpec
from r20_6g_tsn.mechanisms.reachability_debt import CausalHistory, select as old_select
from r20_6g_tsn.mechanisms.retry_reserve import required_attempts, reserve_profile, select
from r20_6g_tsn.experiments.stage8_retry_reserve_probe import (
    CONFIG, capture, extra_cases, pause_extra, HISTORY_PATTERNS, history_scenario, pause_history, run_rule)
from r20_6g_tsn.experiments.stage8_diagnostics import CONFIG as DIAG_CONFIG, diagnostic_cases
from r20_6g_tsn.experiments.run_stage8 import normalized


class RetryReserveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c = load_model_config()
        cls.cases = diagnostic_cases(json.loads(DIAG_CONFIG.read_text(encoding='utf-8')))

    def context(self, deadlines=(30720, 61440), attempts=(0, 0)):
        w = self.c.windows[0]
        ps = tuple(Candidate('p'+str(i), 'f'+str(i), 'u'+str(i), 0, d, 7124, a, 256)
                   for i, (d, a) in enumerate(zip(deadlines, attempts)))
        return Context(w.start_tick, w.opportunity_id, w.end_tick, w.rb_indices, w.budget_bits,
                       ps, (), len(ps), ())

    def test_initial_one_ms_packet_loses_retry_reserve_if_skipped(self):
        ctx = self.context()
        p = reserve_profile(ctx.candidates[0], ctx, self.c)
        self.assertEqual((p['H_now'], p['H_skip']), (2, 1))
        self.assertEqual(p['legal_one_failure_pairs'], [(7688, 20856)])
        self.assertTrue(p['last_retry_preserving_start'])
        self.assertFalse(p['last_nominal_success'])

    def test_long_deadline_keeps_retry_chain_after_skip(self):
        ctx = self.context()
        p = reserve_profile(ctx.candidates[1], ctx, self.c)
        self.assertEqual((p['H_now'], p['H_skip']), (2, 2))
        self.assertFalse(p['last_retry_preserving_start'])

    def test_window_count_is_not_retry_count(self):
        ctx = self.context()
        # Integer equality allows retry at ready==20856; one extra feedback tick
        # loses that pair while the two nominal-success UL slots still exist.
        equality = replace(self.c, feedback_ticks=self.c.feedback_ticks+564)
        late = replace(equality, feedback_ticks=equality.feedback_ticks+1)
        self.assertEqual(reserve_profile(ctx.candidates[0], ctx, equality)['H_now'], 2)
        p = reserve_profile(ctx.candidates[0], ctx, late)
        self.assertEqual(p['nominal_slot_count'], 2)
        self.assertEqual(p['H_now'], 1)
        self.assertEqual(p['classification'], 'multiple_success_slots_without_retry_reserve')

    def test_strict_cqf_boundary_limits_retry_chain(self):
        ctx = self.context()
        before = replace(self.c, forwarding_ticks=self.c.forwarding_ticks+1199)
        boundary = replace(before, forwarding_ticks=before.forwarding_ticks+1)
        self.assertEqual(reserve_profile(ctx.candidates[0], ctx, before)['H_now'], 2)
        self.assertEqual(reserve_profile(ctx.candidates[0], ctx, boundary)['H_now'], 1)

    def test_already_retrying_cannot_acquire_third_attempt(self):
        ctx = self.context(attempts=(1, 0))
        p = reserve_profile(ctx.candidates[0], ctx, self.c)
        self.assertTrue(p['final_allowed_attempt'])
        self.assertEqual(p['H_now'], 1)
        self.assertEqual(p['legal_one_failure_pairs'], [])

    def test_isolated_last_success_is_highest_priority(self):
        ctx = self.context(deadlines=(23040, 30720))
        action, detail = select(ctx, self.c, 'P3R', {'f1': 1000}, CausalHistory())
        self.assertEqual(action, 1)
        self.assertEqual([p['tier'] for p in detail['candidates']], [0, 1])

    def test_debt_cannot_override_last_retry_preserving_start(self):
        ctx, debt, h = self.context(), {'f1': 1000}, CausalHistory()
        self.assertEqual(old_select(ctx, self.c, 'P3_reachability_debt', debt, h)[0], 2)
        self.assertEqual(select(ctx, self.c, 'P3R', debt, h)[0], 1)

    def test_similar_reserve_tier_uses_history(self):
        ctx = self.context(deadlines=(30720, 30720))
        self.assertEqual(select(ctx, self.c, 'P1R', {}, CausalHistory())[0], 1)
        self.assertEqual(select(ctx, self.c, 'P3R', {'f1': 1}, CausalHistory())[0], 2)

    def test_current_packet_capacity_and_deadline_infeasibility(self):
        ctx = self.context()
        for p in (replace(ctx.candidates[0], pdu_bits=351),
                  replace(ctx.candidates[0], deadline_tick=19200-1)):
            self.assertEqual(reserve_profile(p, ctx, self.c)['H_now'], 0)
        with self.assertRaises(ValueError):
            reserve_profile(replace(ctx.candidates[0], ready_tick=ctx.tick+1), ctx, self.c)

    def test_target_algebra_not_clipped_to_available_attempts(self):
        self.assertEqual(required_attempts('.1', '.9'), 1)
        self.assertEqual(required_attempts('.1', '.99'), 2)
        self.assertEqual(required_attempts('.1', '.999'), 3)
        self.assertEqual(required_attempts('.7', '.99'), 13)
        self.assertIsNone(required_attempts('1', '.99'))
        self.assertEqual(required_attempts('0', '1'), 1)

    def test_invalid_nominal_probabilities(self):
        for p, rho in (('-0.1', '.9'), ('1.1', '.9'), ('.1', '1.1')):
            with self.assertRaises(ValueError):
                required_attempts(p, rho)

    def test_empty_candidate_set_is_original_idle(self):
        ctx = replace(self.context(), candidates=())
        self.assertEqual(select(ctx, self.c, 'P1R', {}, CausalHistory())[0], 0)

    def test_realizable_retry_and_new_packet_can_differ_from_edf(self):
        s = extra_cases(self.c)[0]
        e, o, h = pause_extra(s, self.c)
        ctx = e.base._context
        self.assertEqual(o.candidate_ids[old_select(ctx, self.c, 'EDF', e.vq.debts, h)[0]-1], 'old')
        self.assertEqual(o.candidate_ids[select(ctx, self.c, 'P1R', e.vq.debts, h)[0]-1], 'new')

    def test_deadline_one_tick_shorter_protects_old_final_success(self):
        e, o, h = pause_extra(extra_cases(self.c)[1], self.c)
        a, _ = select(e.base._context, self.c, 'P1R', e.vq.debts, h)
        self.assertEqual(o.candidate_ids[a-1], 'old')

    def test_extra_prefix_packet_named_explicitly_not_container_order(self):
        e, o, _ = pause_extra(extra_cases(self.c)[2], self.c)
        attempts = {p.packet_id: p.attempt_count for p in e.base._context.candidates}
        self.assertEqual(attempts['old'], 1)
        self.assertEqual(attempts['new'], 0)

    def test_future_failures_and_arrivals_do_not_change_current_reserve(self):
        s = history_scenario(HISTORY_PATTERNS['one_miss'], True, 'causal')
        changed = replace(s, outcomes=tuple((pid, (False, False) if pid.startswith('probe') else seq)
                                           for pid, seq in s.outcomes))
        future = PacketSpec('unseen_future', s.packets[-1].generation_tick+4*self.c.ticks_per_ms,
                            self.c.deadline_ticks, 20, 'future_flow', 'future_ue')
        changed = replace(changed, packets=changed.packets+(future,),
                          outcomes=changed.outcomes+((future.packet_id, (True, True)),))
        e, o, h = pause_history(s, self.c)
        f, q, k = pause_history(changed, self.c)
        self.assertEqual(o, q)
        self.assertEqual(select(e.base._context, self.c, 'P3R', e.vq.debts, h),
                         select(f.base._context, self.c, 'P3R', f.vq.debts, k))

    def test_equal_count_history_does_not_prove_debt_fairness_advantage(self):
        s = history_scenario(HISTORY_PATTERNS['same_counts_different_order'], True, 'order')
        e, _, h = pause_history(s, self.c)
        self.assertEqual(h.score('a', 'cumulative'), h.score('b', 'cumulative'))
        self.assertNotEqual(e.vq.debts['a'], e.vq.debts['b'])

    def test_unequal_arrival_counts_make_debt_and_cumulative_disagree(self):
        s = history_scenario(HISTORY_PATTERNS['unequal_flow_packet_counts'], True, 'counts')
        e, o, h = pause_history(s, self.c)
        choices = {rule: o.candidate_ids[select(e.base._context, self.c, rule, e.vq.debts, h)[0]-1]
                   for rule in ('P3R', 'HR_cumulative')}
        self.assertEqual(choices, {'P3R': 'probe_a', 'HR_cumulative': 'probe_b'})

    def test_mixed_deadline_early_retry_start_is_restored(self):
        s, c, _, _ = next(x for x in self.cases if x[0].name == 'mixed_deadline_pressure_401')
        r = run_rule(s, c, 'P3R')
        for pid in ('b011:f0', 'b014:f0'):
            p = r['packets'][pid]
            self.assertTrue(p['on_time'])
            self.assertEqual(p['first_tx_tick']-p['spec']['generation_tick'], 7688)
            self.assertEqual(p['delivery_tick']-p['spec']['generation_tick'], 30720)

    def test_repeat_and_frozen_protocol(self):
        s = history_scenario(HISTORY_PATTERNS['one_miss'], True, 'repeat')
        self.assertEqual(normalized(run_rule(s, self.c, 'P3R')), normalized(run_rule(s, self.c, 'P3R')))
        capture()
        recipe = json.loads(CONFIG.read_text(encoding='utf-8'))
        self.assertFalse(recipe['training'])
        self.assertFalse(recipe['G8_change'])
        self.assertIsNone(recipe['reliability_target'])


if __name__ == '__main__':
    unittest.main()
