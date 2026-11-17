"""Causal prototype, urgent counterexamples, historical controls and oracle limits."""
from dataclasses import replace
from fractions import Fraction
import json
import unittest

from r20_6g_tsn.baselines.base_scheduler import Candidate, Context
from r20_6g_tsn.mechanisms.reachability_debt import CausalHistory, reachability, select
from r20_6g_tsn.experiments.stage8_reachability_debt_probe import (
    CONFIG, capture, run_rule, trace_oracle, individual_paths, paused_probe,
    probe_scenario, identifiability_cases)
from r20_6g_tsn.experiments.stage8_diagnostics import CONFIG as PRIOR_CONFIG, diagnostic_cases
from r20_6g_tsn.experiments.run_stage8 import normalized
from r20_6g_tsn.model.config import load_model_config
from r20_6g_tsn.model.traffic import PacketSpec
from r20_6g_tsn.scenarios.scenario_trace import Scenario


class ReachabilityDebtTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c = load_model_config()
        cls.cases = diagnostic_cases(json.loads(PRIOR_CONFIG.read_text(encoding='utf-8')))

    def current(self, deadlines=(23040, 61440)):
        c = self.c
        candidates = tuple(Candidate('p'+str(i), 'f'+str(i), 'u'+str(i), 0, d, c.preparation_ticks, 0, 256)
                           for i, d in enumerate(deadlines))
        w = c.windows[0]
        return Context(w.start_tick, w.opportunity_id, w.end_tick, w.rb_indices, w.budget_bits,
                       candidates, (), len(candidates), ())

    def case(self, prefix):
        return next((s, c) for s, c, _, _ in self.cases if s.name == prefix+'_401')

    def test_last_feasible_is_not_just_small_remaining_deadline(self):
        context = self.current((23040, 30720))
        self.assertTrue(reachability(context.candidates[0], context, self.c)['last_feasible'])
        r = reachability(context.candidates[1], context, self.c)
        self.assertFalse(r['last_feasible'])
        self.assertEqual(r['earliest_later_start_tick'], 20856)
        self.assertEqual(r['current_success_delivery_tick'], 19200)

    def test_skip_does_not_add_retransmission_preparation(self):
        context = self.current((30720,))
        context = replace(context, candidates=(replace(context.candidates[0], ready_tick=7688),))
        self.assertEqual(reachability(context.candidates[0], context, self.c)['later_individually_feasible_count'], 1)

    def test_deadline_equality_and_one_tick_late(self):
        context = self.current((30720,))
        w = self.c.windows[1]
        context = replace(context, tick=w.start_tick, end_tick=w.end_tick)
        self.assertTrue(reachability(context.candidates[0], context, self.c)['last_feasible'])
        with self.assertRaises(ValueError):
            reachability(replace(context.candidates[0], deadline_tick=30719), context, self.c)

    def test_capacity_readiness_and_attempt_limit(self):
        context = self.current()
        for p in (replace(context.candidates[0], pdu_bits=351),
                  replace(context.candidates[0], ready_tick=context.tick+1),
                  replace(context.candidates[0], attempt_count=2)):
            with self.assertRaises(ValueError):
                reachability(p, context, self.c)

    def test_high_debt_cannot_override_last_feasible_guard(self):
        context, history = self.current(), CausalHistory()
        debt = {'f0': 0, 'f1': 1000}
        self.assertEqual(select(context, self.c, 'P2_debt', debt, history)[0], 2)
        self.assertEqual(select(context, self.c, 'P3_reachability_debt', debt, history)[0], 1)

    def test_same_urgency_debt_changes_choice(self):
        context = self.current((23040, 23040))
        self.assertEqual(select(context, self.c, 'P3_reachability_debt', {'f1': 2}, CausalHistory())[0], 2)
        self.assertEqual(select(context, self.c, 'P1_reachability', {'f1': 2}, CausalHistory())[0], 1)

    def test_empty_queue_returns_original_idle(self):
        context = replace(self.current(), candidates=())
        self.assertEqual(select(context, self.c, 'P3_reachability_debt', {}, CausalHistory())[0], 0)

    def test_statistics_use_same_proxy_labels_and_only_once(self):
        h = CausalHistory()
        rows = [{'reported_at_tick': 100, 'deadline_tick': 90, 'flow_id': 'f0',
                 'N': 2, 'M': 1, 'packet_ids': ['a', 'b'], 'proxy_miss_ids': ['a']}]
        h.ingest(rows, 100)
        h.ingest(rows, 101)
        self.assertEqual(h.count['f0'], 2)
        self.assertEqual(h.score('f0', 'recent'), Fraction(1, 2))
        self.assertEqual(h.score('f0', 'cumulative'), Fraction(1, 2))
        self.assertEqual(h.score('f0', 'ewma'), Fraction(7, 32))

    def test_future_settlement_is_forbidden(self):
        h = CausalHistory()
        with self.assertRaises(ValueError):
            h.ingest([{'reported_at_tick': 100, 'deadline_tick': 90}], 89)

    def test_future_random_outcomes_do_not_change_current_rule(self):
        s = probe_scenario(([False], [True]), True)
        altered = replace(s, outcomes=tuple((pid, (False, False) if pid.startswith('probe') else seq)
                                           for pid, seq in s.outcomes))
        a, oa, ha = paused_probe(s, self.c)
        b, ob, hb = paused_probe(altered, self.c)
        self.assertEqual(oa, ob)
        self.assertEqual(select(a.base._context, self.c, 'P3_reachability_debt', a.vq.debts, ha),
                         select(b.base._context, self.c, 'P3_reachability_debt', b.vq.debts, hb))

    def test_mixed_deadline_negative_result_is_preserved(self):
        s, c = self.case('mixed_deadline_pressure')
        debt = run_rule(s, c, 'P2_debt')
        guarded = run_rule(s, c, 'P3_reachability_debt')
        self.assertEqual(debt['metrics']['on_time'], 90)
        # Verified counterexample: single-success last-slot protection is too late
        # to preserve the *earlier* opportunity needed to leave room for a retry.
        self.assertEqual(guarded['metrics']['on_time'], 90)
        for pid in ('b011:f0', 'b014:f0'):
            self.assertFalse(guarded['packets'][pid]['on_time'])
            self.assertEqual(len(guarded['packets'][pid]['attempts']), 1)
        self.assertEqual(run_rule(s, c, 'H_cumulative_guard')['metrics']['on_time'], 91)

    def test_symmetric_fairness_does_not_create_radio_capacity(self):
        s, c = self.case('sustained_slot_contention')
        oracle = trace_oracle(s, c)
        self.assertEqual(oracle['trace_oracle_max_on_time'], 32)
        self.assertEqual(oracle['minimum_additional_capacity_losses'], 32)
        r = run_rule(s, c, 'P3_reachability_debt')
        self.assertEqual(r['metrics']['on_time'], 32)
        self.assertEqual(r['metrics']['generated'], 64)

    def test_intrinsic_failure_vs_retry_timing_classification(self):
        for name, category in (('persistent_double_failure', 'channel_all_attempts_failed'),
                               ('CQF_unfavorable_sustained', 'channel_timing_coupled_no_retry_path')):
            s, c = self.case(name)
            oracle = trace_oracle(s, c)
            self.assertEqual(oracle['trace_oracle_max_on_time'], 0)
            self.assertEqual(oracle['classification_counts'][category], 32)

    def test_no_nominal_path_is_timing_infeasible(self):
        p = PacketSpec('impossible', 0, 1)
        s = Scenario('impossible', 'unit counterexample', (p,), (('impossible', (True, True)),))
        paths, types = individual_paths(s, self.c)
        self.assertEqual(paths['impossible'], [])
        self.assertEqual(types['impossible'], 'timing_infeasible')

    def test_same_state_fairness_optimum_reverses_but_throughput_set_does_not(self):
        cases = identifiability_cases()
        self.assertEqual(len(cases), 4)
        for r in cases.values():
            self.assertTrue(r['instantaneous_31_ids_mask_tick_equal'])
            self.assertTrue(r['throughput_optimal_set_equal'])
            self.assertTrue(r['fairness_optimal_set_differs'])
        side = cases['long_memory']['sides']['left']
        self.assertNotEqual(side['rule_actions']['P3_reachability_debt'], side['rule_actions']['H_recent_guard'])

    def test_replay_repeat_is_exact_except_cpu(self):
        s = probe_scenario(([False], [True]), True)
        self.assertEqual(normalized(run_rule(s, self.c, 'P3_reachability_debt')),
                         normalized(run_rule(s, self.c, 'P3_reachability_debt')))

    def test_frozen_inputs_and_no_training_protocol(self):
        capture()
        r = json.loads(CONFIG.read_text(encoding='utf-8'))
        self.assertEqual(r['cases'], 24)
        self.assertFalse(r['training'])
        self.assertFalse(r['gate_changes'])
        self.assertFalse(r['formal_83_suite_changed'])


if __name__ == '__main__':
    unittest.main()
