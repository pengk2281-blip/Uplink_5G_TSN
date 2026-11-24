import unittest
from collections import Counter

from r20_6g_tsn.research.jf_industrial_mixed_access_v1 import RecoveryNotice, run_frame
from r20_6g_tsn.research.jf_industrial_mixed_flow_v1 import Message, periodic_calendar
from r20_6g_tsn.research.jf_industrial_mixed_rollout_v1 import run_episode


class MixedRolloutTests(unittest.TestCase):
    def test_externally_identified_recovery_reaches_cqf_once(self):
        m = Message('fixture-28', 'event', 28, 0, 0, 2_000_000, 40)
        notice = RecoveryNotice(m.mid, m.ue, 700_000, 1_900_000)
        for policy in ('fixed', 'lookahead'):
            original = run_episode((m,), 0, policy, frames=3)
            self.assertEqual(original.outcomes[m.mid]['reason'], 'sinr')
            self.assertEqual(original, run_episode((m,), 0, policy, frames=3, recovery_notices=()))
            recovered = run_episode((m,), 0, policy, frames=3, recovery_notices=(notice,))
            self.assertEqual(recovered.decisions[0]['known_recoveries'], 0)
            self.assertEqual(recovered.decisions[1]['recovery_grants'], [(0, m.mid)])
            self.assertEqual(recovered.decisions[2]['recovery_ledger'][0][4], 'decoded')
            costs = recovered.summary['costs']
            self.assertEqual((costs['gf_attempts'], costs['recovery_grants'],
                              costs['external_identity_report_entries']), (1, 1, 1))
            self.assertEqual(costs['directed_result_entries'], 1)
            self.assertEqual(costs['open_gf_rb_slots'] + costs['directed_grants'],
                             costs['data_rb_slots'])
            out = recovered.outcomes[m.mid]
            self.assertEqual([step[1] for step in out['attempt_history']], ['event', 'recovery'])
            self.assertTrue(out['timely'])
            self.assertGreater(out['completion_ns'], out['gateway_ns'])
            self.assertEqual(recovered.summary['totals']['event'], 1)

    def test_late_unsent_or_already_decoded_report_cannot_create_recovery(self):
        m = Message('fixture-28', 'event', 28, 0, 0, 2_000_000, 40)
        late = RecoveryNotice(m.mid, m.ue, 750_000, 2_000_000)
        blocked = run_episode((m,), 0, 'fixed', frames=2, recovery_notices=(late,))
        self.assertEqual(blocked.decisions[1]['recovery_ledger'], [])
        self.assertEqual(blocked.decisions[2]['recovery_ledger'][0][4], 'expired')
        self.assertEqual(blocked.summary['costs']['recovery_grants'], 0)
        future = Message('fixture-future', 'event', 50, 1_000_000, 1_000_000, 3_000_000, 40)
        early = RecoveryNotice(future.mid, future.ue, 700_000, 3_000_000)
        blocked = run_episode((future,), 0, 'fixed', frames=2, recovery_notices=(early,))
        self.assertEqual(blocked.decisions[1]['notice_receipts'],
                         [(future.mid, 'unsubstantiated_first_attempt')])
        self.assertEqual(blocked.summary['costs']['recovery_grants'], 0)
        decoded = Message('x', 'event', 0, 0, 0, 2_000_000, 40)
        self.assertTrue(run_frame(0, (decoded,), (), 0).attempts[0].success)
        spurious = RecoveryNotice(decoded.mid, decoded.ue, 700_000, 2_000_000)
        blocked = run_episode((decoded,), 0, 'fixed', frames=2, recovery_notices=(spurious,))
        self.assertEqual(blocked.decisions[1]['notice_receipts'], [('x', 'already_decoded')])
        self.assertEqual(blocked.summary['costs']['recovery_grants'], 0)

    def test_named_scheduler_uses_reported_deadline_bound_only(self):
        # Fixed service bound passes the independently supplied upper bound.
        # Evaluation still records an expired true packet if that bound is loose.
        m = Message('fixture-28', 'event', 28, 0, 0, 1_100_000, 40)
        n = RecoveryNotice(m.mid, m.ue, 700_000, 1_900_000)
        result = run_episode((m,), 0, 'fixed', frames=2, recovery_notices=(n,))
        self.assertEqual(result.summary['costs']['recovery_grants'], 1)
        self.assertEqual(result.outcomes[m.mid]['reason'], 'late')

    def test_initial_cohort_respects_calendar_and_cqf(self):
        jobs = periodic_calendar(1)
        result = run_episode(jobs, 0, 'fixed', frames=1)
        first = result.decisions[0]
        # The pre-radio path prevents use of the first radio slot.
        self.assertEqual(len(first['directed']), 9)
        self.assertEqual(Counter(tile // 4 for tile, _ in first['directed']),
                         {1: 3, 2: 3, 3: 3})
        self.assertEqual(len(result.decisions[1]['directed']), 1)
        self.assertEqual(result.summary['costs']['directed_grants'], 10)
        self.assertEqual(set(result.outcomes), {m.mid for m in jobs})

    def test_collision_causal_change_and_single_frame_override(self):
        status = Message('p:A', 'periodic', 0, 1_000_000, 1_016_320, 5_000_000, 40)
        # Seventeen packets force at least one collision in the previous
        # 16-signature group; their individual failure IDs remain private.
        events = tuple(Message(f'e:{i}', 'event', i + 10, 0, 0, 2_000_000, 40)
                       for i in range(17))
        workload = (*events, status)
        reference = run_episode(workload, 0, 'fixed', frames=2)
        adaptive = run_episode(workload, 0, 'lookahead', frames=2)
        override = run_episode(workload, 0, 'lookahead', frames=2, override_frame=1)
        self.assertEqual(adaptive.decisions[0]['directed'], reference.decisions[0]['directed'])
        self.assertEqual(adaptive.decisions[0]['public_groups'], [])
        decision = adaptive.decisions[1]
        self.assertEqual(decision['pressure_groups'], [1])
        self.assertTrue(all(group[0] < decision['freeze_ns'] for group in decision['public_groups']))
        self.assertTrue(all(row['known_recoveries'] == 0 for row in adaptive.decisions))
        self.assertTrue(decision['observable_override'])
        self.assertNotEqual(decision['directed'], reference.decisions[1]['directed'])
        self.assertEqual(override.decisions[1]['directed'], reference.decisions[1]['directed'])
        self.assertEqual(override.outcomes, reference.outcomes)
        self.assertEqual(adaptive.summary['totals']['event'], 17)

    def test_future_event_names_and_outcomes_do_not_enter_current_action(self):
        status = periodic_calendar(1)
        events = tuple(Message(f'e:{i}', 'event', i + 10, 0, 0, 2_000_000, 40)
                       for i in range(20))
        mixed = run_episode((*status, *events), 8, 'lookahead', frames=1)
        isolated = run_episode(status, 8, 'lookahead', frames=1)
        self.assertEqual(isolated.decisions[0], mixed.decisions[0])
        for result in (mixed, isolated):
            costs = result.summary['costs']
            self.assertEqual(costs['open_gf_rb_slots'] + costs['directed_grants'],
                             costs['data_rb_slots'])
            self.assertTrue(all(
                row['completion_ns'] is not None or not row['timely']
                for row in result.outcomes.values()
            ))


if __name__ == '__main__':
    unittest.main()
