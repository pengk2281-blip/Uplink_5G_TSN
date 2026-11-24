from random import Random
import unittest

from r20_6g_tsn.research.standard_nr_kj1_bearer_v1 import bsr_index
from r20_6g_tsn.research.workcell_service_debt import PeriodicServiceDebt


class PeriodicServiceDebtTest(unittest.TestCase):
    def setUp(self):
        self.ledger = PeriodicServiceDebt(first_release_ns=10, period_ns=100,
                                          relative_deadline_ns=50, report_bytes=100,
                                          source_end_ns=135)

    def test_strict_cut_prospective_booking_and_no_credit_from_silence(self):
        self.assertIsNone(self.ledger.snapshot(5).deadline_ns)
        self.ledger.issue(1, 12, 100, 20)
        before_tx = self.ledger.snapshot(10)
        self.assertEqual((before_tx.remaining_lower, before_tx.remaining_upper), (100, 100))
        self.assertEqual(before_tx.pending_capacity, 100)
        self.assertEqual(self.ledger.snapshot(20).pending_count, 1)
        after_timeout = self.ledger.snapshot(21)
        self.assertEqual((after_timeout.pending_count, after_timeout.confirmed_lower), (0, 0))
        self.assertEqual((after_timeout.remaining_lower, after_timeout.remaining_upper), (0, 100))

    def test_mixed_payload_known_zero_and_repeated_notifications(self):
        self.ledger.issue(1, 12, 65, 25)
        # Forty bytes of aggregate backlog can contain unknown asynchronous data.
        # The short BSR encodes an interval, not an exact remaining periodic amount.
        self.ledger.observe_bsr(25, 12, 1, bsr_index(40, 5))
        at_public = self.ledger.snapshot(25)
        self.assertEqual((at_public.confirmed_lower, at_public.pending_count), (0, 1))
        after = self.ledger.snapshot(26)
        self.assertEqual(after.confirmed_lower, 47)  # 40 B maps to a bucket with a 53 B ceiling
        self.assertLessEqual(after.remaining_lower, 40)
        self.assertGreaterEqual(after.remaining_upper, 40)
        self.ledger.issue(2, 28, 100, 32)
        self.ledger.observe_bsr(32, 28, 2, 0)
        self.ledger.observe_bsr(33, 28, 2, 0)
        empty = self.ledger.snapshot(34)
        self.assertEqual((empty.confirmed_lower, empty.confirmed_upper), (100, 100))
        self.assertEqual((empty.remaining_upper, empty.pending_count), (0, 0))

    def test_expired_head_is_not_forgiven_and_old_sample_cannot_clear_new_generation(self):
        self.ledger.issue(1, 70, 100, 115)
        self.assertEqual(self.ledger.snapshot(61).remaining_upper, 100)
        unresolved = self.ledger.snapshot(110)
        self.assertEqual((unresolved.older_upper, unresolved.remaining_lower), (100, 100))
        self.ledger.observe_bsr(115, 70, 1, 0)
        next_report = self.ledger.snapshot(116)
        self.assertEqual(next_report.release_ns, 110)
        self.assertEqual((next_report.older_upper, next_report.remaining_lower), (0, 100))
        self.assertEqual(next_report.capacity_shortfall(60), (40, 40))
        self.assertEqual(self.ledger.snapshot(220).release_ns, 110)

    def test_out_of_order_and_saturated_bucket_do_not_overcredit(self):
        self.ledger.issue(1, 11, 10, 40)
        self.ledger.issue(2, 14, 90, 35)
        self.ledger.observe_bsr(35, 14, 2, 0)
        self.ledger.observe_bsr(40, 11, 1, bsr_index(1_000_000_000, 5))
        self.assertEqual(self.ledger.snapshot(36).pending_count, 1)
        self.assertEqual(self.ledger.snapshot(41).remaining_upper, 0)

    def test_saturation_does_not_turn_an_unbounded_aggregate_into_a_cap(self):
        ledger = PeriodicServiceDebt(10, 100, 50, 1_000_000, 30)
        ledger.issue(1, 12, 50, 20)
        ledger.observe_bsr(20, 12, 1, bsr_index(1_000_000_000, 5))
        observed = ledger.snapshot(21)
        self.assertEqual((observed.confirmed_lower, observed.confirmed_upper), (0, 50))
        self.assertEqual((observed.remaining_lower, observed.remaining_upper), (999_950, 1_000_000))

    def test_resource_before_release_cannot_pay_future_service(self):
        self.ledger.issue(1, 5, 200, 9)
        self.ledger.issue(2, 15, 1, 19)
        self.ledger.observe_bsr(19, 15, 2, 0)
        with self.assertRaisesRegex(ValueError, 'contradicts'):
            self.ledger.snapshot(20)

    def test_interval_contains_fifo_truth_with_variable_service_and_async_arrivals(self):
        # The oracle queue lives entirely in the test. Only issued maxima,
        # returned BSRs and the release calendar cross the ledger boundary.
        rng = Random(17522)
        ledger = PeriodicServiceDebt(0, 7, 5, 60, 102)
        periodic = []
        async_bytes = 0
        for tick in range(120):
            if tick % 7 == 0 and tick < 102:
                periodic.append(60)
            async_bytes += rng.choice((0, 0, 6, 55))
            capacity = rng.choice((7, 12, 55, 120))
            delay = rng.randrange(1, 6)
            ledger.issue(tick, tick, capacity, tick + delay)
            goodput = rng.randrange(capacity + 1)
            take_async = min(goodput, async_bytes)
            async_bytes -= take_async
            residual = goodput - take_async
            for idx, backlog in enumerate(periodic):
                take = min(backlog, residual)
                periodic[idx] -= take
                residual -= take
            if goodput > residual:
                index = bsr_index(async_bytes + sum(periodic), 5)
                ledger.observe_bsr(tick + delay, tick, tick, index)
            view = ledger.snapshot(tick)
            self.assertLessEqual(view.remaining_lower, periodic[-1])
            self.assertGreaterEqual(view.remaining_upper, periodic[-1])
            self.assertLessEqual(view.older_lower, sum(periodic[:-1]))
            self.assertGreaterEqual(view.older_upper, sum(periodic[:-1]))


if __name__ == '__main__':
    unittest.main()
