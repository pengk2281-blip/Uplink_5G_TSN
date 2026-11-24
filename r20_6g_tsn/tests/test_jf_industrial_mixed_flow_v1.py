import unittest
from dataclasses import replace

from r20_6g_tsn.research.jf_industrial_mixed_flow_v1 import (
    CQF_CYCLE_NS, MS_NS, Message, build_workload, cqf_settle,
    earliest_completion_ns, periodic_calendar,
)


class MixedFlowTests(unittest.TestCase):
    def test_all_beta_devices_once_and_generation_clock(self):
        source = build_workload("beta", 191)
        events = [m for m in source if m.kind == "event"]
        self.assertEqual(len(events), 10_000)
        self.assertEqual(len({m.ue for m in events}), len(events))
        self.assertEqual({m.generated_ns % MS_NS for m in events},
                         {0, 125_000, 250_000, 375_000})
        self.assertTrue(all(m.deadline_ns - m.generated_ns == 2 * MS_NS for m in events))

    def test_exact_prefix_for_both_families(self):
        for family in ("beta", "poisson"):
            short = build_workload(family, 197, 20)
            long = build_workload(family, 197, 75)
            self.assertEqual(short, tuple(m for m in long if m.generated_ns < 20 * MS_NS))

    def test_periodic_ingress_and_terminal_processing(self):
        rows = periodic_calendar()
        self.assertEqual(len(rows), sum(len(range(0, 1000, p)) for p in (4, 5, 6, 7, 8, 9, 4, 5, 6, 7)))
        self.assertEqual(sum(m.generated_ns == 0 for m in rows), 10)
        m = rows[0]
        self.assertEqual(m.ready_ns, 16_320)
        self.assertEqual(m.deadline_ns, 4_000_000)
        before = earliest_completion_ns(m, CQF_CYCLE_NS - 1)
        on = earliest_completion_ns(m, CQF_CYCLE_NS)
        self.assertEqual(before, 125_000 + 8320 + 1_007_000)
        self.assertEqual(on - before, CQF_CYCLE_NS)
        r = cqf_settle([(m, CQF_CYCLE_NS)])[m.mid]
        self.assertEqual(r.completion_ns, on)
        self.assertEqual(r.open_completion_ns, before)

    def test_finite_cqf_fifo_and_ties(self):
        events = [Message(f"e:{i}", "event", i, 0, 0, 2_000_000, 40) for i in range(6)]
        arrivals = [(m, 10_000) for m in events]
        r = cqf_settle(arrivals)
        self.assertEqual(r, cqf_settle(reversed(arrivals)))
        self.assertEqual(sorted(v.completion_ns for v in r.values() if v.admitted),
                         [125_000 + k * 8320 for k in (1, 2, 3)])
        self.assertEqual(sorted(v.open_completion_ns for v in r.values() if v.open_admitted),
                         [10_000 + k * 8320 for k in (1, 2, 3, 4)])
        last = replace(events[0], mid="e:later", deadline_ns=100_000)
        late = cqf_settle([(last, 90_000)])[last.mid]
        self.assertEqual(late.reason, "late")
        self.assertTrue(late.open_on_time)

    def test_reject_duplicate_or_early_wireless_receipts(self):
        m = periodic_calendar(1)[0]
        with self.assertRaisesRegex(ValueError, "before wireless readiness"):
            cqf_settle([(m, m.ready_ns - 1)])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            cqf_settle([(m, m.ready_ns), (m, 500_000)])


if __name__ == "__main__":
    unittest.main()
