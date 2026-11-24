import unittest
from unittest.mock import patch

from r20_6g_tsn.research import jf_periodic_oracle_calendar_v1 as oracle
from r20_6g_tsn.research.jf_industrial_mixed_access_v1 import directed_would_decode, gateway_ingress_ns
from r20_6g_tsn.research.jf_industrial_mixed_flow_v1 import cqf_settle, periodic_calendar


class OracleCalendarTests(unittest.TestCase):
    def test_successful_witness_is_jointly_timely(self):
        jobs = periodic_calendar(1)
        by_id = {m.mid: m for m in jobs}
        grids, missing = oracle.oracle_calendar(jobs, 0, horizon=4)
        self.assertFalse(missing)
        deliveries = []
        for frame, assignments in enumerate(grids):
            for tile, mid in assignments.items():
                msg = by_id[mid]
                self.assertTrue(directed_would_decode(msg.ue, frame, tile, 0))
                self.assertGreaterEqual(frame * oracle.FRAME_NS + tile // 4 * oracle.SLOT_NS,
                                        msg.ready_ns)
                deliveries.append((msg, gateway_ingress_ns(frame, tile)))
        settled = cqf_settle(deliveries)
        self.assertEqual(set(settled), set(by_id))
        self.assertTrue(all(r.on_time for r in settled.values()))
        self.assertEqual(oracle.oracle_calendar(reversed(jobs), 0, horizon=4), (grids, ()))

    def test_four_individually_possible_packets_share_only_three_cqf_positions(self):
        jobs = periodic_calendar(1)[:4]
        def only_one_good_rb_per_ue(ue, frame, tile, seed):
            return frame == 0 and tile == 4 + ue
        with patch.object(oracle, "directed_would_decode", only_one_good_rb_per_ue):
            grids, unmatched = oracle.oracle_calendar(jobs, 3, horizon=3)
        self.assertEqual(len(unmatched), 1)
        self.assertEqual(len(grids[0]), 3)
        self.assertTrue(all(4 <= tile < 8 for tile in grids[0]))


if __name__ == "__main__":
    unittest.main()
