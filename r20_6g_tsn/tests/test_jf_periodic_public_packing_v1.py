import unittest
from collections import Counter

from r20_6g_tsn.research.jf_industrial_mixed_access_v1 import FRAME_NS, RBS, SLOT_NS, gateway_ingress_ns
from r20_6g_tsn.research.jf_industrial_mixed_flow_v1 import cqf_settle, periodic_calendar
from r20_6g_tsn.research.jf_periodic_public_packing_v1 import packed_calendar


class PublicPackingTest(unittest.TestCase):
    def test_ten_synchronous_updates_need_four_groups_and_all_reach_plc(self):
        jobs = {m.mid: m for m in periodic_calendar(1)}
        calendar = packed_calendar(jobs.values(), 4)
        delivered = []
        groups = Counter()
        for sf, action in enumerate(calendar):
            for tile, mid in action.items():
                slot = tile // RBS
                m = jobs[mid]
                self.assertGreaterEqual(sf * FRAME_NS + slot * SLOT_NS, m.ready_ns)
                groups[sf, slot] += 1
                delivered.append((m, gateway_ingress_ns(sf, tile)))
        self.assertEqual(sorted(groups.values()), [1, 3, 3, 3])
        results = cqf_settle(delivered)
        self.assertEqual(set(results), set(jobs))
        self.assertTrue(all(v.on_time for v in results.values()))
