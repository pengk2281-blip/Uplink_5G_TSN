from dataclasses import fields
from itertools import combinations, permutations
from types import SimpleNamespace
import unittest

from r20_6g_tsn.research import jf_industrial_mixed_access_v1 as air
from r20_6g_tsn.research.jf_ctu_radio_v1 import run_event_groups, signature_layout


def events_for_frame(n_per_slot):
    # All four access positions in frame 1, including prior-frame carry-over.
    timestamps = (375_000, 1_000_000, 1_125_000, 1_250_000)
    return [SimpleNamespace(mid=f"e:{slot}:{i}", ue=10 + i, ready_ns=ts, payload_bytes=40)
            for slot, ts in enumerate(timestamps) for i in range(n_per_slot)]


class MobileSignatureTests(unittest.TestCase):
    def test_every_open_mask_and_transfer_conserves_and_partitions_codes(self):
        for nopen in range(5):
            for mask in combinations(range(4), nopen):
                base = signature_layout(mask, None)
                for pair in [None, *permutations(mask, 2)]:
                    rows = signature_layout(mask, pair)
                    ids = [c for row in rows for c in row]
                    self.assertCountEqual(ids, [c for row in base for c in row])
                    self.assertEqual(len(ids), len(set(ids)))
                    if pair is not None:
                        donor, receiver = pair
                        self.assertEqual((len(rows[donor]), len(rows[receiver])), (3, 5))
                        self.assertEqual(rows[receiver][-1], base[donor][-1])
        for invalid in [(0,0), (0,2), (2,1)]:
            with self.assertRaises(ValueError):
                signature_layout([0,1], invalid)

    def test_fixed_allocation_reproduces_old_sic_clocks_and_observations(self):
        for count in (0, 2, 11, 40):
            events = events_for_frame(count)
            for mask in ((), (0,2), (1,2,3), tuple(range(4))):
                grants = [air.DirectedGrant(f"p:{s}:{r}", r, s*4+r)
                          for s in range(4) if s not in mask for r in range(4)]
                old = air.run_frame(1, events, grants, 501)
                attempts, stats, nrb = run_event_groups(1, events, mask, None, 501)
                self.assertEqual(attempts,[a for a in old.attempts if a.kind == "event"])
                self.assertEqual(nrb, old.costs["gf_occupied_rb_slots"])
                self.assertEqual(stats,tuple(st if st.slot in mask else None for st in old.stats))

    def test_transfer_only_remaps_eligible_labels_with_same_fades_and_rbs(self):
        events = events_for_frame(80)
        fixed, _, fixed_rbs = run_event_groups(1, events, [0,1,3], None, 25)
        after, observations, nrbs = run_event_groups(1, events, [0,1,3], (3,0), 25)
        before = {a.mid:a for a in fixed}
        self.assertEqual(fixed_rbs, nrbs)
        self.assertIsNone(observations[2])
        self.assertEqual([s.opened if s else None for s in observations],[20,16,None,12])
        moved = set()
        for a in after:
            b = before[a.mid]
            self.assertEqual(a.rb,b.rb)
            if a.signature != b.signature:
                if a.slot == 3:
                    self.assertEqual(b.signature,15)
                    self.assertIn(a.signature,(12,13,14))
                elif a.slot == 0:
                    self.assertEqual(a.signature,15)
                else:
                    self.fail("Changed an unrelated or protected code")
                moved.add(a.slot)
            if a.slot in (1,2):
                self.assertEqual(a,b)
        self.assertEqual(moved,{0,3})
        expected_fields = {"slot","opened","idle","singleton","collision","decoded","visible_ns"}
        for obj in observations:
            if obj:
                self.assertEqual({f.name for f in fields(obj)}, expected_fields)
                self.assertEqual(obj.opened,obj.idle + obj.singleton + obj.collision)
                self.assertLess(obj.visible_ns,1_750_000)


if __name__ == "__main__":
    unittest.main()
