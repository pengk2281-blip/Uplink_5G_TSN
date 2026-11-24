import unittest
from types import SimpleNamespace

from r20_6g_tsn.research.jf_industrial_mixed_access_v1 import (
    DirectedGrant,
    RecoveryNotice,
    access_frame_slot,
    directed_would_decode,
    gateway_ingress_ns,
    run_frame,
)


def arrivals(count, ready_ns=0):
    return [SimpleNamespace(mid=f"e:{ue}", ue=ue, ready_ns=ready_ns, payload_bytes=40)
            for ue in range(10, 10 + count)]


class SharedAccessTests(unittest.TestCase):
    def test_counterfactual_dedicated_draws_match_actual_successes_and_failures(self):
        saw = set()
        for frame in (1, 2, 3):
            grants = [DirectedGrant(f"p:{tile}", tile, tile) for tile in range(16)]
            result = run_frame(frame, [], grants, 823)
            for a in result.attempts:
                saw.add(a.success)
                self.assertEqual(a.success,
                                 directed_would_decode(a.ue, frame, 4 * a.slot + a.rb, 823))
        self.assertEqual(saw, {True, False})

    def test_generation_on_boundary_defers_and_gateway_clock_is_independent_of_feedback(self):
        self.assertEqual(access_frame_slot(0), (0, 1))
        self.assertEqual(access_frame_slot(375_000), (1, 0))
        self.assertEqual(access_frame_slot(1_000_000), (1, 1))
        result = run_frame(2, [], [DirectedGrant("p:0", 0, 15)], 42)
        self.assertEqual(result.attempts[0].feedback_ns, 2_607_033)
        self.assertEqual(gateway_ingress_ns(2, 15), 2_585_678)

    def test_replacing_one_gf_tile_preserves_unaffected_physical_choices(self):
        events = arrivals(140)
        open_frame = run_frame(0, events, [], 2)
        reserved = run_frame(0, events, [DirectedGrant("p:0", 0, 5)], 2)
        after = {a.mid: a for a in reserved.attempts if a.kind == "event"}
        for before in open_frame.attempts:
            if before.rb != 1:
                self.assertEqual((before.rb, before.signature),
                                 (after[before.mid].rb, after[before.mid].signature))
        self.assertEqual(sum(s.opened for s in reserved.stats), 60)
        for s in reserved.stats:
            self.assertEqual(s.opened, s.idle + s.singleton + s.collision)
        self.assertEqual(reserved.costs["occupied_rb_slots"], 4)
        self.assertEqual(reserved.costs["gf_attempts"], len(events))

    def test_anonymous_collision_does_not_create_recoverable_identity(self):
        events = arrivals(80)
        result = run_frame(0, events, [], 101)
        failure = next(a for a in result.attempts if a.reason == "collision")
        self.assertEqual(result.costs["recovery_grants"], 0)
        self.assertLess(result.stats[1].collision, len(events))
        grant = DirectedGrant(failure.mid, failure.ue, 0, "recovery")
        with self.assertRaisesRegex(ValueError, "identity report"):
            run_frame(1, [], [grant], 101)
        late = RecoveryNotice(failure.mid, failure.ue, 750_000, 2_000_000)
        with self.assertRaisesRegex(ValueError, "identity report"):
            run_frame(1, [], [grant], 101, [late])
        public = RecoveryNotice(failure.mid, failure.ue, 749_999, 2_000_000)
        self.assertEqual(run_frame(1, [], [grant], 101, [public]).costs["recovery_grants"], 1)

    def test_closed_pool_and_competing_directed_grants_are_charged_once(self):
        grants = [DirectedGrant(f"p:{rb}", rb, 4 + rb) for rb in range(4)]
        result = run_frame(0, arrivals(9), grants, 21)
        self.assertEqual(result.stats[1].opened, 0)
        self.assertEqual(result.costs["closed_pool_events"], 9)
        self.assertEqual(result.costs["gf_attempts"], 0)
        self.assertEqual(result.costs["occupied_rb_slots"], 4)
        self.assertTrue(all(a.feedback_ns is None for a in result.attempts if a.kind == "event"))
        with self.assertRaisesRegex(ValueError, "overlapping"):
            run_frame(0, [], grants + [DirectedGrant("p:other", 7, 4)], 21)


if __name__ == "__main__":
    unittest.main()
