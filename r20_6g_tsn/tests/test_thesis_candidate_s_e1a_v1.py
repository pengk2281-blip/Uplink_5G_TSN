import unittest

from r20_6g_tsn.research.thesis_message_service_v1 import engine as E
from r20_6g_tsn.research.thesis_message_service_v1.controls import wire_finish
from r20_6g_tsn.research.thesis_candidate_s_e1a_v1 import run as S


class CandidateSE1APreflight(unittest.TestCase):
    def test_registered_roots_are_public_and_reachable(self):
        for signature in ("EV_FRESH", "EV_RETRY"):
            for group in (0, 1):
                env = S.build_root(signature, group)
                self.assertEqual(env.observation.index, 28)
                self.assertLess(max(r.release for r in env.observation.reports), S.tick(14))
                self.assertEqual(len({c.ue for a in E.legal_actions(env.observation) for c in a}), 5)

    def test_frozen_timing_is_non_degenerate(self):
        self.assertEqual([wire_finish(i)/E.MS for i in range(28, 33)],
                         [14.625, 15.0, 15.625, 16.0, 16.625])
        self.assertLessEqual(wire_finish(29), S.tick(15))
        self.assertLessEqual(wire_finish(31), S.tick("16.5"))
        self.assertGreater(wire_finish(32), S.tick("16.5"))

    def test_exact_probability_source(self):
        env = S.build_root("EV_FRESH", 0)
        action = max(E.legal_actions(env.observation), key=len)
        rows = tuple(S.outcome_rows(action))
        self.assertEqual(sum(p for _, p in rows), S.F(1))
        self.assertEqual(len(rows), 2**len(action))


if __name__ == "__main__":
    unittest.main()
