import copy
import time
import unittest

from r20_6g_tsn.research.thesis_candidate_s_e1a_v1 import run as V1
from r20_6g_tsn.research.thesis_candidate_s_e1a_v2_calibration import run as V2


class CandidateSV2ComputePreflight(unittest.TestCase):
    def test_lazy_register_preserves_state_identity(self):
        env = V1.build_root("EV_FRESH", 0)
        budget = V2.DiagnosticBudget(time.monotonic(), time.monotonic(), 10)
        solver = V2.DiagnosticSolver(copy.deepcopy(env), 0, budget)
        first = solver.register(env)
        second = solver.register(env)
        self.assertEqual(first, second)
        self.assertEqual(budget.counters.register_calls, 2)
        self.assertEqual(budget.counters.stored_env_copies, 1)
        self.assertEqual(solver.hidden[first], V1.hidden_fingerprint(env))

    def test_instrumented_prune_is_exactly_v1_prune(self):
        points = (
            V1.Point((V1.F(1), V1.F(0), V1.F(0), V1.F(0), V1.F(4)), "b", "2"),
            V1.Point((V1.F(1), V1.F(0), V1.F(0), V1.F(0), V1.F(3)), "a", "1"),
            V1.Point((V1.F(0), V1.F(1), V1.F(0), V1.F(0), V1.F(2)), "c", "3"),
            V1.Point((V1.F(0), V1.F(0), V1.F(0), V1.F(0), V1.F(1)), "d", "4"),
        )
        budget = V2.DiagnosticBudget(time.monotonic(), time.monotonic(), 10)
        self.assertEqual(V2.instrumented_prune(points, budget), V1.prune(points))
        self.assertGreater(budget.counters.dominance_comparisons, 0)

    def test_registered_root_structure_is_unchanged(self):
        rows = V2.root_structure()
        self.assertEqual(rows["EV_FRESH/g0"]["actions"], 31)
        self.assertEqual(rows["EV_FRESH/g0"]["outcome_branches_sum"], 211)
        self.assertEqual(rows["EV_RETRY/g0"]["actions"], 46)
        self.assertEqual(rows["EV_RETRY/g0"]["outcome_branches_sum"], 341)


if __name__ == "__main__":
    unittest.main()
