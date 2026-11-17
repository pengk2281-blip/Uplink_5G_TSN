import unittest
from fractions import Fraction as F
from unittest.mock import patch

from r20_6g_tsn.research.thesis_candidate_u_e1a_causal_activation_v1 import run as R


class CandidateUE1ACausalActivationTests(unittest.TestCase):
    def test_formal_entry_requires_explicit_execution_flag(self):
        before = None if not R.OUT.exists() else tuple(
            sorted((path.name, path.stat().st_size, path.stat().st_mtime_ns)
                   for path in R.OUT.iterdir()))
        with patch.object(R.sys, "argv", ["run.py"]):
            with self.assertRaises(PermissionError):
                R.main()
        after = None if not R.OUT.exists() else tuple(
            sorted((path.name, path.stat().st_size, path.stat().st_mtime_ns)
                   for path in R.OUT.iterdir()))
        self.assertEqual(before, after)

    def test_all_four_decision_roots_are_public_and_distinct(self):
        fingerprints = set()
        for signature in ("EV_FRESH", "EV_RETRY"):
            for critical_group in (0, 1):
                root = R.build_root26(signature, critical_group)
                self.assertEqual(26, root.observation.index)
                self.assertFalse(root.observation.reports)
                fingerprints.add(R.U.state_key(root))
        self.assertEqual(4, len(fingerprints))

    def test_selection_tie_break_and_equivalent_stop(self):
        profiles = R.profiles()
        equal = (F(1), F(1), F(2), F(1), F(4))
        tables = {f"r{i}": {profile: equal for profile in profiles} for i in range(4)}
        selected = R.adjudicate(tables, {root: equal for root in tables})
        self.assertEqual("STOP_PROFILE_OUTCOME_EQUIVALENT", selected["decision"])
        self.assertEqual(profiles[0], selected["optimized_static_profile"])

    def test_gap_after_deadline_stop(self):
        profiles = R.profiles()
        p0, p1 = profiles[:2]
        low = (F(1), F(1), F(2), F(1), F(4))
        lower = (F(0), F(1), F(2), F(1), F(4))
        tables = {}
        for i in range(4):
            table = {profile: lower for profile in profiles}
            table[p0] = low
            table[p1] = lower
            tables[f"r{i}"] = table
        effective = {root: (F(2), F(1), F(2), F(1), F(4)) for root in tables}
        selected = R.adjudicate(tables, effective)
        self.assertEqual("STOP_GAP_AFTER_ACTIVATION_DEADLINE", selected["decision"])

    def test_no_effective_state_primary_gap_stop(self):
        profiles = R.profiles()
        best = (F(1), F(1), F(2), F(1), F(4))
        more_attempts = best[:4] + (F(5),)
        tables = {}
        for i in range(4):
            table = {profile: more_attempts for profile in profiles}
            table[profiles[0]] = best
            tables[f"r{i}"] = table
        effective = {root: best for root in tables}
        selected = R.adjudicate(tables, effective)
        self.assertEqual("STOP_NO_ACTIVATION_VALUE_UPPER_BOUND",
                         selected["decision"])

    def test_positive_primary_gap_with_component_loss_stops(self):
        profiles = R.profiles()
        p0, p1 = profiles[:2]
        protected_static = (F(2), F(2), F(2), F(2), F(4))
        total_better_but_unprotected = (F(4), F(1), F(2), F(2), F(4))
        low = (F(0), F(0), F(0), F(0), F(4))
        tables = {}
        for i in range(4):
            table = {profile: protected_static for profile in profiles}
            table[p1] = total_better_but_unprotected if i < 2 else low
            tables[f"r{i}"] = table
        effective = {
            root: max(table.values(), key=R.business_key)
            for root, table in tables.items()
        }
        selected = R.adjudicate(tables, effective)
        self.assertEqual("STOP_UNPROTECTED_FLOW_TRADEOFF", selected["decision"])
        self.assertEqual(p0, selected["optimized_static_profile"])

    def test_protected_root_adaptation_is_conditional_only(self):
        profiles = R.profiles()
        p0, p1 = profiles[:2]
        base = (F(1), F(1), F(2), F(1), F(4))
        better = (F(2), F(1), F(2), F(1), F(4))
        tables = {}
        for i in range(4):
            table = {profile: base for profile in profiles}
            table[p0 if i < 2 else p1] = better
            tables[f"r{i}"] = table
        effective = {root: R.aggregate([max(table.values(), key=R.business_key)])
                     for root, table in tables.items()}
        selected = R.adjudicate(tables, effective)
        self.assertEqual("CONDITIONAL_PASS_E1A_RECLAIM_TIMING_UNRESOLVED",
                         selected["decision"])
        self.assertTrue(all(all(flags)
                            for flags in selected["rootwise_component_protection"].values()))


if __name__ == "__main__":
    unittest.main()
