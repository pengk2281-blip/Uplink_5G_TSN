import unittest
from fractions import Fraction as F
from unittest.mock import patch

from r20_6g_tsn.research.thesis_candidate_u_e1a_protected_feasibility_v1 import run as R


class CandidateUProtectedFeasibilityTests(unittest.TestCase):
    def make_tables(self, protected_alternative):
        profiles = R.BASE.profiles()
        p0, p1, p2 = profiles[:3]
        base = (F(2), F(2), F(2), F(2), F(4))
        unprotected = (F(4), F(1), F(2), F(2), F(4))
        protected = (F(2), F(2), F(5, 2), F(2), F(4))
        low = (F(0), F(0), F(0), F(0), F(4))
        tables = {}
        for i in range(4):
            table = {profile: low for profile in profiles}
            table[p0] = base
            if i == 0:
                table[p1] = unprotected
                if protected_alternative:
                    table[p2] = protected
            tables[f"r{i}"] = table
        return tables, p0, p1, p2

    def test_unconstrained_false_negative_is_repaired(self):
        tables, p0, p1, p2 = self.make_tables(True)
        selected = R.adjudicate_protected(tables)
        self.assertEqual(p0, selected["optimized_static_profile"])
        self.assertEqual(p1, selected["unconstrained_profiles"]["r0"])
        self.assertEqual(p2, selected["protected_profiles"]["r0"])
        self.assertEqual("CONDITIONAL_PASS_PROTECTED_PROFILE_EXISTS",
                         selected["decision"])
        self.assertGreater(selected["protected_primary_gap"], 0)

    def test_no_protected_gain_stops(self):
        tables, p0, p1, _ = self.make_tables(False)
        selected = R.adjudicate_protected(tables)
        self.assertEqual(p1, selected["unconstrained_profiles"]["r0"])
        self.assertEqual(p0, selected["protected_profiles"]["r0"])
        self.assertEqual("STOP_NO_PROTECTED_CAUSAL_PROFILE", selected["decision"])
        self.assertEqual(0, selected["protected_primary_gap"])

    def test_full_table_serialization_has_all_profiles(self):
        profiles = R.BASE.profiles()
        table = {profile: (F(1), F(1), F(2), F(1), F(4)) for profile in profiles}
        rows = R.serialize_table(table)
        self.assertEqual(25, len(rows))
        self.assertEqual([list(profile) for profile in profiles],
                         [row["profile"] for row in rows])

    def test_entry_requires_explicit_authorization(self):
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


if __name__ == "__main__":
    unittest.main()
