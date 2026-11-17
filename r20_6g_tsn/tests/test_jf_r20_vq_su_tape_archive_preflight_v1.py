import unittest
from fractions import Fraction

from r20_6g_tsn.research import jf_r20_vq_su_tape_archive_preflight_v1 as P


class JfR20VqSuTapeArchivePreflightV1Tests(unittest.TestCase):
    def test_exact_archive_is_order_invariant(self):
        rows = P._archive_fixture()
        self.assertEqual(P._archive_labels(rows), P._archive_labels(tuple(reversed(rows))))
        self.assertEqual(
            P._archive_labels(rows),
            ("a0_tradeoff", "balanced", "event", "periodic"),
        )

    def test_exact_rates_do_not_depend_on_float_rounding(self):
        vector = P.ExactMetricVector((1, 2, 3, 4, 5), (3, 3, 3, 4, 5))
        self.assertEqual(vector.rates()[0], Fraction(1, 3))
        self.assertEqual(vector.rates()[-1], Fraction(1, 1))

    def test_calendar_id_is_immutable(self):
        archive = P.ParetoArchive()
        archive.add("c0", P.ExactMetricVector((1, 1, 1, 1, 1), (2, 2, 2, 2, 2)))
        with self.assertRaises(ValueError):
            archive.add("c0", P.ExactMetricVector((2, 1, 1, 1, 1), (2, 2, 2, 2, 2)))

    def test_ledger_requires_complete_frozen_tape_batch(self):
        tapes = ("d0", "d1", "d2", "d3")
        ledger = P.ReplayLedger(
            {"primary": 7, "challenger_seed": 4, "challenger_local": 4, "total": 15},
            tapes,
        )
        ledger.charge_calendar("primary", "c0", tapes)
        with self.assertRaises(ValueError):
            ledger.charge_calendar("primary", "partial", tapes[:3])
        with self.assertRaises(OverflowError):
            ledger.charge_calendar("primary", "c1", tapes)

    def test_probability_grid_is_predeclared_and_complete(self):
        grid = P.probability_grid(P.load_contract())
        self.assertEqual(len(grid), 25)
        self.assertEqual(grid[0], (Fraction(0), Fraction(0)))
        self.assertEqual(grid[-1], (Fraction(1), Fraction(1)))

    def test_preflight_keeps_business_closed(self):
        result = P.preflight_summary()
        self.assertEqual(
            result["status"],
            "PASS_TAPE_ARCHIVE_ACCOUNTING_PREFLIGHT__CONDITIONAL_GRID_FROZEN__BUSINESS_STILL_CLOSED",
        )
        self.assertTrue(all(result["controls"].values()))
        self.assertEqual(result["business_objectives_evaluated"], 0)
        self.assertEqual(result["confirmation_accesses"], 0)


if __name__ == "__main__":
    unittest.main()
