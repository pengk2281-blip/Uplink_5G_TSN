import unittest
from fractions import Fraction

from r20_6g_tsn.research import jf_r20_vq_su_keyed_replay_preflight_v1 as P
from r20_6g_tsn.research import jf_r20_vq_su_tape_archive_preflight_v1 as T


class JfR20VqSuKeyedReplayPreflightV1Tests(unittest.TestCase):
    def test_keyed_uniform_is_call_order_independent(self):
        tape = P.TapeRef("test/dev", 3)
        first = P.keyed_uniform(tape, "scenario", "message", "m0", 0)
        P.keyed_uniform(tape, "scenario", "unrelated", 99)
        second = P.keyed_uniform(tape, "scenario", "message", "m0", 0)
        self.assertEqual(first, second)

    def test_probability_thresholds_share_base_uniform(self):
        tape = P.TapeRef("test/dev", 0)
        classes = {f"m{i}": "event" for i in range(32)}
        low = P.KeyedSuOutcomes(tape, "scenario", Fraction(1, 4), Fraction(1, 4), classes)
        high = P.KeyedSuOutcomes(tape, "scenario", Fraction(3, 4), Fraction(3, 4), classes)
        low_detected = {m for m in classes if low.detected(m, 0)}
        high_detected = {m for m in classes if high.detected(m, 0)}
        low_data = {m for m in classes if low.tb_success(m, 0, 0)}
        high_data = {m for m in classes if high.tb_success(m, 0, 0)}
        self.assertTrue(low_detected.issubset(high_detected))
        self.assertTrue(low_data.issubset(high_data))
        self.assertTrue(all(low.access_unit(m, 0, 17) == high.access_unit(m, 0, 17) for m in classes))

    def test_access_refinement_reuses_uniform(self):
        tape = P.TapeRef("test/dev", 1)
        classes = {f"m{i}": "event" for i in range(32)}
        outcomes = P.KeyedSuOutcomes(tape, "scenario", Fraction(1, 2), Fraction(1, 2), classes)
        self.assertTrue(all(outcomes.access_unit(m, 0, 4) // 2 == outcomes.access_unit(m, 0, 2) for m in classes))

    def test_technical_arrivals_ignore_unrelated_coordinate_calls(self):
        contract = P.load_contract()
        tape_contract = T.load_contract()
        fixture = contract["technical_fixture"]
        tape = P.TapeRef(tape_contract["development_tapes"]["namespace"], 0)
        service = P.F._service_contract("frequency_disjoint_coexistence")
        first = P.technical_specs(tape, fixture, service)
        P.keyed_uniform(tape, fixture["scenario"], "unrelated", 123)
        second = P.technical_specs(tape, fixture, service)
        self.assertEqual(first, second)

    def test_full_reduced_preflight_passes_without_business_access(self):
        result = P.run_preflight()
        self.assertEqual(
            result["status"],
            "PASS_KEYED_SU_REPLAY_INVARIANCE__ALLOW_RESUMABLE_BOUNDED_SEARCH_RUNNER",
        )
        self.assertTrue(all(result["controls"].values()))
        self.assertEqual(result["technical_candidate_backend_pairs"], 32)
        self.assertEqual(result["technical_episode_replays"], 96)
        self.assertEqual(result["business_objectives_evaluated"], 0)
        self.assertEqual(result["evaluation_tape_accesses"], 0)


if __name__ == "__main__":
    unittest.main()
