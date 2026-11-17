import unittest

from r20_6g_tsn.research import jf_r20_vq_su_endpoint_timing_diagnostic_v1 as D


class JfR20VqSuEndpointTimingDiagnosticV1Tests(unittest.TestCase):
    def test_u_slot_windows_are_two_symbols_and_inside_full_u_slot(self):
        contract = D.load_contract()
        windows = D.u_slot_windows(contract, 30720)
        self.assertEqual(len(windows), 13)
        self.assertEqual(windows[0], (15360, 17568))
        self.assertEqual(windows[-1], (28528, 30720))

    def test_one_ms_has_positive_but_hop_limited_region(self):
        result = D.diagnostic_summary()
        rows = {
            row["hop_count"]: row
            for row in result["endpoint_rows"]
            if row["deadline_ms"] == 1
        }
        self.assertTrue(rows[1]["minimum_positive_delay_feasible"])
        self.assertTrue(rows[2]["minimum_positive_delay_feasible"])
        self.assertFalse(rows[3]["minimum_positive_delay_feasible"])
        self.assertGreater(rows[1]["maximum_feasible_response_delay_ticks"], 0)

    def test_longer_deadlines_keep_a_causal_region(self):
        result = D.diagnostic_summary()
        for deadline in (2, 5):
            rows = [
                row
                for row in result["endpoint_rows"]
                if row["deadline_ms"] == deadline
            ]
            self.assertTrue(all(row["minimum_positive_delay_feasible"] for row in rows))

    def test_no_business_execution(self):
        result = D.diagnostic_summary()
        self.assertEqual(
            result["status"],
            "NONZERO_CAUSAL_SU_TIMING_REGION_EXISTS__RESPONSE_VALUE_AND_ERROR_MODEL_STILL_UNCLOSED",
        )
        for field in (
            "traffic_samples",
            "business_objectives_evaluated",
            "controllers_evaluated",
            "optimizer_constructions",
            "training_updates",
            "confirmation_accesses",
        ):
            self.assertEqual(result[field], 0)


if __name__ == "__main__":
    unittest.main()
