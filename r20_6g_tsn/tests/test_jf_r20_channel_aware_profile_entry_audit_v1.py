import unittest

from r20_6g_tsn.research.jf_r20_channel_aware_profile_entry_audit_v1 import run, vq_step


class ProfileEntryAuditTest(unittest.TestCase):
    def test_vq_step_matches_registered_projection(self):
        self.assertAlmostEqual(vq_step(2.0, 0.8, 3, 1), 3.4)
        self.assertEqual(vq_step(0.1, 0.5, 1, 2), 0.0)

    def test_vq_step_rejects_invalid_inputs(self):
        with self.assertRaises(ValueError):
            vq_step(-1.0, 0.8, 1, 1)
        with self.assertRaises(ValueError):
            vq_step(0.0, 1.1, 1, 1)
        with self.assertRaises(ValueError):
            vq_step(0.0, 0.8, -1, 1)

    def test_formal_entry_audit_passes_without_business_access(self):
        result = run(output_path=None)
        self.assertTrue(all(result["checks"].values()))
        self.assertEqual(
            result["decision"],
            "PASS_INDEPENDENT_ENTRY_AUDIT__ELIGIBLE_FOR_SEPARATE_NO_TRAINING_STAGE1_AUTHORIZATION",
        )
        self.assertTrue(all(value == 0 for value in result["execution"].values()))


if __name__ == "__main__":
    unittest.main()
