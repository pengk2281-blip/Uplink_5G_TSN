import json
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class JfR20VqE1SuccessorProtocolV1Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.protocol = json.loads(
            (ROOT / "configs" / "jf_r20_vq_e1_successor_protocol_v1.json").read_text(
                encoding="utf-8"
            )
        )

    def test_protocol_preserves_three_project_elements(self):
        scope = self.protocol["scope"]
        self.assertIn("Rel-20/6GR", scope)
        self.assertIn("massive-event", scope)
        self.assertIn("periodic", scope)
        self.assertIn("debt-guided", scope)

    def test_relative_protection_and_periodic_vq_are_not_absolute_event_sla(self):
        target = self.protocol["objective_and_protection"]
        self.assertIn("optimized-static", target["periodic_protection"])
        self.assertIsNone(target["event_absolute_vq_target"])
        self.assertIn("rho_f=max", target["periodic_vq_target_rule"])
        self.assertEqual(
            self.protocol["observation_and_vq"]["event_true_unreported_arrivals"],
            "evaluation only",
        )

    def test_execution_remains_blocked_until_timing_and_error_close(self):
        self.assertTrue(self.protocol["status"].startswith("FROZEN_DESIGN_ONLY"))
        self.assertEqual(
            len(self.protocol["stage_gates"]["E1A_before_business_execution"]), 4
        )
        self.assertTrue(all(value == 0 for value in self.protocol["execution_bounds"].values()))


if __name__ == "__main__":
    unittest.main()
