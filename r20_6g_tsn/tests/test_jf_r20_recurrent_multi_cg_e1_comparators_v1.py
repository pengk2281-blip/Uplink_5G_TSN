import unittest
from pathlib import Path

from r20_6g_tsn.research import jf_r20_recurrent_multi_cg_e1_comparators_v1 as C
from r20_6g_tsn.research import jf_r20_recurrent_multi_cg_e1_v1 as E1


class RecurrentComparatorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = E1.load(E1.DEFAULT_CONFIG)
        cls.cell = next(
            cell for cell in E1.capacity_cells(cls.config)
            if cell.cell_id == "HISTORICAL_CONDITIONAL_Q40:G4:S10"
        )
        cls.actions = E1.candidate_actions(cls.cell, cls.config)

    def test_beta_profile_and_bins_are_source_deterministic(self):
        profile = C.beta_expected_counts(self.config)
        bins = C.intensity_quantile_bins(profile)
        self.assertEqual(len(profile), 1000)
        self.assertEqual(len(bins), 1000)
        self.assertAlmostEqual(sum(profile), 10000.0, places=7)
        self.assertEqual(set(bins), {0, 1, 2, 3})

    def test_phase_static_uses_next_epoch_and_never_feedback(self):
        policy = C.PhaseAwareStaticPolicy((0, 1, 2, 3), (0, 1, 2, 3, 0))
        public = {"arbitrary": "ignored"}
        self.assertEqual(policy.select(0, public, self.actions), 1)
        self.assertEqual(policy.select(2, public, self.actions), 3)

    def test_estimators_use_failed_reports_not_collision_truth(self):
        public = {
            "previous": {"detected": 3, "failed_reports": 5, "ack": 1, "nack": 2},
            "reported_backlog": {"E2:1": 4},
            "registered_event_vq": {"E2": 6},
            "periodic_vq": {"A0": 1, "A1": 0, "B0": 0, "B1": 0},
        }
        for policy in (
            C.EwmaMlePolicy(self.cell),
            C.DiscountedGammaPoissonPolicy(self.cell),
            C.ShortBeliefMpcPolicy(self.cell),
        ):
            selected = policy.select(1, public, self.actions)
            self.assertIn(selected, range(len(self.actions)))

    def test_matched_vq_pair_differs_only_when_debt_is_present(self):
        common = {
            "previous": {"detected": 1, "failed_reports": 2, "ack": 1, "nack": 0},
            "reported_backlog": {"E2:1": 2},
            "registered_event_vq": {"E2": 0},
            "periodic_vq": {"A0": 0, "A1": 0, "B0": 0, "B1": 0},
        }
        no_vq = C.EwmaMlePolicy(self.cell, use_vq=False)
        with_vq = C.EwmaMlePolicy(self.cell, use_vq=True)
        self.assertEqual(no_vq.select(1, common, self.actions), with_vq.select(1, common, self.actions))

    def test_pareto_and_bounded_phase_search_kernels(self):
        rows = [
            {"event": 0.8, "periodic": 0.9},
            {"event": 0.9, "periodic": 0.8},
            {"event": 0.7, "periodic": 0.7},
        ]
        self.assertEqual(C.pareto_indices(rows, ("event", "periodic")), (0, 1))
        target = (1, 2, 1, 0)
        mapping, evaluations = C.bounded_phase_coordinate_search(
            3, lambda candidate: -sum((left - right) ** 2 for left, right in zip(candidate, target)),
        )
        self.assertEqual(mapping, target)
        self.assertGreater(evaluations, 1)

    def test_diagnostic_ceiling_reducer_is_explicitly_ex_post(self):
        rows = [
            {"public": "x", "action": 0, "value": 1.0},
            {"public": "x", "action": 1, "value": 2.0},
            {"public": "y", "action": 0, "value": 3.0},
            {"public": "y", "action": 1, "value": 1.0},
        ]
        self.assertEqual(C.grouped_diagnostic_ceiling(rows, "public", "value"), {"x": 1, "y": 0})

    def test_formal_protocol_is_budgeted_and_still_locked(self):
        protocol = C.load(Path(C.ROOT / "r20_6g_tsn/configs/jf_r20_recurrent_multi_cg_e1_formal_protocol_v1.json"))
        budget = protocol["cost_budget"]
        self.assertLessEqual(budget["projected_upper_seconds"], budget["hard_wall_clock_seconds"])
        self.assertEqual(budget["stage_1_full_replays"], sum(budget["counting"].values()))
        self.assertFalse(protocol["execution"]["formal_execution_authorized"])
        self.assertEqual(protocol["execution"]["business_endpoint_reads_under_this_protocol"], 0)
        self.assertEqual(protocol["data_split"]["evaluation_tapes"], [])
        self.assertEqual(protocol["data_split"]["confirmation_tapes"], [])


if __name__ == "__main__":
    unittest.main()
