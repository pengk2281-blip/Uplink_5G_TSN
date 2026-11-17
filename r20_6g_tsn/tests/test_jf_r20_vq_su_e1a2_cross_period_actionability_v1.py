from copy import deepcopy
import json
import unittest

from r20_6g_tsn.research import (
    jf_r20_vq_su_e1a2_cross_period_actionability_v1 as S,
)


class JfR20VqSuE1a2CrossPeriodActionabilityV1Tests(unittest.TestCase):
    def test_contract_freezes_reduced_development_only_screen(self):
        contract = S.load_contract()
        self.assertTrue(
            contract["status"].startswith("FROZEN_REDUCED_DEVELOPMENT_SCREEN")
        )
        self.assertEqual(contract["fixed_model"]["n_rb"], 1)
        self.assertEqual(contract["fixed_model"]["g"], 48)
        self.assertEqual(contract["development_split"]["evaluation_tapes"], [])
        self.assertEqual(contract["development_split"]["confirmation_tapes"], [])
        self.assertEqual(contract["execution_bounds"]["training_updates"], 0)

    def test_proportional_budget_is_integer_full_allocation(self):
        self.assertEqual(S.proportional_budget(28, 2.0, 8.4, 1.6), (2, 24, 2))
        congested = S.proportional_budget(28, 20.0, 30.0, 10.0)
        self.assertEqual(sum(congested), 28)
        self.assertTrue(
            all(isinstance(value, int) and value >= 0 for value in congested)
        )

    def test_reduced_cell_runs_with_public_observation_only(self):
        contract = deepcopy(S.load_contract())
        contract["fixed_model"]["arrival_periods"] = 4
        contract["fixed_model"]["drain_periods"] = 2
        contract["development_split"]["static_tuning_tapes"] = [0]
        contract["development_split"]["paired_probe_tapes"] = [1]
        cell = S.analyze_cell(
            contract,
            event_deadline_periods=2,
            response_delay_ticks=2208,
            reclaim_mode="no_cross_category_reclaim",
        )
        self.assertEqual(cell["data_lane_capacity"], 28)
        self.assertEqual(cell["static_candidate_tape_evaluations"], 435)
        self.assertEqual(
            set(cell["methods"]), {"stage_fixed", "public_backlog", "vq_dpp"}
        )
        self.assertTrue(
            all(
                all(method["public_observation_checks"].values())
                for method in cell["methods"].values()
            )
        )

    def test_formal_result_gate_arithmetic(self):
        result_path = (
            S.ROOT
            / "artifacts"
            / "jf_r20_vq_su_e1a2_cross_period_actionability_v1"
            / "results.json"
        )
        result = json.loads(result_path.read_text(encoding="utf-8"))
        contract = S.load_contract()
        self.assertEqual(result["cell_count"], 8)
        self.assertEqual(result["vq_increment_cell_count"], 0)
        self.assertEqual(result["public_rule_gain_cell_count"], 0)
        self.assertEqual(result["vq_gain_cell_count"], 0)
        self.assertTrue(result["controls"]["cell_count_matches_contract"])
        self.assertTrue(result["controls"]["fixed_geometry_preserved"])
        self.assertTrue(result["controls"]["all_public_observation_checks_pass"])
        self.assertEqual(result["controls"]["training_updates"], 0)
        self.assertEqual(result["controls"]["evaluation_tape_accesses"], 0)
        self.assertEqual(result["controls"]["confirmation_accesses"], 0)
        for cell in result["cells"]:
            for candidate_name, reference_name, comparison_name in (
                ("public_backlog", "stage_fixed", "public_backlog_vs_stage_fixed"),
                ("vq_dpp", "stage_fixed", "vq_dpp_vs_stage_fixed"),
                ("vq_dpp", "public_backlog", "vq_dpp_vs_public_backlog"),
            ):
                expected = S.comparison(
                    cell["methods"][candidate_name],
                    cell["methods"][reference_name],
                    contract["gates"],
                )
                self.assertEqual(expected, cell["comparisons"][comparison_name])


if __name__ == "__main__":
    unittest.main()
