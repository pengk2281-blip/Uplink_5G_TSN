import unittest

from generate_paper_figures_v2 import (
    fig67_profile_metadata,
    gateway_aos_slots,
    make_sim,
    parse_injection_counts,
    validate_fig67_profile_for_figures,
)
from mcg_gf_noma_v3 import TransmissionResult
from probe_agent_fig67 import agent_model_path, improvement_metrics
from scan_beta_peak_window import peak_window_indices, parse_window_half_widths
from scan_5g_sensitivity import case_seed, parse_flow_mix_grid, parse_int_grid
from scan_5g_sensitivity import select_peak_window
from scan_path_loss_eta import normalized_abs_error, parse_float_grid
from simulation_v4 import fig67_success_count, paper_aos_gate_allows
from system_model_v3 import Flow, FlowType, SystemParameters


class PaperAssumptionTests(unittest.TestCase):
    def test_fig67_default_counts_bs_decoded_flows_not_deadline_filtered(self):
        params = SystemParameters()
        flow = Flow(
            flow_id=1,
            device_id=1,
            flow_type=FlowType.EMERGENCY_STOP,
            generation_time=0.0,
            deadline=0.125,
            deadline_slots=1,
            hop_count=3,
        )
        result = TransmissionResult(
            flow_id=1,
            device_id=1,
            success=True,
            latency_slots=4,
            stage="gf",
            deadline_satisfied=False,
        )

        self.assertEqual(
            fig67_success_count([flow], [result], params.slot_duration_ms),
            1,
        )
        self.assertEqual(
            fig67_success_count(
                [flow],
                [result],
                params.slot_duration_ms,
                metric="deadline_satisfied",
            ),
            0,
        )

    def test_paper_aos_gate_uses_hop_only_tpre_without_cqf_alignment_margin(self):
        params = SystemParameters()
        flow = Flow(
            flow_id=2,
            device_id=2,
            flow_type=FlowType.CLOSED_LOOP,
            generation_time=0.0,
            deadline=0.5,
            deadline_slots=4,
            hop_count=4,
            aos=0,
        )
        flow.path = [0, 1, 2, 3, 4]

        self.assertTrue(paper_aos_gate_allows(params, flow, slot=0))

    def test_stratified_frame_gateway_aos_can_expose_expired_emergency_flows(self):
        params = SystemParameters()
        flow = Flow(
            flow_id=1,
            device_id=1,
            flow_type=FlowType.EMERGENCY_STOP,
            generation_time=0.0,
            deadline=1.0,
            deadline_slots=8,
            hop_count=3,
            aos=0,
        )
        flow.path = [0, 1, 2, 3]

        flow.aos = gateway_aos_slots(params, flow, model="stratified_frame")

        self.assertEqual(flow.aos, 7)
        self.assertFalse(paper_aos_gate_allows(params, flow, slot=0))

    def test_parse_injection_counts_accepts_csv_and_ranges(self):
        self.assertEqual(parse_injection_counts("60000"), [60000])
        self.assertEqual(parse_injection_counts("5000,20000,60000"), [5000, 20000, 60000])
        self.assertEqual(parse_injection_counts("5000-15000:5000"), [5000, 10000, 15000])

    def test_eta_scan_grid_and_error_helpers(self):
        self.assertEqual(parse_float_grid("1.0,2.5"), [1.0, 2.5])
        self.assertEqual(parse_float_grid("1.0-2.0:0.5"), [1.0, 1.5, 2.0])
        self.assertAlmostEqual(normalized_abs_error(80.0, 100.0), 0.2)

    def test_5g_sensitivity_grid_helpers(self):
        self.assertEqual(parse_int_grid("1,3-5:1"), [1, 3, 4, 5])
        self.assertEqual(
            parse_flow_mix_grid("0.3/0.6/0.1;0.2/0.7/0.1"),
            [(0.3, 0.6, 0.1), (0.2, 0.7, 0.1)],
        )
        self.assertEqual(case_seed(42, 3), 45)
        with self.assertRaises(ValueError):
            parse_flow_mix_grid("0.5/0.5/0.5")

    def test_5g_sensitivity_peak_window_modes_are_explicit(self):
        results = {
            "flow_counts_avg": [1, 5, 9, 5, 1],
            "gb_enhanced_avg": [1, 2, 3, 10, 1],
            "mcg_no_gb_avg": [1, 2, 3, 5, 1],
            "peak_window": (0, 1),
        }
        self.assertEqual(select_peak_window(results, "default", 1), (0, 1))
        self.assertEqual(select_peak_window(results, "actual_peak", 1), (1, 4))
        self.assertEqual(select_peak_window(results, "oracle_improvement", 0), (3, 4))

    def test_agent_probe_helpers(self):
        self.assertEqual(
            str(agent_model_path("heavy", "beta")).replace("\\", "/"),
            "models/cmappo_heavy_beta.pt",
        )
        metrics = improvement_metrics(
            {
                "gb_enhanced_avg": [2.0, 4.0, 6.0],
                "mcg_no_gb_avg": [1.0, 2.0, 3.0],
                "peak_window": (1, 3),
            }
        )
        self.assertAlmostEqual(metrics["overall"], 100.0)
        self.assertAlmostEqual(metrics["peak"], 100.0)

    def test_beta_peak_window_helpers(self):
        self.assertEqual(parse_window_half_widths("0,2-4:1"), [0, 2, 3, 4])
        self.assertEqual(peak_window_indices(10, 4, 0), (4, 5))
        self.assertEqual(peak_window_indices(10, 0, 2), (0, 3))
        self.assertEqual(peak_window_indices(10, 9, 2), (7, 10))

    def test_fig67_assumption_profile_is_explicit_and_default_safe(self):
        default_sim = make_sim(10000, 5, "beta", "light", 1000)
        self.assertEqual(default_sim.params.path_loss_exponent, 4.0)
        self.assertEqual(default_sim.params.gb_polling_ctus_per_reserved_slot, 1)

        candidate_sim = make_sim(
            10000,
            5,
            "beta",
            "light",
            1000,
            fig67_assumption_profile="beta_peak_candidate",
        )
        self.assertEqual(candidate_sim.params.path_loss_exponent, 2.0)
        self.assertEqual(candidate_sim.params.gb_polling_ctus_per_reserved_slot, 3)
        self.assertEqual(candidate_sim.params.flow_type_probabilities, (0.3, 0.6, 0.1))

        metadata = fig67_profile_metadata("beta_peak_candidate")
        self.assertEqual(metadata["profile"], "beta_peak_candidate")
        self.assertFalse(metadata["paper_public_default"])
        self.assertIn("eta", metadata["unpublished_assumptions"])
        validate_fig67_profile_for_figures("paper_public", {6, 7})
        validate_fig67_profile_for_figures("beta_peak_candidate", {6})
        with self.assertRaises(ValueError):
            validate_fig67_profile_for_figures("beta_peak_candidate", {7})

    def test_reproduction_package_exposes_fig67_profiles_and_aliases(self):
        from reproduction.assumptions import (
            PAPER_TARGETS,
            fig67_profile_metadata as shared_metadata,
            validate_fig67_profile_for_figures as shared_validate,
        )

        self.assertEqual(PAPER_TARGETS[("poisson", "heavy")]["target"], 40.13)
        self.assertEqual(shared_metadata("paper_public"), fig67_profile_metadata("paper_public"))
        beta_candidate = shared_metadata("beta_peak_candidate")
        ceiling_candidate = shared_metadata("ceiling_candidate")
        self.assertEqual(beta_candidate["profile"], "beta_peak_candidate")
        self.assertEqual(ceiling_candidate["profile"], "ceiling_candidate")
        self.assertEqual(
            beta_candidate["path_loss_exponent"],
            ceiling_candidate["path_loss_exponent"],
        )
        self.assertEqual(
            beta_candidate["gb_polling_ctus_per_reserved_slot"],
            ceiling_candidate["gb_polling_ctus_per_reserved_slot"],
        )
        self.assertFalse(shared_metadata("ceiling_candidate")["paper_public_default"])
        shared_validate("ceiling_candidate", {6})
        with self.assertRaises(ValueError):
            shared_validate("ceiling_candidate", {7})

    def test_reproduction_grid_helpers_match_existing_helpers(self):
        from reproduction.grids import (
            parse_float_grid as shared_float_grid,
            parse_flow_mix_grid as shared_flow_mix_grid,
            parse_injection_counts as shared_injection_counts,
            parse_int_grid as shared_int_grid,
            parse_window_half_widths as shared_window_half_widths,
        )

        self.assertEqual(shared_float_grid("1.0-2.0:0.5"), parse_float_grid("1.0-2.0:0.5"))
        self.assertEqual(shared_int_grid("1,3-5:1"), parse_int_grid("1,3-5:1"))
        self.assertEqual(
            shared_flow_mix_grid("0.3/0.6/0.1;0.2/0.7/0.1"),
            parse_flow_mix_grid("0.3/0.6/0.1;0.2/0.7/0.1"),
        )
        self.assertEqual(shared_window_half_widths("0,2-4:1"), parse_window_half_widths("0,2-4:1"))
        self.assertEqual(shared_injection_counts("5000-15000:5000"), [5000, 10000, 15000])
        self.assertEqual(shared_injection_counts("5000-15000"), [5000, 10000, 15000])

    def test_reproduction_scoring_matches_existing_peak_helpers(self):
        from reproduction.scoring import (
            improvement_metrics as shared_improvement_metrics,
            normalized_abs_error as shared_normalized_abs_error,
            score_cases,
            select_peak_window as shared_select_peak_window,
        )

        results = {
            "flow_counts_avg": [1, 5, 9, 5, 1],
            "gb_enhanced_avg": [1, 2, 3, 10, 1],
            "mcg_no_gb_avg": [1, 2, 3, 5, 1],
            "peak_window": (0, 1),
        }
        self.assertAlmostEqual(shared_normalized_abs_error(80.0, 100.0), 0.2)
        self.assertEqual(shared_select_peak_window(results, "actual_peak", 1), (1, 4))
        self.assertAlmostEqual(shared_improvement_metrics(results)["overall"], 41.66666666666667)
        scored = score_cases({
            "a": {"value": 80.0, "target": 100.0},
            "b": {"value": 10.0, "target": 20.0},
        })
        self.assertAlmostEqual(scored["absolute_l1"], 30.0)
        self.assertAlmostEqual(scored["normalized_l1"], 0.7)

    def test_reproduction_fig67_make_sim_from_profile_matches_existing_make_sim(self):
        from reproduction.fig67 import make_sim_from_profile

        shared = make_sim_from_profile(10000, 5, "beta", "light", 1000, "paper_public")
        existing = make_sim(10000, 5, "beta", "light", 1000, "paper_public")
        self.assertEqual(shared.params.path_loss_exponent, existing.params.path_loss_exponent)
        self.assertEqual(
            shared.params.gb_polling_ctus_per_reserved_slot,
            existing.params.gb_polling_ctus_per_reserved_slot,
        )
        self.assertEqual(shared.params.flow_type_probabilities, existing.params.flow_type_probabilities)

    def test_reproduction_results_metadata_marks_non_public_profiles(self):
        from reproduction.results import build_result_metadata

        metadata = build_result_metadata(
            profile="ceiling_candidate",
            num_subframes=120,
            eval_runs=2,
            seed=42,
            peak_window_mode="actual_peak",
            peak_window_half_width=6,
        )
        self.assertEqual(metadata["profile"], "ceiling_candidate")
        self.assertFalse(metadata["paper_public_default"])
        self.assertIn("eta", metadata["unpublished_assumptions"])

    def test_5g_sensitivity_scan_uses_shared_error_helpers_and_metadata(self):
        import scan_5g_sensitivity as scanner

        original_run_case = scanner._run_case

        def fake_run_case(*args, **kwargs):
            return {"overall": 40.13, "peak": 100.0, "peak_window_lo": 1, "peak_window_hi": 3}

        scanner._run_case = fake_run_case
        try:
            result = scanner.scan_sensitivity(
                etas=[4.0],
                gb_polling_ctus_values=[1],
                flow_mixes=[(0.3, 0.6, 0.1)],
                num_subframes=4,
                eval_runs=1,
                base_seed=42,
            )
        finally:
            scanner._run_case = original_run_case

        self.assertEqual(result["metadata"]["profile"], "paper_public")
        self.assertTrue(result["metadata"]["paper_public_default"])
        self.assertEqual(len(result["rows"]), 1)


if __name__ == "__main__":
    unittest.main()
