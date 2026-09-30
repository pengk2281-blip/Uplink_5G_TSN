import unittest
from pathlib import Path

from reproduction.entrypoints.generate_paper_figures_v2 import (
    build_plot_metadata,
    fig67_profile_metadata,
    gateway_aos_slots,
    make_sim,
    parse_injection_counts,
    validate_fig67_profile_for_figures,
)
from reproduction.core.mcg_gf_noma_v3 import TransmissionResult
from reproduction.grids import (
    parse_float_grid,
    parse_flow_mix_grid,
    parse_int_grid,
    parse_window_half_widths,
)
from reproduction.scoring import (
    improvement_metrics,
    normalized_abs_error,
    peak_window_indices,
    select_peak_window,
)
from reproduction.core.simulation_v4 import fig67_success_count, paper_aos_gate_allows
from reproduction.core.system_model_v3 import Flow, FlowType, SystemParameters, create_system

# scan_5g_sensitivity.py and compare_fig67_profiles.py were archived to
# archive/scripts/ during project cleanup. Tests that depend on them are
# skipped unless the module is importable (e.g. when archive/scripts/ is
# added to sys.path for diagnostic runs).
try:
    import scan_5g_sensitivity as _scan_5g_sensitivity
    _SCAN_5G_SENSITIVITY_AVAILABLE = True
except ImportError:
    _SCAN_5G_SENSITIVITY_AVAILABLE = False

try:
    import compare_fig67_profiles as _compare_fig67_profiles
    _COMPARE_FIG67_PROFILES_AVAILABLE = True
except ImportError:
    _COMPARE_FIG67_PROFILES_AVAILABLE = False


# These trivial helpers were previously imported from archived scan scripts
# (archive/scripts/probe_agent_fig67.py and scan_5g_sensitivity.py).
# Inlined here to avoid depending on archived modules.
def agent_model_path(scenario: str, distribution: str, models_dir: Path = Path("artifacts/legacy_5g/models")) -> Path:
    return models_dir / f"cmappo_{scenario}_{distribution}.pt"


def case_seed(base_seed: int, case_index: int) -> int:
    return int(base_seed) + int(case_index)


def create_system_for_test(params=None):
    if params is None:
        return create_system()
    system_model = __import__("reproduction.core.system_model_v3", fromlist=["*"])
    channel_model = system_model.ChannelModel(params)
    frame_structure = system_model.FrameStructure(params)
    sic_decoder = system_model.SICDecoder(params, channel_model)
    return params, channel_model, frame_structure, sic_decoder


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

    def test_fig67_first_subframe_pairs_gb_and_mcg_gf_randomness(self):
        import contextlib
        import io
        import numpy as np
        from reproduction.core.simulation_v4 import FullSimulationV4

        np.random.seed(1)
        sim = FullSimulationV4(
            num_devices=50000,
            num_subframes=1,
            distribution="poisson",
            t_sub=1000,
        )
        with contextlib.redirect_stdout(io.StringIO()):
            results = sim.run_5g_side_comparison(
                num_runs=1,
                paired_framework_randomness=True,
            )

        self.assertEqual(results["flow_counts_avg"][0], 46.0)
        self.assertEqual(
            results["gb_enhanced_avg"][0],
            results["mcg_no_gb_avg"][0],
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
        # Round 9 fix: paper_aos_gate_allows uses g_m_t = slot - generation_slot
        # (not flow.aos directly). At injection time the flow has already spent
        # flow.aos slots in 5G delay, so slot = generation_slot + flow.aos = 7.
        # g_m_t = 7, delay_5g = 7*0.125 = 0.875ms, tsn_delay = 3*0.125 = 0.375ms,
        # total = 1.25ms > 1.0ms deadline → gate rejects.
        self.assertFalse(paper_aos_gate_allows(params, flow, slot=flow.aos))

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

    def test_paper_peak_centers_the_actual_flow_peak(self):
        """paper_peak follows the paper text literally instead of oracle fitting."""
        from reproduction.scoring import select_peak_window as shared_select

        results = {
            "flow_counts_avg": [10, 50, 60, 55, 10, 5],
            "gb_enhanced_avg": [1, 2, 3, 5, 8, 12],
            "mcg_no_gb_avg": [1, 1, 2, 3, 4, 2],
            "peak_window": (0, 1),
        }
        # paper_peak with half_width=1: center on idx 2, the maximum flow count.
        self.assertEqual(shared_select(results, "paper_peak", 1), (1, 4))
        # oracle finds the low-traffic tail at idx 5 -> (4,6) -> 400%
        self.assertEqual(shared_select(results, "oracle_improvement", 1), (4, 6))
        # paper_peak != oracle: proves the paper-public mode is not tuned to improvement.
        self.assertNotEqual(
            shared_select(results, "paper_peak", 1),
            shared_select(results, "oracle_improvement", 1),
        )

    def test_agent_probe_helpers(self):
        self.assertEqual(
            str(agent_model_path("heavy", "beta")).replace("\\", "/"),
            "artifacts/legacy_5g/models/cmappo_heavy_beta.pt",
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
        # make_sim applies the calibration track after constructing the public
        # profile. R101 (2026-08-26): the light-side R59 knobs were removed
        # (P100 ablation D-tie + P101 G1-G5) — light now uses the paper-literal
        # polling=4.0, same as heavy and fidelity.
        self.assertEqual(default_sim.params.gb_polling_ctus_per_reserved_slot, 4.0)

        public_metadata = fig67_profile_metadata("paper_public")
        self.assertEqual(public_metadata["path_loss_exponent"], 4.0)
        self.assertIn("actual flow peak", public_metadata["peak_window_interpretation"])
        self.assertNotIn("eta=5.5", public_metadata["evidence"])
        # R71 (2026-08-22): Table III publishes eta=4 -> d^-4 directly; the
        # production exponent was already 4.0, so "eta" is no longer an
        # unpublished assumption.
        self.assertNotIn("eta", public_metadata["unpublished_assumptions"])
        self.assertIn("Table III", public_metadata["evidence"])

        from reproduction.fig67 import make_sim_from_profile

        candidate_sim = make_sim_from_profile(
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
        # R71: eta=4 published in Table III — no longer unpublished anywhere;
        # this diagnostic profile's exponent=2.0 now contradicts the published
        # value and is retained as history only.
        self.assertNotIn("eta", metadata["unpublished_assumptions"])
        validate_fig67_profile_for_figures("paper_public", {6, 7})
        validate_fig67_profile_for_figures("beta_peak_candidate", {6})
        with self.assertRaises(ValueError):
            validate_fig67_profile_for_figures("beta_peak_candidate", {7})

    def test_plot_metadata_records_actual_fig10_plot_mode_separately(self):
        metadata = build_plot_metadata(
            selected_figures={10},
            output_dir="artifacts/legacy_5g/figures",
            results_path="artifacts/legacy_5g/results/paper_figures_results.pkl",
            utilization_mode="queue_occupied",
            gateway_aos_model="stratified_with_tail",
            fig910_assumption_profile={"profile": "fig910_aos_tail"},
        )

        self.assertEqual(metadata["selected_figures"], [10])
        self.assertEqual(metadata["fig10_utilization_mode"], "queue_occupied")
        self.assertEqual(metadata["gateway_aos_model"], "stratified_with_tail")
        self.assertEqual(
            metadata["fig910_assumption_profile"]["profile"],
            "fig910_aos_tail",
        )
        self.assertEqual(metadata["source_results_file"], "artifacts/legacy_5g/results/paper_figures_results.pkl")
        self.assertEqual(metadata["output_dir"], "artifacts/legacy_5g/figures")
        self.assertIn("plotted_at", metadata)

    def test_plot_metadata_records_fig910_profile_for_fig9_only_plots(self):
        metadata = build_plot_metadata(
            selected_figures={9},
            output_dir="artifacts/legacy_5g/figures",
            results_path="artifacts/legacy_5g/results/paper_figures_results.pkl",
            utilization_mode="psfp_metered",
            gateway_aos_model="stratified_frame",
            fig910_assumption_profile={"profile": "fig910_public"},
        )

        self.assertIsNone(metadata["fig10_utilization_mode"])
        self.assertEqual(metadata["gateway_aos_model"], "stratified_frame")
        self.assertEqual(
            metadata["fig910_assumption_profile"]["profile"],
            "fig910_public",
        )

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

    def test_generator_does_not_keep_inline_fig67_profile_fallback(self):
        from pathlib import Path

        source = Path("reproduction/entrypoints/generate_paper_figures_v2.py").read_text(encoding="utf-8")

        self.assertIn("from reproduction.assumptions import", source)
        self.assertNotIn("Inline fallbacks", source)
        self.assertNotIn("except ImportError:\n    # ---- Inline fallbacks", source)

    def test_reproduction_scoring_reports_scg_comparison_when_available(self):
        from reproduction.scoring import improvement_metrics as shared_improvement_metrics

        metrics = shared_improvement_metrics(
            {
                "gb_enhanced_avg": [2.0, 4.0],
                "mcg_no_gb_avg": [1.0, 2.0],
                "scg_avg": [1.0, 1.0],
                "peak_window": (0, 2),
            }
        )

        self.assertAlmostEqual(metrics["overall"], 100.0)
        self.assertAlmostEqual(metrics["overall_scg"], 200.0)
        self.assertAlmostEqual(metrics["peak"], 100.0)
        self.assertAlmostEqual(metrics["peak_scg"], 200.0)

    def test_fig910_helpers_live_in_reproduction_module_with_legacy_aliases(self):
        from reproduction.entrypoints import generate_paper_figures_v2 as generator
        import reproduction.fig910 as fig910

        self.assertIs(generator._build_tsn_arrivals, fig910.build_tsn_arrivals)
        self.assertIs(generator._simulate_tsn_scheduler, fig910.simulate_tsn_scheduler)
        self.assertIs(generator.gateway_aos_slots, fig910.gateway_aos_slots)
        self.assertIs(generator.TSN_GROUPS, fig910.TSN_GROUPS)
        self.assertIs(generator.UTILIZATION_MODE_IDS, fig910.UTILIZATION_MODE_IDS)

    def test_fig910_module_scheduler_keeps_deterministic_small_case(self):
        import numpy as np
        import reproduction.fig910 as fig910

        params = SystemParameters()
        np.random.seed(7)
        arrivals = fig910.build_tsn_arrivals(
            params,
            total_count=20,
            distribution="poisson",
            flow_types=fig910.TSN_GROUPS["cl_la"],
            num_subframes=4,
        )
        result = fig910.simulate_tsn_scheduler(
            params,
            arrivals,
            "aos_cqf",
            preserve_arrival_slot=True,
            aos_priority_order=False,
        )

        self.assertEqual(sum(len(batch) for batch in arrivals), 20)
        self.assertEqual(sorted(result["utilization_modes"]), sorted(fig910.UTILIZATION_MODE_IDS))
        self.assertGreaterEqual(result["success"], 0.0)
        self.assertLessEqual(result["success"], result["injected"])

    def test_fig910_beta_distribution_uses_paper_parameters(self):
        import numpy as np
        import reproduction.fig910 as fig910

        self.assertEqual(fig910.TSN_BETA_PARAMETERS, (3.0, 4.0))

        np.random.seed(123)
        counts = fig910.arrival_counts(60000, "beta", 1000)
        peak_fraction = int(np.argmax(counts)) / 999.0

        self.assertGreater(peak_fraction, 0.30)
        self.assertLess(peak_fraction, 0.50)

    def test_fig910_aos_tail_model_is_exposed_as_unpublished_assumption(self):
        import reproduction.fig910 as fig910

        self.assertIn("stratified_with_tail", fig910.GATEWAY_AOS_MODELS)
        self.assertIn(
            "stratified_with_tail",
            fig910.UNPUBLISHED_FIG910_ASSUMPTIONS,
        )

    def test_fig910_assumption_profiles_resolve_models_and_metadata(self):
        import reproduction.fig910 as fig910

        public = fig910.resolve_fig910_assumption_profile("fig910_public")
        # 2026-08-15 fix: utilization_mode switched back from "psfp_metered"
        # to "queue_occupied" (occupied/capacity). Rationale: psfp_metered
        # uses the SAME arrived denominator for AoS and CQF, so relative
        # improvement mathematically collapses to the Fig.9(b) success-count
        # gain (~82%) and can never match the paper's "up to 50%" for
        # Fig.10(d). queue_occupied reproduces paper Fig.10(c)(d) absolute
        # levels (CQF ~44%, AoS ~85% at 60k injections).
        self.assertEqual(public["utilization_mode"], "queue_occupied")
        self.assertEqual(public["gateway_aos_model"], "stratified_frame")
        self.assertTrue(public["metadata"]["paper_public_default"])
        self.assertIn("gateway_aos_distribution", public["metadata"]["unpublished_assumptions"])

        tail = fig910.resolve_fig910_assumption_profile("fig910_aos_tail")
        self.assertEqual(tail["utilization_mode"], "queue_occupied")
        self.assertEqual(tail["gateway_aos_model"], "stratified_with_tail")
        self.assertFalse(tail["metadata"]["paper_public_default"])
        self.assertIn("stratified_with_tail", tail["metadata"]["unpublished_assumptions"])

    def test_fig910_assumption_profile_allows_explicit_cli_overrides(self):
        import reproduction.fig910 as fig910

        resolved = fig910.resolve_fig910_assumption_profile(
            "fig910_public",
            utilization_mode="forwarding_only",
            gateway_aos_model="feasible_budget",
        )

        self.assertEqual(resolved["utilization_mode"], "forwarding_only")
        self.assertEqual(resolved["gateway_aos_model"], "feasible_budget")
        self.assertEqual(
            resolved["metadata"]["overrides"],
            {
                "utilization_mode": "forwarding_only",
                "gateway_aos_model": "feasible_budget",
            },
        )

    def test_fig910_aos_tail_decouples_age_from_linear_flow_id_pattern(self):
        import reproduction.fig910 as fig910

        params = SystemParameters()
        flows = [
            fig910.make_tsn_flow(params, flow_id, FlowType.CLOSED_LOOP, 0, 0)
            for flow_id in range(300)
        ]
        linear = [
            fig910.gateway_aos_slots(params, flow, "stratified_frame", age_mod=10)
            for flow in flows
        ]
        tailed = [
            fig910.gateway_aos_slots(
                params,
                flow,
                "stratified_with_tail",
                age_mod=10,
            )
            for flow in flows
        ]

        self.assertNotEqual(linear, tailed)
        self.assertTrue(any(age >= 11 for age in tailed))

    def test_fig910_aos_tail_creates_small_cl_la_low_load_gap(self):
        import numpy as np
        import reproduction.fig910 as fig910

        params = SystemParameters()
        np.random.seed(42)
        arrivals = fig910.build_tsn_arrivals(
            params,
            total_count=5000,
            distribution="poisson",
            flow_types=fig910.TSN_GROUPS["cl_la"],
            num_subframes=1000,
            gateway_aos_model="stratified_with_tail",
        )
        aos = fig910.simulate_tsn_scheduler(
            params,
            arrivals,
            "aos_cqf",
            preserve_arrival_slot=True,
            carry_gateway_pending=True,
            aos_priority_order=False,
        )
        cqf = fig910.simulate_tsn_scheduler(
            params,
            arrivals,
            "cqf",
            preserve_arrival_slot=True,
            carry_gateway_pending=True,
        )

        gap = (
            aos["utilization_modes"]["queue_occupied"]
            - cqf["utilization_modes"]["queue_occupied"]
        )
        # R70 (2026-08-21): the calibrated tail deliberately creates the
        # paper's small cl_la CQF/AoS utilization gap. Paper Fig.10(c) at
        # 10k: AoS 99.9 vs CQF 98.3 (gap 1.6pp); at 60k: 99.0 vs 97.6
        # (1.4pp). Mechanism: Band B (2.6% of CL flows, aos=17-hop) is
        # gate-blocked under AoS but injected-and-doomed under CQF
        # (~1.4% of injected hops), while Band A (1.8%, aos=15-hop) only
        # misses when gw_wait>=1 (rare at low load). carry_gateway_pending
        # =True matches the production path (run_tsn_per_flow_type,
        # Round 9 fix): without it the legacy per-subframe path silently
        # drops cross-subframe high-aos arrivals and the tail never
        # reaches the scheduler. Measured at 5k Poisson: gap 1.42pp.
        self.assertGreaterEqual(gap, 0.5)
        self.assertLess(gap, 3.0)

    def test_fig910_calibrated_tail_bands_match_r70_constants(self):
        import reproduction.fig910 as fig910

        params = SystemParameters()
        flows = [
            fig910.make_tsn_flow(params, flow_id, FlowType.CLOSED_LOOP, 0, 0)
            for flow_id in range(20000)
        ]
        band_a = band_b = 0
        for flow in flows:
            mixed = (flow.flow_id * 37 + (flow.flow_id // 11) * 17 + 5) % 10000
            hop = fig910._tsn_hop_slots(flow)
            age = fig910.gateway_aos_slots(params, flow, "stratified_with_tail", age_mod=10)
            core = (flow.flow_id * 7) % 10
            if mixed < 180:
                band_a += 1
                self.assertEqual(age, max(core, 15 - hop))
            elif mixed < 440:
                band_b += 1
                self.assertEqual(age, max(core, 17 - hop))
            else:
                self.assertEqual(age, core)

        # Band fractions pinned by R70 analytic calibration (1.8% / 2.6%).
        self.assertAlmostEqual(band_a / len(flows), 0.018, delta=0.002)
        self.assertAlmostEqual(band_b / len(flows), 0.026, delta=0.002)
        # Non-CL flows never enter a tail band.
        la_flow = fig910.make_tsn_flow(params, 1, FlowType.LEVEL_ALARM, 0, 0)
        self.assertEqual(
            fig910.gateway_aos_slots(params, la_flow, "stratified_with_tail", age_mod=10),
            (la_flow.flow_id * 7) % 10,
        )

    def test_fig67_comparison_includes_secondary_scg_targets(self):
        import reproduction.fig67 as fig67
        from reproduction.assumptions import PAPER_SCG_TARGETS

        original_run_case = fig67.run_case

        def fake_run_case(*args, **kwargs):
            return {
                "overall": 40.13,
                "peak": 100.0,
                "overall_scg": 88.06,
                "peak_scg": 600.0,
                "peak_window_lo": 1,
                "peak_window_hi": 3,
            }

        fig67.run_case = fake_run_case
        try:
            summary = fig67.compare_targets(
                num_subframes=4,
                eval_runs=1,
                seed=42,
            )
        finally:
            fig67.run_case = original_run_case

        self.assertEqual(PAPER_SCG_TARGETS[("poisson", "heavy")]["target"], 88.06)
        self.assertEqual(
            summary["cases"]["poisson_heavy"]["secondary_scg_target"],
            88.06,
        )
        self.assertEqual(
            summary["cases"]["poisson_heavy"]["secondary_scg_value"],
            88.06,
        )
        self.assertTrue(
            summary["cases"]["beta_heavy"]["secondary_scg_target_approximate"]
        )
        self.assertAlmostEqual(
            summary["cases"]["poisson_heavy"]["baseline_mcg_over_scg_expected"],
            (1.0 + 88.06 / 100.0) / (1.0 + 40.13 / 100.0),
        )
        self.assertAlmostEqual(
            summary["cases"]["poisson_heavy"]["baseline_mcg_over_scg_value"],
            (1.0 + 88.06 / 100.0) / (1.0 + 40.13 / 100.0),
        )

    def test_reproduction_fig67_make_sim_from_profile_matches_existing_make_sim(self):
        from reproduction.fig67 import make_sim_from_profile

        shared = make_sim_from_profile(10000, 5, "beta", "light", 1000, "paper_public")
        existing = make_sim(10000, 5, "beta", "light", 1000, "paper_public")
        self.assertEqual(shared.params.path_loss_exponent, existing.params.path_loss_exponent)
        self.assertEqual(shared.params.gb_polling_ctus_per_reserved_slot, 4.0)
        # R101: calibration light knobs removed -> both paths are literal 4.0.
        self.assertEqual(existing.params.gb_polling_ctus_per_reserved_slot, 4.0)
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
        # R71: eta=4 published in Table III (see paper_public test note).
        self.assertNotIn("eta", metadata["unpublished_assumptions"])

    def test_fig67_result_metadata_records_core_model_interpretations(self):
        from reproduction.results import build_result_metadata

        metadata = build_result_metadata(
            profile="paper_public",
            num_subframes=120,
            eval_runs=2,
            seed=42,
        )

        # R108: metadata reflects the production reading (R68e collision_only,
        # unified across tracks by P101), not the pre-R68e historical "all".
        self.assertEqual(metadata["gb_failure_filter"], "collision_only")
        self.assertEqual(metadata["noise_power_dbm"], -132.0)
        self.assertIn(
            "gb_failure_scope_interpretation",
            metadata["interpretation_choices"],
        )
        self.assertIn(
            "noise_power_interpretation",
            metadata["interpretation_choices"],
        )

    @unittest.skipUnless(_SCAN_5G_SENSITIVITY_AVAILABLE, "scan_5g_sensitivity.py archived to archive/scripts/")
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

    @unittest.skipUnless(_COMPARE_FIG67_PROFILES_AVAILABLE, "compare_fig67_profiles.py archived to archive/scripts/")
    def test_profile_report_ranks_by_normalized_l1_and_marks_tracks(self):
        from compare_fig67_profiles import build_profile_report

        summaries = [
            {
                "profile": "paper_public",
                "profile_metadata": {
                    "paper_public_default": True,
                    "unpublished_assumptions": [],
                },
                "score": {"normalized_l1": 1.25},
                "cases": [],
            },
            {
                "profile": "ceiling_candidate",
                "profile_metadata": {
                    "paper_public_default": False,
                    "unpublished_assumptions": ["eta"],
                },
                "score": {"normalized_l1": 0.75},
                "cases": [],
            },
        ]

        report = build_profile_report(
            summaries,
            profiles=["paper_public", "ceiling_candidate"],
            num_subframes=40,
            eval_runs=1,
            seed=42,
        )

        self.assertEqual(
            [entry["profile"] for entry in report["ranking"]],
            ["ceiling_candidate", "paper_public"],
        )
        self.assertFalse(report["profiles"]["ceiling_candidate"]["paper_public_default"])
        self.assertEqual(report["profiles"]["paper_public"]["track"], "paper_public")
        self.assertEqual(report["profiles"]["ceiling_candidate"]["track"], "diagnostic")
        self.assertIn("eta", report["profiles"]["ceiling_candidate"]["unpublished_assumptions"])

    @unittest.skipUnless(_COMPARE_FIG67_PROFILES_AVAILABLE, "compare_fig67_profiles.py archived to archive/scripts/")
    def test_profile_runner_uses_same_seed_for_fair_profile_comparison(self):
        import compare_fig67_profiles as comparer

        seen = []
        original_compare_targets = comparer.compare_targets

        def fake_compare_targets(**kwargs):
            seen.append(
                (
                    kwargs["fig67_assumption_profile"],
                    kwargs["seed"],
                    kwargs["peak_window_mode"],
                    kwargs["peak_window_half_width"],
                )
            )
            return {
                "profile": kwargs["fig67_assumption_profile"],
                "cases": {},
                "score": {"normalized_l1": 0.0},
            }

        comparer.compare_targets = fake_compare_targets
        try:
            comparer.run_profiles(
                ["paper_public", "ceiling_candidate"],
                num_subframes=4,
                eval_runs=1,
                seed=99,
            )
        finally:
            comparer.compare_targets = original_compare_targets

        self.assertEqual(
            seen,
            [
                ("paper_public", 99, "default", 5),
                ("ceiling_candidate", 99, "actual_peak", 6),
            ],
        )

    def test_static_matrix_parsers_and_seed_aggregation(self):
        from reproduction.diagnostics import (
            aggregate_seed_runs,
            parse_peak_configs,
            parse_seed_values,
        )

        self.assertEqual(parse_seed_values("42-44"), [42, 43, 44])
        self.assertEqual(parse_seed_values("44-42"), [44, 43, 42])
        self.assertEqual(
            parse_peak_configs("default:5,actual_peak:0"),
            [("default", 5), ("actual_peak", 0)],
        )

        aggregate = aggregate_seed_runs(
            [
                {
                    "score": {"normalized_l1": 1.0, "absolute_l1": 10.0},
                    "cases": {
                        "beta_heavy": {
                            "metric": "peak",
                            "target": 100.0,
                            "value": 90.0,
                            "abs_error": 10.0,
                            "normalized_abs_error": 0.1,
                        }
                    },
                },
                {
                    "score": {"normalized_l1": 2.0, "absolute_l1": 20.0},
                    "cases": {
                        "beta_heavy": {
                            "metric": "peak",
                            "target": 100.0,
                            "value": 110.0,
                            "abs_error": 10.0,
                            "normalized_abs_error": 0.1,
                        }
                    },
                },
            ]
        )

        self.assertAlmostEqual(aggregate["score"]["mean_normalized_l1"], 1.5)
        self.assertEqual(
            aggregate["cases"]["beta_heavy"]["seed_values"],
            [90.0, 110.0],
        )

    def test_cmappo_action_projection_can_use_paper_dynamic_repetition(self):
        from reproduction.core.mcg_gf_noma_v3 import project_cg_action_configs

        params = SystemParameters()
        _, _, frame_structure, _ = create_system_for_test(params)
        # P5-1 fix: 3D action space {N_CTU, N_r, N_GB} (offset removed,
        # start_offset fixed to CG index i per Fig.3)
        actions = [
            {"ctu": 16, "repetition": 4, "gb": 0},
            {"ctu": 8, "repetition": 4, "gb": 1},
            {"ctu": 4, "repetition": 4, "gb": 2},
            {"ctu": 1, "repetition": 4, "gb": 3},
        ]

        projected = project_cg_action_configs(
            params,
            frame_structure,
            actions,
            projection_mode="paper_dynamic_repetition",
        )

        self.assertEqual(sum(c["ctu_count"] for c in projected), params.total_ctus)
        self.assertEqual([c["mcg_ctu_slots"] for c in projected], [4, 3, 2, 1])
        self.assertEqual([c["max_repetitions"] for c in projected], [4, 3, 2, 1])
        self.assertEqual([c["reserved_ctu_slots"] for c in projected], [0, 1, 2, 3])

    def test_cmappo_environment_paper_reward_counts_e2e_deadline_success(self):
        from reproduction.core.simulation_v4 import CMAEnvironment

        params, channel_model, frame_structure, sic_decoder = create_system_for_test()
        env = CMAEnvironment(
            params,
            channel_model,
            frame_structure,
            sic_decoder,
            num_devices=1,
            distribution="poisson",
            total_subframes=1,
            reward_mode="paper_e2e_deadline",
        )

        flow = Flow(
            flow_id=1,
            device_id=1,
            flow_type=FlowType.EMERGENCY_STOP,
            generation_time=0.0,
            deadline=1.0,
            deadline_slots=8,
            hop_count=1,
        )
        result = TransmissionResult(
            flow_id=1,
            device_id=1,
            success=True,
            latency_slots=1,
            stage="gf",
            deadline_satisfied=False,
        )

        self.assertEqual(env._reward_from_results([flow], [result]), 1.0)
        flow.deadline = 0.125
        self.assertEqual(env._reward_from_results([flow], [result]), 0.0)

    def test_constrained_dynamic_diagnostic_ranks_paper_legal_actions(self):
        from reproduction.diagnostics import rank_action_candidates

        cases = [
            {
                "name": "baseline",
                "cases": {
                    "poisson_heavy": {"value": 30.0, "target": 40.0},
                    "beta_heavy": {"value": 50.0, "target": 100.0},
                },
            },
            {
                "name": "paper_dynamic",
                "cases": {
                    "poisson_heavy": {"value": 39.0, "target": 40.0},
                    "beta_heavy": {"value": 70.0, "target": 100.0},
                },
            },
        ]

        ranked = rank_action_candidates(cases)

        self.assertEqual(ranked[0]["name"], "paper_dynamic")
        self.assertLess(ranked[0]["score"]["normalized_l1"], ranked[1]["score"]["normalized_l1"])

    def test_fidelity_track_path_loss_params_match_baked_devices(self):
        """R68d regression (2026-08-15): the fidelity track post-hoc path
        loss override (paper_fspl) never affected devices, because
        path_loss_linear is baked at construction inside
        make_sim_from_profile. The declared params must stay consistent
        with the baked physics (paper_eta, exponent 4.0 = eta=2)."""
        import numpy as np

        from reproduction.entrypoints import generate_paper_figures_v2 as g

        np.random.seed(0)
        sim = g.make_sim(100, 50, "beta", "light", 1000, config_track="fidelity")
        p = sim.params

        self.assertEqual(p.path_loss_model, "paper_eta")
        self.assertEqual(p.path_loss_exponent, 4.0)

        # The baked device path gain must match a d^-4 prediction for its
        # own radius (a silent d^-2/d^-4 mismatch is exactly the GAP-5
        # drift this test guards against).
        dev = sim.flow_generator.devices[0]
        radius_km = getattr(dev, "distance_to_bs", None)
        if radius_km is None:
            self.skipTest("device radius attribute unavailable")
        wavelength = p.carrier_wavelength_m
        reference_gain = (wavelength / (4 * np.pi)) ** 2
        d_m = max(radius_km * 1000, 1.0)
        d4 = reference_gain / d_m ** 4
        d2 = reference_gain / d_m ** 2
        ratio4 = dev.path_loss_linear / d4
        ratio2 = dev.path_loss_linear / d2
        self.assertLess(abs(np.log10(ratio4)), 0.01,
                        f"baked path gain deviates from d^-4 (ratio={ratio4})")
        self.assertGreater(abs(np.log10(ratio2)), 2.0,
                           "baked path gain unexpectedly matches d^-2")


if __name__ == "__main__":
    unittest.main()
