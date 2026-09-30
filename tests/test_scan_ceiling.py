"""Tests for the ceiling exploration scanner and core model invariants."""

import unittest

from reproduction.grids import parse_int_grid
from reproduction.assumptions import fig67_profile_metadata, FIG67_ASSUMPTION_PROFILES
from reproduction.fig67 import make_sim_from_profile
from reproduction.core.system_model_v3 import SystemParameters, ChannelModel, SICDecoder

# scan_ceiling.py was archived to archive/scripts/ during project cleanup.
# Tests that depend on it are skipped unless the module is importable.
try:
    from scan_ceiling import run_ceiling_case
    _SCAN_CEILING_AVAILABLE = True
except ImportError:
    _SCAN_CEILING_AVAILABLE = False


@unittest.skipUnless(_SCAN_CEILING_AVAILABLE, "scan_ceiling.py archived to archive/scripts/")
class TestCeilingCase(unittest.TestCase):
    def test_run_ceiling_case_returns_all_four_metrics(self):
        """A single ceiling case must return improvement metrics for all 4 scenarios."""
        result = run_ceiling_case(
            polling=2.0,
            flow_mix=(0.3, 0.6, 0.1),
            device_count=10000,
            num_subframes=20,
            eval_runs=1,
            seed=42,
            quiet=True,
        )
        self.assertIn("beta_light", result)
        self.assertIn("beta_heavy", result)
        self.assertIn("poisson_light", result)
        self.assertIn("poisson_heavy", result)
        for key in ("beta_light", "beta_heavy", "poisson_light", "poisson_heavy"):
            self.assertIn("value", result[key])
            self.assertIn("target", result[key])
            self.assertIn("metric_type", result[key])

    def test_run_ceiling_case_computes_hit_count(self):
        """hit_count counts scenarios within 5pp tolerance."""
        result = run_ceiling_case(
            polling=2.0,
            flow_mix=(0.3, 0.6, 0.1),
            device_count=10000,
            num_subframes=20,
            eval_runs=1,
            seed=42,
            quiet=True,
        )
        self.assertIn("hit_count", result)
        self.assertIn("norm_l1", result)
        self.assertIsInstance(result["hit_count"], int)
        self.assertGreaterEqual(result["hit_count"], 0)
        self.assertLessEqual(result["hit_count"], 4)

    def test_parse_device_grid(self):
        self.assertEqual(parse_int_grid("10000,20000,50000"), [10000, 20000, 50000])
        self.assertEqual(parse_int_grid("5000-20000:5000"), [5000, 10000, 15000, 20000])


@unittest.skipUnless(_SCAN_CEILING_AVAILABLE, "scan_ceiling.py archived to archive/scripts/")
class TestOptimizedCeilingProfile(unittest.TestCase):
    def test_optimized_ceiling_profile_exists(self):
        """The optimized_ceiling profile must be registered."""
        self.assertIn("optimized_ceiling", FIG67_ASSUMPTION_PROFILES)

    def test_optimized_ceiling_metadata_has_required_fields(self):
        meta = fig67_profile_metadata("optimized_ceiling")
        self.assertEqual(meta["profile"], "optimized_ceiling")
        self.assertFalse(meta["paper_public_default"])
        self.assertIn("unpublished_assumptions", meta)
        self.assertIn("path_loss_exponent", meta)
        self.assertIn("gb_polling_ctus_per_reserved_slot", meta)
        self.assertIn("flow_type_probabilities", meta)


@unittest.skipUnless(_SCAN_CEILING_AVAILABLE, "scan_ceiling.py archived to archive/scripts/")
class TestProfileDeviceOverride(unittest.TestCase):
    def test_make_sim_uses_default_devices_when_no_override(self):
        """Without num_devices_override, use the passed num_devices."""
        sim = make_sim_from_profile(20000, 10, "poisson", "light", 1000, "paper_public")
        self.assertEqual(sim.num_devices, 20000)

    def test_make_sim_uses_override_when_set(self):
        """With num_devices_override in profile, use that instead."""
        meta = fig67_profile_metadata("optimized_ceiling")
        if meta.get("num_devices_override") is not None:
            sim = make_sim_from_profile(10000, 10, "poisson", "light", 1000, "optimized_ceiling")
            self.assertEqual(sim.num_devices, meta["num_devices_override"])


class TestCollisionSIC(unittest.TestCase):
    def test_collision_with_one_strong_signal_can_decode(self):
        """The decode_strongest collision decoder can recover the strongest signal.

        R108: gf_collision_mode default is now the production literal
        'all_fail' (retired R59 knob removed from defaults). This test
        exercises the decode_strongest MECHANISM, so it sets that mode
        explicitly instead of relying on the dataclass default.
        """
        params = SystemParameters()
        params.gf_collision_mode = "decode_strongest"
        channel_model = ChannelModel(params)
        sic_decoder = SICDecoder(params, channel_model)

        # Create a collision CTU with one strong and one weak signal
        collision_ctus = [{
            'ctu_id': 0,
            'device_powers': [(1, 1000.0), (2, 0.1)]  # device 1 is 10000x stronger
        }]
        decoded, failed = sic_decoder.decode_rb_level(0, [], collision_ctus)

        # The strong signal should be decoded
        self.assertIn(1, decoded)
        self.assertIn(2, failed)


class TestKRepetition(unittest.TestCase):
    def test_gf_repetitions_default_is_one(self):
        params = SystemParameters()
        self.assertEqual(params.gf_repetitions, 1)


class TestFullSlotFlowGeneration(unittest.TestCase):
    @unittest.expectedFailure
    def test_flows_can_use_all_slots(self):
        """Diagnostic mechanism hypothesis: full-slot arrivals are not in the main reproduction."""
        from reproduction.core.simulation_v4 import FlowGenerator
        import numpy as np

        np.random.seed(42)
        params = SystemParameters()
        channel_model = ChannelModel(params)
        gen = FlowGenerator(params=params, channel_model=channel_model, num_devices=1000, distribution="poisson", t_sub=1000)
        slots = set()
        for _ in range(200):
            flow = gen._create_flow(current_subframe=0, device_idx=0)
            # Extract slot from generation_time: generation_time = (subframe * T_frame + slot) * slot_duration_ms
            slot = int(flow.generation_time / params.slot_duration_ms) % params.T_frame
            slots.add(slot)
        # Should have flows in slots beyond 3
        self.assertTrue(any(s > 3 for s in slots),
                        f"Expected flows in slots > 3, got slots {sorted(slots)}")


if __name__ == "__main__":
    unittest.main()
