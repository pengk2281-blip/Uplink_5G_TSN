"""Unit tests for r20_6g_tsn.multistation_vq (regression, causality, HARQ, VQ, isolation)."""
from __future__ import annotations

from pathlib import Path
import unittest

from r20_6g_tsn.multistation_vq.baselines import (
    EDFHistoryBaseline,
    FixedBaseline,
    RoundRobinBaseline,
    VQDPPBaseline,
)
from r20_6g_tsn.multistation_vq.config import (
    BASE_DECODE_DELAY_NS,
    DataSplitConfig,
    E1Config,
    HarqConfig,
    MS,
    PROFILES,
    PeriodicContractConfig,
)
from r20_6g_tsn.multistation_vq.executor import run_simulation
from r20_6g_tsn.multistation_vq.vq_ledger import GatewayPublicState
from tools import check_mira_uplink_service as mira
from tools import replay_workcell_gateways as rw


REPO = Path(__file__).resolve().parents[2]
Q1_CSV = REPO / "r20_6g_tsn/artifacts/workcell_gateways_v1_20261115/source_q1.csv"


class TestMultistationVQE1(unittest.TestCase):
    def test_tbs_profiles_match_3gpp_bounds(self):
        self.assertEqual(PROFILES["native_51_7"].ip_capacity_bytes, 848)
        self.assertEqual(PROFILES["mid_106_18"].ip_capacity_bytes, 4721)
        self.assertEqual(PROFILES["mid_106_20"].ip_capacity_bytes, 5747)
        self.assertEqual(PROFILES["mid_106_22"].ip_capacity_bytes, 6771)
        self.assertEqual(PROFILES["mid_106_24"].ip_capacity_bytes, 7925)
        self.assertEqual(PROFILES["wide_106_28"].ip_capacity_bytes, 9721)

    def test_regression_equivalence_against_workcell_gateways_v1(self):
        """With BLER=0, feedback=0.5ms, full-slot width, results must match replay_workcell_gateways bit-for-bit."""
        all_recs = rw.read_source(Q1_CSV)
        # First 70 s includes the first periodic wave (1s) + 61s wave + ~180 async messages
        horizon = 70_000 * MS
        drain = 75_000 * MS
        subset = [r for r in all_recs if r.born < horizon]

        for legacy_prof, new_prof in (("wide", "wide_106_28"), ("native", "native_51_7")):
            for legacy_pol, new_pol in (
                ("fixed", FixedBaseline()),
                ("round_robin", RoundRobinBaseline()),
                ("history", EDFHistoryBaseline()),
            ):
                ref_rows, ref_info = rw.run(
                    subset,
                    legacy_prof,
                    legacy_pol,
                    source_end=horizon,
                    drain_end=drain,
                )
                cfg = E1Config(
                    profile_name=new_prof,
                    harq=HarqConfig(bler_init=0.0, feedback_ns=BASE_DECODE_DELAY_NS),
                    source_end_ns=horizon,
                    drain_end_ns=drain,
                    use_min_width_arithmetic=False,
                )
                new_rows, new_info = run_simulation(subset, cfg, new_pol)
                self.assertEqual(new_info["costs"]["grants"], ref_info["costs"]["grants"])
                self.assertEqual(new_info["costs"]["empty_grants"], ref_info["costs"]["empty_grants"])
                self.assertEqual(new_info["costs"]["used_IP_B"], ref_info["costs"]["used_IP_B"])
                self.assertEqual(new_info["costs"]["positive_SR"], ref_info["costs"]["positive_SR"])
                for msg_id, r_ref in ref_rows.items():
                    r_new = new_rows[msg_id]
                    self.assertEqual(r_new["end_ns"], r_ref["end_ns"], f"mismatch {new_prof}/{legacy_pol}/{msg_id}")
                    self.assertEqual(r_new["timely"], r_ref["timely"])

    def test_strict_causality_zero_future_leakage(self):
        """Mutating future arrivals after T=25ms must not change any decision or hash up to T=25ms."""
        base_events = [
            rw.Record(mira.HEAT, 1, 0, 1000, 0, 50 * MS),
            rw.Record(mira.MONITOR, 2, 0, 12000, 1, 500 * MS),
            rw.Record(mira.HEAT, 3, 5 * MS, 1000, 2, 55 * MS),
        ]
        future_a = base_events + [rw.Record(mira.HEAT, 10, 30 * MS, 1000, 0, 80 * MS)]
        future_b = base_events + [
            rw.Record(mira.HEAT, 10, 30 * MS, 1000, 2, 80 * MS),
            rw.Record(mira.MONITOR, 11, 35 * MS, 50000, 1, 535 * MS),
        ]
        # Run up to 25 ms (drain=25 ms) — nothing at >= 30 ms may affect trace hash!
        for pol in (RoundRobinBaseline(), EDFHistoryBaseline(), VQDPPBaseline()):
            cfg = E1Config(
                profile_name="mid_106_20",
                harq=HarqConfig(bler_init=0.15, feedback_ns=5_500_000, fading_mode="bosch_step"),
                source_end_ns=25 * MS,
                drain_end_ns=25 * MS,
                gateways=3,
            )
            _, info_a = run_simulation(future_a, cfg, pol, skip_idle=False)
            _, info_b = run_simulation(future_b, cfg, pol, skip_idle=False)
            self.assertEqual(info_a["public_trace_sha256"], info_b["public_trace_sha256"])

    def test_harq_retransmission_and_byte_conservation(self):
        """Under non-zero BLER and Bosch fading, HARQ retries occur, bytes conserve, and VQ is non-empty."""
        events = [
            rw.Record(mira.MONITOR, 100 + g, 1000 * MS, 100_000, g, 1500 * MS)
            for g in range(9)
        ] + [
            rw.Record(mira.HEAT, 200 + i, (1050 + 25 * i) * MS, 1000, i % 9, (1100 + 25 * i) * MS)
            for i in range(18)
        ]
        cfg = E1Config(
            profile_name="mid_106_20",
            harq=HarqConfig(bler_init=0.20, feedback_ns=5_500_000, fading_mode="bosch_step"),
            source_end_ns=2000 * MS,
            drain_end_ns=3000 * MS,
        )
        rows, info = run_simulation(events, cfg, VQDPPBaseline())
        self.assertGreater(info["costs"]["failed_grants"], 0)
        self.assertGreater(info["costs"]["harq_retx_grants"], 0)
        self.assertEqual(info["costs"]["unsent_IP_B"], 0)
        self.assertGreater(info["vq_carrier"]["batches_with_nonempty_inflight_vq"], 0)
        self.assertGreater(info["vq_carrier"]["batches_with_nonempty_retry_vq"], 0)
        self.assertEqual(len(rows), len(events))

    def test_mk_firm_window_debt_memory_not_erased_by_single_success(self):
        """A single missed wave creates (m-1) waves of owed timely service before aging out."""
        contract = PeriodicContractConfig(mandatory_gateways=(0,), elastic_window_m=5, elastic_min_timely_k=4)
        st = GatewayPublicState(1, contract)
        # Wave 0 missed (no confirmed bytes)
        st.sync_waves(1_000 * MS, 500_000)
        st.sync_waves(61_000 * MS, 500_000)  # settles wave 0 -> miss -> debt = 4
        self.assertEqual(st.window_debt, 4)
        # Wave 1 cleared timely -> single success must NOT erase window debt!
        st.current_wave_cleared_publicly = True
        st.sync_waves(121_000 * MS, 500_000)  # settles wave 1 -> timely -> debt = 3
        self.assertEqual(st.window_debt, 3)

    def test_data_split_blocks_cert_access(self):
        split = DataSplitConfig()
        # q1 (Train) and q3 (Dev) allowed
        split.assert_not_cert(17_099, 600)
        split.assert_not_cert(51_359, 600)
        # Cert [54000, 68400) strictly blocked
        with self.assertRaises(PermissionError):
            split.assert_not_cert(54_000, 600)
        with self.assertRaises(PermissionError):
            split.assert_not_cert(53_800, 600)


if __name__ == "__main__":
    unittest.main()
