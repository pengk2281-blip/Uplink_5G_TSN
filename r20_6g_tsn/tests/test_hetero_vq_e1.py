"""Unit tests for r20_6g_tsn.hetero_vq: causality, conservation, TSN gate, VQ recursion, cert lock."""
from __future__ import annotations

import unittest

from r20_6g_tsn.hetero_vq import (
    AppMessage,
    CellConfig,
    EgressPacket,
    InFCorrelatedChannel,
    MyopicVQDPPPolicy,
    SeedSplitConfig,
    TwoStepCausalLookaheadPolicy,
    UEPublicLedger,
    VQGuidedNeuralPolicy,
    build_default_e1_policies,
    generate_workload,
    make_v4_cell_config,
    num_policy_params,
    run_episode,
    simulate_tsn_port,
)
from r20_6g_tsn.hetero_vq.config import DECODE_FORWARD_NS, MS, PERIOD_NS, US


class TestHeteroVQE1(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = CellConfig(episode_duration_ns=1_000 * MS, drain_duration_ns=100 * MS)

    def test_tsn_gate_u0_vs_u1_asymmetry(self) -> None:
        msg_u0 = AppMessage(
            msg_id=0, ue=0, class_name="motion_plc", seq_in_ue=0, born_ns=0, due_ns=15 * MS, app_bytes=100
        )
        msg_u1 = AppMessage(
            msg_id=1, ue=1, class_name="motion_plc", seq_in_ue=0, born_ns=0, due_ns=15 * MS, app_bytes=100
        )
        # U0 finishes decoding at +5.00 ms (+0 us into cycle 1); U1 finishes at +5.50 ms (+500 us into cycle 1)
        pkt_u0 = EgressPacket(msg=msg_u0, pkt_idx=0, payload_bytes=100, ready_ns=5 * MS)
        pkt_u1 = EgressPacket(msg=msg_u1, pkt_idx=0, payload_bytes=100, ready_ns=5 * MS + 500 * US)

        ends = simulate_tsn_port([pkt_u0, pkt_u1], self.cfg.tsn, gated=True)
        delay_u0_us = (ends[(0, 0)] - pkt_u0.ready_ns) / float(US)
        delay_u1_us = (ends[(1, 0)] - pkt_u1.ready_ns) / float(US)

        self.assertLess(delay_u0_us, 420.0, "U0 packet must catch current cycle TAS gate")
        self.assertGreater(delay_u1_us, 4_550.0, "U1 packet must miss +420 us close and wait for next cycle")

    def test_multi_grant_fragmentation_exists(self) -> None:
        ch = InFCorrelatedChannel("dev", 1000, self.cfg.num_ues, self.cfg.total_batches, self.cfg.channel)
        vision_ip_bytes = 1100 + 28
        # At MCS 5..9, even a full 51-PRB slot carries < 1,128 B, requiring >= 2 grants
        for mcs in (5, 6, 7, 8, 9):
            cap_51 = ch.width_table(mcs)[51]
            self.assertLess(cap_51, vision_ip_bytes)

    def test_lyapunov_vq_sla_debt_recursion(self) -> None:
        spec = self.cfg.class_of_ue(4)  # vision_sensor: period=25ms, ttl=25ms, sla=0.90 (eps=0.10)
        st = UEPublicLedger(ue=4, spec=spec, public_phase_anchor_ns=0, episode_duration_ns=200 * MS)

        # Before 25ms + 0.5ms = 25.5ms, cycle 0 is NOT settled
        st.sync_vq(cut_ns=20 * MS + 500 * US, feedback_delay_ns=DECODE_FORWARD_NS)
        self.assertEqual(st.settled_period_idx, -1)
        self.assertAlmostEqual(st.vq_sla_debt, 0.0)

        # At 25.5ms with no NW-TT delivery -> cycle 0 missed -> Q = 0 + 1 - 0.10 = 0.90
        st.sync_vq(cut_ns=25 * MS + 500 * US, feedback_delay_ns=DECODE_FORWARD_NS)
        self.assertEqual(st.settled_period_idx, 0)
        self.assertAlmostEqual(st.vq_sla_debt, 0.90)

        # Cycle 1 delivered timely before due=50ms -> settled at 50.5ms -> Q = 0.90 - 0.10 = 0.80
        st.observe_nwtt_egress(seq_in_ue=1, num_packets=1, egress_end_ns=45 * MS, due_ns=50 * MS)
        st.sync_vq(cut_ns=50 * MS + 500 * US, feedback_delay_ns=DECODE_FORWARD_NS)
        self.assertEqual(st.settled_period_idx, 1)
        self.assertAlmostEqual(st.vq_sla_debt, 0.80)

    def test_strict_causality_zero_future_leakage(self) -> None:
        base_msgs = generate_workload("dev", 1001, self.cfg)
        base_ch = InFCorrelatedChannel("dev", 1001, self.cfg.num_ues, self.cfg.total_batches, self.cfg.channel)

        stop_batches = 60  # Last decision cut at 59 * 5ms + 0.5ms = 295.5ms; U1 executes up to 300.0ms
        future_cut_ns = stop_batches * PERIOD_NS

        # Mutate all arrivals after 300ms + inject massive future traffic & scramble future channel MCS
        mutated_msgs = [m for m in base_msgs if m.born_ns <= future_cut_ns]
        for k in range(50):
            mutated_msgs.append(
                AppMessage(
                    msg_id=10_000 + k,
                    ue=k % self.cfg.num_ues,
                    class_name=self.cfg.class_of_ue(k % self.cfg.num_ues).name,
                    seq_in_ue=900 + k,
                    born_ns=future_cut_ns + (k + 1) * MS,
                    due_ns=future_cut_ns + (k + 16) * MS,
                    app_bytes=480,
                )
            )

        mut_ch = InFCorrelatedChannel("dev", 1001, self.cfg.num_ues, self.cfg.total_batches, self.cfg.channel)
        # Note: public_mcs(u, b) reads mcs_trace[u][b-1], so batch 0..59 only ever read indices 0..58!
        for u in range(self.cfg.num_ues):
            for b in range(stop_batches, len(mut_ch.mcs_trace[u])):
                mut_ch.mcs_trace[u][b] = self.cfg.channel.min_mcs

        for pol in (
            MyopicVQDPPPolicy(),
            TwoStepCausalLookaheadPolicy(),
            VQGuidedNeuralPolicy([0.05] * num_policy_params(), use_vq=True),
        ):
            r1 = run_episode(
                "dev", 1001, self.cfg, pol, custom_messages=base_msgs, custom_channel=base_ch, max_batches=stop_batches
            )
            r2 = run_episode(
                "dev", 1001, self.cfg, pol, custom_messages=mutated_msgs, custom_channel=mut_ch, max_batches=stop_batches
            )
            self.assertEqual(
                r1.decision_trace_sha256,
                r2.decision_trace_sha256,
                f"Policy {pol.name} leaked future state across cut_ns!",
            )

    def test_byte_and_resource_conservation_full_and_truncated(self) -> None:
        for pol in build_default_e1_policies():
            res_full = run_episode("dev", 1002, self.cfg, pol)
            c = res_full.costs
            self.assertEqual(
                c["acked_ip_bytes"] + c["expired_ip_bytes"] + c["harq_failed_ip_bytes"] + c["unsent_ip_bytes"],
                c["input_ip_bytes"],
            )
            self.assertEqual(c["cce_used"], 4 * c["grants"])
            self.assertGreater(res_full.total_messages, 100)

            res_trunc = run_episode("dev", 1002, self.cfg, pol, max_batches=45)
            ct = res_trunc.costs
            self.assertEqual(
                ct["acked_ip_bytes"] + ct["expired_ip_bytes"] + ct["harq_failed_ip_bytes"] + ct["unsent_ip_bytes"],
                ct["input_ip_bytes"],
            )

    def test_sr_dtx_clears_expired_async_ghost(self) -> None:
        spec = self.cfg.class_of_ue(8)  # async_event
        st = UEPublicLedger(ue=8, spec=spec, public_phase_anchor_ns=None, episode_duration_ns=200 * MS)
        # Positive SR sampled at batch 0 U1 (4.5ms), public at 5.0ms
        st.observe_sr(pub_ns=5 * MS, sample_ns=4_500 * US, serial=0)
        st.sync_vq(cut_ns=5 * MS + 500 * US, feedback_delay_ns=DECODE_FORWARD_NS)
        self.assertGreater(st.estimate()[0], 0)

        # If UE was not scheduled in batch 1 and did NOT emit SR at batch 1 U1 (9.5ms) due to PDCP expiry,
        # sync_vq at batch 2 (10.5ms) clears the stale ghost SR!
        st.sync_vq(cut_ns=10 * MS + 500 * US, feedback_delay_ns=DECODE_FORWARD_NS)
        self.assertEqual(st.estimate()[0], 0)
        self.assertIsNone(st.since_ns)

    def test_v4_config_uniform_arrivals_and_fragmentation(self) -> None:
        v4_cfg = make_v4_cell_config(episode_duration_ns=1_000 * MS)
        msgs = generate_workload("dev", 1000, v4_cfg)
        # Check async_event uniform inter-arrival bounds [20 ms, 50 ms]
        by_ue: dict[int, list[int]] = {u: [] for u in range(8, 16)}
        for m in msgs:
            if m.ue in by_ue:
                by_ue[m.ue].append(m.born_ns)
        for u, times in by_ue.items():
            self.assertGreater(len(times), 10)
            for t0, t1 in zip(times, times[1:]):
                self.assertGreaterEqual(t1 - t0, 20 * MS)
                self.assertLessEqual(t1 - t0, 50 * MS)
        # Check 1000 B vision_sensor (1028 B IP) still requires >= 2 grants for MCS 5..8
        ch = InFCorrelatedChannel("dev", 1000, v4_cfg.num_ues, v4_cfg.total_batches, v4_cfg.channel)
        for mcs in (5, 6, 7, 8):
            self.assertLess(ch.width_table(mcs)[51], 1000 + 28)
        # Check exact conservation on v4
        res = run_episode("dev", 1000, v4_cfg, MyopicVQDPPPolicy())
        c = res.costs
        self.assertEqual(
            c["acked_ip_bytes"] + c["expired_ip_bytes"] + c["harq_failed_ip_bytes"] + c["unsent_ip_bytes"],
            c["input_ip_bytes"],
        )

    def test_blind_cert_split_locked(self) -> None:
        with self.assertRaises(PermissionError):
            run_episode("cert", 2000, self.cfg, MyopicVQDPPPolicy(), SeedSplitConfig(), allow_cert=False)


if __name__ == "__main__":
    unittest.main()
