"""v7.1 ICC/GLOBECOM Main-Track Closure Core Module (`OARC-v5` + Independent External Baselines +
Independent Frequency-Selective EESM/CB-Segmented Physical Layer + Bit-Exact Fast Inference).

Zero modifications to ANY of the `227/227` prior frozen SHA-256 locked files:
  - `189` pre-v7 locks (`v4..v6.1`)
  - `19` `v7 DEV` locks (`r20_6g_tsn/artifacts/v7_audit_closed_dev64_20261203/V7_DEV_SHA256_LOCK.json`)
  - `19` `v7 CERT16` locks (`r20_6g_tsn/artifacts/v7_cert16_final_20261203/V7_CERT16_SHA256_LOCK.json`)

Key Scientific & Engineering Closures:
  1. [Item 2 & P1-4] `ZeroFallbackExactMsgCollector` + `run_episode_zero_fallback_credit`:
     - Explicit audit counters (`n_exact_mapped_success`, `n_fallback_ptr_used`, `n_missing_map_error`,
       `n_out_of_order_completed`) with strict cross-episode cleanup and optional `assert_zero_fallback=True`.
     - Supports `use_vq=False` (`_buf_q == 0` everywhere, `pos_drift_weight=0.0`, `q_level_weight=0.0`)
       with the EXACT same `beta_u1_margin = 0.25` and `ZeroFallbackExactMsg` parent-grant reward attribution
       for 100% unconfounded same-collector `NoVQ_v71` ablation.
  2. [P1-5] `OARCv5FastInferencePolicy`:
     - Allocation-hoisted, single-pass `estimate()`, unrolled IEEE-754 left-to-right `18 -> 10 -> 3` MLP,
       full-width selection-key precomputation, and zero-closure channel hook path.
     - Guaranteed 100.000% grant-by-grant bit-exact equivalence to `OARCv5CrossLayerPolicy` across
       all `16 UE` and `32 UE` nominal, drift, and PHY shock regimes.
  3. [Item 4] Two Genuinely Independent External Baselines (ZERO `OARC-v5` frontend, ZERO 18-dim features):
     - `ExtRHCLP3StepPolicy`: 3-batch (`15 ms` = `6` UL slots) receding-horizon continuous LP relaxation
       solved via exact per-UE fractional-knapsack dual coordinate ascent + PRB-feasible integer rounding,
       using ONLY raw 3GPP observables (`BSR`, `TTD`, `CQI_MCS`, `HARQ_retx`, `emp_ACK_rate`, `SLA_deficit`).
     - `ExtRawStateLagPPOPolicy`: Standalone `8 -> 32 -> 16 -> 3` (`867`-param) 2-layer tanh MLP actor
       using ONLY raw 8D wireless state (`[is_plc, is_vis, is_async, bsr_kb, ttd_20ms, cqi_norm, retx_flag,
       emp_miss_excess]`), zero VQ, zero TSN gate/cliff indicators, zero `Lex-BBF` deploy shield.
  4. [P1 Core Study] `IndepEESMFreqSelNRChannel` + `run_episode_indep_eesm`:
     - `N_sb = 6` correlated frequency-selective subbands across 51 PRBs + optional neighbor-cell bursty ICI;
     - Modulation-specific EESM effective SINR (`beta_QPSK=1.52`, `beta_16QAM=4.35`, `beta_64QAM=11.80`);
     - 3GPP TS 38.212 LDPC Base Graph 2 code-block segmentation `C = ceil((8*TBS + 24)/3840)` with
       Gaussian `0.5 * erfc(...)` CB-BLER, short-packet finite-blocklength dispersion penalty, and
       `TB-BLER = 1 - (1 - CB-BLER)^C`;
     - 4-bit quantized noisy CQI (`sigma_cqi = 1.0 dB`), `0.82`-efficiency IR-HARQ combining, and
       strictly causal `fb_pub_ns < cut_ns` OLLA.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from r20_6g_tsn.hetero_vq import env as env_mod
from r20_6g_tsn.hetero_vq.config import (
    CellConfig,
    DECISION_OFFSET_NS,
    InFChannelConfig,
    MS,
    PERIOD_NS,
    SLOT_NS,
    SLOT_OFFSETS_NS,
    SeedSplitConfig,
    US,
    make_v4_cell_config,
)
from r20_6g_tsn.hetero_vq.env import GrantSpec, run_episode
from r20_6g_tsn.hetero_vq.hlg_lex_cbf_v4 import lex_cbf_tier_for_budget
from r20_6g_tsn.hetero_vq.hlg_vq_rl import episode_allowed_miss_budget
from r20_6g_tsn.hetero_vq.oarc_v3_clean_v4 import OARCv3Config
from r20_6g_tsn.hetero_vq.physics import (
    InFCorrelatedChannel,
    MCS_TABLE_1,
    inf_dl_nlos_path_loss_db,
    keyed_normal,
    keyed_u01,
)
from r20_6g_tsn.hetero_vq.sci_extensions_v4 import order_slot_grants_general
from r20_6g_tsn.hetero_vq.vq_ledger import HeteroVQLedger
from r20_6g_tsn.std_rl.oarc_v4_crosslayer import OARCCoupledSINRChannel
from r20_6g_tsn.std_rl.oarc_v45_crosslayer import NR_TS38214_URLLC_SINR_THRESH_DB
from r20_6g_tsn.std_rl.v6_1_core_refinement import OARC_V61_ADAPT_BASE_CFG
from r20_6g_tsn.std_rl.v7_oarc_v5_core import (
    CausalSeparatedSINRChannel,
    OARCv5CrossLayerPolicy,
    OARCv5DualAdaptiveCalibrator,
    verify_all_189_prior_locks_untouched,
    verify_standalone_v7_manifest,
)
from r20_6g_tsn.std_rl.v7_trainers import ExactMsgSlotAlignedCollector


V7_DEV_LOCK_PATH = Path("r20_6g_tsn/artifacts/v7_audit_closed_dev64_20261203/V7_DEV_SHA256_LOCK.json")
V7_CERT_LOCK_PATH = Path("r20_6g_tsn/artifacts/v7_cert16_final_20261203/V7_CERT16_SHA256_LOCK.json")
V71_OUT_DIR = Path("r20_6g_tsn/artifacts/v7_1_maintrack_closure_20261204")

# Virgin held-out DEV slice `[1200..1263]` (`split="dev"`, `allow_cert=False`, verified zero prior usage!)
V71_DEV_HELD64_EPISODES: Tuple[int, ...] = tuple(range(1200, 1264))


# ---------------------------------------------------------------------------
# 0. Full `227/227` Prior Lock Integrity Verifier (`189` pre-v7 + `19` v7 DEV + `19` v7 CERT16)
# ---------------------------------------------------------------------------

def verify_all_227_prior_locks_untouched() -> Dict[str, int]:
    """Verify ALL 189 pre-v7 locks PLUS 19 v7 DEV locks PLUS 19 v7 CERT16 locks = 227 files untouched."""
    pre = verify_all_189_prior_locks_untouched()
    v7_dev = verify_standalone_v7_manifest(V7_DEV_LOCK_PATH)
    v7_cert = verify_standalone_v7_manifest(V7_CERT_LOCK_PATH)
    out = dict(pre)
    out["v7_dev"] = v7_dev["total_verified"]
    out["v7_cert16"] = v7_cert["total_verified"]
    out["total"] = pre["total"] + v7_dev["total_verified"] + v7_cert["total_verified"]
    if out["total"] != 227:
        raise RuntimeError(f"Expected 227 prior locked files, got {out['total']}: {out}")
    return out


# ---------------------------------------------------------------------------
# 1. [Item 2 & P1-4] Zero-Fallback Exact-Message Collector (`VQ` and True Same-Collector `NoVQ`)
# ---------------------------------------------------------------------------

class ZeroFallbackExactMsgCollector(ExactMsgSlotAlignedCollector):
    """Hardened exact-message collector with zero-fallback audit counters and clean `use_vq=False` parity:
      - Tracks `n_exact_mapped_success`, `n_fallback_ptr_used`, `n_missing_map_error`, `n_out_of_order_completed`,
        and `last_completed_seq_by_ue`.
      - When `assert_zero_fallback=True` (used in ALL `v7.1` training runs), any fallback pointer usage or
        missing radio-segment mapping raises an immediate `AssertionError`.
      - When `use_vq=False`, `_sync_vq_and_attribute_cost` keeps `_buf_q == [0.0] * num_ues` and sets
        `pos_drift_weight = 0.0, q_level_weight = 0.0` (zero VQ leakage in actor, critic, or drift cost)
        while preserving 100% identical `beta_u1_margin`, `ZeroFallbackExactMsg` credit, and SLA miss costs.
    """

    name = "v71_zero_fallback_exact_msg_collector"

    def __init__(
        self,
        theta: Sequence[float],
        temperature: float,
        rng_ns: str,
        rng_ep_tag: int,
        shield_r_deploy: int = -1,
        beta_u1_margin: float = 0.25,
        cost_lookback_k: int = 3,
        use_vq: bool = True,
        miss_cost_weight: float = 1.40,
        pos_drift_weight: float = 0.08,
        q_level_weight: float = 0.015,
        assert_zero_fallback: bool = True,
    ):
        eff_p_drift = float(pos_drift_weight) if use_vq else 0.0
        eff_q_level = float(q_level_weight) if use_vq else 0.0
        super().__init__(
            theta=theta,
            temperature=temperature,
            rng_ns=rng_ns,
            rng_ep_tag=rng_ep_tag,
            shield_r_deploy=shield_r_deploy,
            beta_u1_margin=beta_u1_margin,
            cost_lookback_k=cost_lookback_k,
            use_vq=use_vq,
            miss_cost_weight=miss_cost_weight,
            pos_drift_weight=eff_p_drift,
            q_level_weight=eff_q_level,
        )
        self.assert_zero_fallback = bool(assert_zero_fallback)
        self.n_exact_mapped_success: int = 0
        self.n_fallback_ptr_used: int = 0
        self.n_missing_map_error: int = 0
        self.n_out_of_order_completed: int = 0
        self._max_completed_seq_by_ue: Dict[int, int] = {}

    def reset(self, cfg: CellConfig) -> None:
        super().reset(cfg)
        self.n_exact_mapped_success = 0
        self.n_fallback_ptr_used = 0
        self.n_missing_map_error = 0
        self.n_out_of_order_completed = 0
        self._max_completed_seq_by_ue = {}

    def _sync_vq_and_attribute_cost(self, ledger: HeteroVQLedger, cfg: CellConfig) -> List[float]:
        if self.use_vq:
            return super()._sync_vq_and_attribute_cost(ledger, cfg)
        # Strictly zero VQ state when `use_vq == False` (identical to `AsymNoVQExactCollector`)
        miss_c_tot = self._pending_miss_c
        self._pending_miss_c = 0.0
        for u in range(cfg.num_ues):
            st = ledger.ues[u]
            if not (st.spec.is_periodic and st.spec.is_protected_sla):
                continue
            dc = st.public_completed_periods - self._last_comp[u]
            dm = st.public_missed_periods - self._last_miss[u]
            if dc > 0 or dm > 0:
                self._last_comp[u] = st.public_completed_periods
                self._last_miss[u] = st.public_missed_periods
                if dm > 0:
                    miss_c_tot += self.miss_cost_weight * (float(dm) / float(self._allowed_budget[u]))
                    self.n_window_miss_events += 1
        if miss_c_tot > 0.0:
            self._distribute_miss_cost_k(miss_c_tot)
        return self._buf_q

    def _attach_nwtt_observer(self, ledger: HeteroVQLedger, cfg: CellConfig) -> None:
        if id(ledger) == self._hooked_ledger_id:
            return
        self._hooked_ledger_id = id(ledger)
        async_ues = [u for u in range(cfg.num_ues) if not ledger.ues[u].spec.is_periodic]
        for u in async_ues:
            st = ledger.ues[u]
            orig_fn = st.observe_nwtt_egress

            def _make_wrapped(ue_id: int, st_ref, fn_ref):
                def _wrapped(seq_in_ue: int, num_packets: int, egress_end_ns: int, due_ns: int) -> None:
                    key = (ue_id, seq_in_ue)
                    prev_cnt = st_ref.msg_pkt_done_counts.get(key, 0)
                    fn_ref(seq_in_ue, num_packets, egress_end_ns, due_ns)
                    if prev_cnt + 1 >= num_packets:
                        prev_max = self._max_completed_seq_by_ue.get(ue_id, -1)
                        if seq_in_ue < prev_max:
                            self.n_out_of_order_completed += 1
                        else:
                            self._max_completed_seq_by_ue[ue_id] = seq_in_ue

                        self._async_total_cnt[ue_id] += 1
                        if egress_end_ns <= due_ns:
                            rates = [
                                (self._async_timely_cnt[j] + 1.0) / float(self._async_total_cnt[j] + 1.5)
                                for j in async_ues
                            ]
                            mean_r = sum(rates) / float(max(1, len(rates)))
                            u_r = (self._async_timely_cnt[ue_id] + 1.0) / float(self._async_total_cnt[ue_id] + 1.5)
                            lag = max(0.0, mean_r - u_r)
                            self._async_timely_cnt[ue_id] += 1
                            rew_val = 1.0 + self.fair_boost * (3.0 * lag + 0.20 * min(3.0, st_ref.vq_starvation))
                            self.exact_reward_emitted += rew_val
                            self.n_exact_msg_timely += 1

                            gmap = self.msg_grant_bytes.pop(key, None)
                            if gmap:
                                self.n_exact_mapped_success += 1
                                if len(gmap) > 1:
                                    self.n_multi_grant_timely += 1
                                last_true_t = max(gmap.keys())
                                if last_true_t != self._last_async_grant_t[ue_id]:
                                    self.n_legacy_ptr_mismatches += 1
                                tot_b = float(sum(gmap.values()))
                                credited_here = 0.0
                                cur_last = len(self.transitions) - 1
                                for t_g, b_g in gmap.items():
                                    if 0 <= t_g < len(self.transitions):
                                        share = rew_val * (b_g / tot_b)
                                        self.transitions[t_g].step_reward += share
                                        credited_here += share
                                        self.max_async_attr_lag = max(self.max_async_attr_lag, cur_last - t_g)
                                self.exact_reward_credited += credited_here
                                self.n_exact_async_attrs += 1
                                if abs(rew_val - credited_here) > 1e-12:
                                    self._unattributed_async_rew += (rew_val - credited_here)
                            else:
                                self.n_missing_map_error += 1
                                if self.assert_zero_fallback:
                                    raise AssertionError(
                                        f"ZeroFallbackExactMsgCollector: missing radio-segment grant map for "
                                        f"(ue={ue_id}, seq={seq_in_ue})!"
                                    )
                                self.n_fallback_ptr_used += 1
                                t_grant = self._last_async_grant_t[ue_id]
                                if 0 <= t_grant < len(self.transitions):
                                    self.transitions[t_grant].step_reward += rew_val
                                    self.exact_reward_credited += rew_val
                                    self.n_exact_async_attrs += 1
                                else:
                                    self._unattributed_async_rew += rew_val
                return _wrapped

            st.observe_nwtt_egress = _make_wrapped(u, st, orig_fn)  # type: ignore[method-assign]


def run_episode_zero_fallback_credit(
    split: str,
    ep_id: int,
    cfg: CellConfig,
    collector: ZeroFallbackExactMsgCollector,
    seed_cfg: SeedSplitConfig,
    allow_cert: bool = False,
    sinr_offset_db: float = 0.0,
    custom_messages=None,
    custom_channel=None,
):
    """Run episode with non-intrusive radio-segment settlement hook and strict post-episode conservation check."""
    buf_cls = env_mod._PrivateUEBuffer
    orig_settle = buf_cls.settle_tb

    def _wrapped_settle(self_b, ok, attempt, segs, ready_ns):
        pkts, gave = orig_settle(self_b, ok, attempt, segs, ready_ns)
        collector.record_radio_tb_segments(ok, segs)
        return pkts, gave

    buf_cls.settle_tb = _wrapped_settle  # type: ignore[method-assign]
    try:
        res = run_episode(
            split, ep_id, cfg, collector, seed_cfg, allow_cert,
            sinr_offset_db=sinr_offset_db,
            custom_messages=custom_messages,
            custom_channel=custom_channel,
        )
    finally:
        buf_cls.settle_tb = orig_settle  # type: ignore[method-assign]

    if collector.assert_zero_fallback:
        if collector.n_fallback_ptr_used != 0 or collector.n_missing_map_error != 0:
            raise AssertionError(
                f"Fallback/missing map detected on ep={ep_id}: "
                f"fallback={collector.n_fallback_ptr_used}, missing={collector.n_missing_map_error}"
            )
        if abs(collector.exact_reward_emitted - (collector.exact_reward_credited + collector._unattributed_async_rew)) > 1e-9:
            raise AssertionError(
                f"Reward conservation violated on ep={ep_id}: "
                f"emitted={collector.exact_reward_emitted} != credited={collector.exact_reward_credited}"
            )
    return res


# ---------------------------------------------------------------------------
# 2. [P1-5] Bit-Exact Allocation-Hoisted `OARCv5FastInferencePolicy` (`< 500 us` Real-Time Kernel)
# ---------------------------------------------------------------------------

class OARCv5FastInferencePolicy(OARCv5CrossLayerPolicy):
    """Bit-exact real-time inference path for `OARCv5CrossLayerPolicy`:
      - Single-pass `st.estimate()` per batch (replaces 4-5 redundant ledger scans per UE);
      - Left-to-right IEEE-754 unrolled `18 -> 10 -> 3` equivariant MLP forward pass;
      - Precomputed per-(UE, slot) full-width selection keys outside the greedy allocation loop;
      - Direct batch-aware `set_la_risk_offset(..., batch=batch)` without per-batch closure monkeypatching.
      Produces 100.000% identical `(ue, pos)` grant lists on every batch as `OARCv5CrossLayerPolicy`.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._w1_rows: Tuple[Tuple[float, ...], ...] = tuple(self.w1)
        self._b1_t: Tuple[float, ...] = tuple(self.b1)
        self._w2_0: Tuple[float, ...] = self.w2[0]
        self._w2_1: Tuple[float, ...] = self.w2[1]
        self._w2_2: Tuple[float, ...] = self.w2[2]
        self._b2_0: float = self.b2[0]
        self._b2_1: float = self.b2[1]
        self._b2_2: float = self.b2[2]
        self._eff_mode: str = "no_vq" if (not self.use_vq and self.ablation_mode == "full") else self.ablation_mode
        self._no_vq_mode: bool = (not self.use_vq) or (self.ablation_mode == "no_vq")
        self._n_cached_ues: int = 0
        self._is_per: Tuple[bool, ...] = ()
        self._is_prot: Tuple[bool, ...] = ()
        self._is_plc_f: Tuple[float, ...] = ()
        self._is_vis_f: Tuple[float, ...] = ()
        self._is_asy_f: Tuple[float, ...] = ()
        self._nom_dl_ns: Tuple[int, ...] = ()
        self._nom_ip_b: Tuple[int, ...] = ()
        self._period_ns: Tuple[int, ...] = ()
        self._prot_indices: Tuple[int, ...] = ()
        self._per_indices: Tuple[int, ...] = ()

    def reset(self, cfg: CellConfig) -> None:
        super().reset(cfg)
        n = cfg.num_ues
        self._n_cached_ues = n
        is_per, is_prot = [], []
        is_plc_f, is_vis_f, is_asy_f = [], [], []
        nom_dl_ns, nom_ip_b, period_ns = [], [], []
        prot_idx, per_idx = [], []
        for u in range(n):
            spec = cfg.class_of_ue(u)
            is_per.append(spec.is_periodic)
            is_prot.append(spec.is_protected_sla)
            is_plc_f.append(1.0 if spec.name == "motion_plc" else 0.0)
            is_vis_f.append(1.0 if spec.name == "vision_sensor" else 0.0)
            is_asy_f.append(1.0 if spec.name == "async_event" else 0.0)
            nom_dl_ns.append(spec.deadline_choices_ns[0])
            nom_ip_b.append(max(1, spec.payload_choices_B[-1] + 28))
            period_ns.append(spec.period_ns)
            if spec.is_protected_sla:
                prot_idx.append(u)
            if spec.is_periodic:
                per_idx.append(u)
        self._is_per = tuple(is_per)
        self._is_prot = tuple(is_prot)
        self._is_plc_f = tuple(is_plc_f)
        self._is_vis_f = tuple(is_vis_f)
        self._is_asy_f = tuple(is_asy_f)
        self._nom_dl_ns = tuple(nom_dl_ns)
        self._nom_ip_b = tuple(nom_ip_b)
        self._period_ns = tuple(period_ns)
        self._prot_indices = tuple(prot_idx)
        self._per_indices = tuple(per_idx)

    def _forward_ue_unrolled(
        self,
        f0: float, f1: float, f2: float, f3: float, f4: float, f5: float,
        f6: float, f7: float, f8: float, f9: float, f10: float, f11: float,
        f12: float, f13: float, f14: float, f15: float, f16: float, f17: float,
    ) -> Tuple[float, float, float]:
        _tanh = math.tanh
        w1 = self._w1_rows
        b1 = self._b1_t
        r = w1[0]
        h0 = _tanh(((((((((((((((((((b1[0] + r[0]*f0) + r[1]*f1) + r[2]*f2) + r[3]*f3) + r[4]*f4) + r[5]*f5) + r[6]*f6) + r[7]*f7) + r[8]*f8) + r[9]*f9) + r[10]*f10) + r[11]*f11) + r[12]*f12) + r[13]*f13) + r[14]*f14) + r[15]*f15) + r[16]*f16) + r[17]*f17))
        r = w1[1]
        h1 = _tanh(((((((((((((((((((b1[1] + r[0]*f0) + r[1]*f1) + r[2]*f2) + r[3]*f3) + r[4]*f4) + r[5]*f5) + r[6]*f6) + r[7]*f7) + r[8]*f8) + r[9]*f9) + r[10]*f10) + r[11]*f11) + r[12]*f12) + r[13]*f13) + r[14]*f14) + r[15]*f15) + r[16]*f16) + r[17]*f17))
        r = w1[2]
        h2 = _tanh(((((((((((((((((((b1[2] + r[0]*f0) + r[1]*f1) + r[2]*f2) + r[3]*f3) + r[4]*f4) + r[5]*f5) + r[6]*f6) + r[7]*f7) + r[8]*f8) + r[9]*f9) + r[10]*f10) + r[11]*f11) + r[12]*f12) + r[13]*f13) + r[14]*f14) + r[15]*f15) + r[16]*f16) + r[17]*f17))
        r = w1[3]
        h3 = _tanh(((((((((((((((((((b1[3] + r[0]*f0) + r[1]*f1) + r[2]*f2) + r[3]*f3) + r[4]*f4) + r[5]*f5) + r[6]*f6) + r[7]*f7) + r[8]*f8) + r[9]*f9) + r[10]*f10) + r[11]*f11) + r[12]*f12) + r[13]*f13) + r[14]*f14) + r[15]*f15) + r[16]*f16) + r[17]*f17))
        r = w1[4]
        h4 = _tanh(((((((((((((((((((b1[4] + r[0]*f0) + r[1]*f1) + r[2]*f2) + r[3]*f3) + r[4]*f4) + r[5]*f5) + r[6]*f6) + r[7]*f7) + r[8]*f8) + r[9]*f9) + r[10]*f10) + r[11]*f11) + r[12]*f12) + r[13]*f13) + r[14]*f14) + r[15]*f15) + r[16]*f16) + r[17]*f17))
        r = w1[5]
        h5 = _tanh(((((((((((((((((((b1[5] + r[0]*f0) + r[1]*f1) + r[2]*f2) + r[3]*f3) + r[4]*f4) + r[5]*f5) + r[6]*f6) + r[7]*f7) + r[8]*f8) + r[9]*f9) + r[10]*f10) + r[11]*f11) + r[12]*f12) + r[13]*f13) + r[14]*f14) + r[15]*f15) + r[16]*f16) + r[17]*f17))
        r = w1[6]
        h6 = _tanh(((((((((((((((((((b1[6] + r[0]*f0) + r[1]*f1) + r[2]*f2) + r[3]*f3) + r[4]*f4) + r[5]*f5) + r[6]*f6) + r[7]*f7) + r[8]*f8) + r[9]*f9) + r[10]*f10) + r[11]*f11) + r[12]*f12) + r[13]*f13) + r[14]*f14) + r[15]*f15) + r[16]*f16) + r[17]*f17))
        r = w1[7]
        h7 = _tanh(((((((((((((((((((b1[7] + r[0]*f0) + r[1]*f1) + r[2]*f2) + r[3]*f3) + r[4]*f4) + r[5]*f5) + r[6]*f6) + r[7]*f7) + r[8]*f8) + r[9]*f9) + r[10]*f10) + r[11]*f11) + r[12]*f12) + r[13]*f13) + r[14]*f14) + r[15]*f15) + r[16]*f16) + r[17]*f17))
        r = w1[8]
        h8 = _tanh(((((((((((((((((((b1[8] + r[0]*f0) + r[1]*f1) + r[2]*f2) + r[3]*f3) + r[4]*f4) + r[5]*f5) + r[6]*f6) + r[7]*f7) + r[8]*f8) + r[9]*f9) + r[10]*f10) + r[11]*f11) + r[12]*f12) + r[13]*f13) + r[14]*f14) + r[15]*f15) + r[16]*f16) + r[17]*f17))
        r = w1[9]
        h9 = _tanh(((((((((((((((((((b1[9] + r[0]*f0) + r[1]*f1) + r[2]*f2) + r[3]*f3) + r[4]*f4) + r[5]*f5) + r[6]*f6) + r[7]*f7) + r[8]*f8) + r[9]*f9) + r[10]*f10) + r[11]*f11) + r[12]*f12) + r[13]*f13) + r[14]*f14) + r[15]*f15) + r[16]*f16) + r[17]*f17))

        r = self._w2_0
        o0 = ((((((((((self._b2_0 + r[0]*h0) + r[1]*h1) + r[2]*h2) + r[3]*h3) + r[4]*h4) + r[5]*h5) + r[6]*h6) + r[7]*h7) + r[8]*h8) + r[9]*h9)
        r = self._w2_1
        o1 = ((((((((((self._b2_1 + r[0]*h0) + r[1]*h1) + r[2]*h2) + r[3]*h3) + r[4]*h4) + r[5]*h5) + r[6]*h6) + r[7]*h7) + r[8]*h8) + r[9]*h9)
        r = self._w2_2
        o2 = ((((((((((self._b2_2 + r[0]*h0) + r[1]*h1) + r[2]*h2) + r[3]*h3) + r[4]*h4) + r[5]*h5) + r[6]*h6) + r[7]*h7) + r[8]*h8) + r[9]*h9)
        return o0, o1, o2

    def _fast_frontend_pre_update(
        self,
        batch: int,
        cut_ns: int,
        ledger: HeteroVQLedger,
        channel: InFCorrelatedChannel,
        cfg: CellConfig,
        q_rc: Sequence[float],
        excess_bler: float,
    ) -> None:
        """Exact `CrossLayerCausalFrontendV45.pre_select_update` calling `set_la_risk_offset(..., batch=batch)`
        directly on `CausalSeparatedSINRChannel` without allocating a Python closure per batch."""
        fe = self.frontend
        n_ues = cfg.num_ues
        if fe.n_ues != n_ues:
            fe.reset(cfg)
        is_la_ch = fe.enable_pure_dyn_la and isinstance(channel, OARCCoupledSINRChannel)
        is_sep_ch = isinstance(channel, CausalSeparatedSINRChannel)
        ues = ledger.ues
        is_per_arr = self._is_per
        is_prot_arr = self._is_prot
        nom_dl_arr = self._nom_dl_ns
        per_ns_arr = self._period_ns
        min_mcs = cfg.channel.min_mcs

        for u in range(n_ues):
            st = ues[u]
            cur_done = st.issued - len(st.inflight)
            d_tb = cur_done - fe._prev_done[u]
            if d_tb > 0:
                exp_ret = fe._prev_ret[u] - fe._retx_prev[u]
                if exp_ret < 0:
                    exp_ret = 0
                d_nack = st.retry_pending_count - exp_ret
                if d_nack < 0:
                    d_nack = 0
                elif d_nack > d_tb:
                    d_nack = d_tb
                a = 1.0 - (0.88 ** d_tb)
                fe.ue_nack_ewma[u] = (1.0 - a) * fe.ue_nack_ewma[u] + a * (d_nack / float(d_tb))

            is_pp = is_per_arr[u] and is_prot_arr[u]
            if is_la_ch:
                if is_pp:
                    is_cpt = nom_dl_arr[u] <= 20 * MS
                    u_exc = fe.ue_nack_ewma[u] - 0.10
                    if u_exc < 0.0:
                        u_exc = 0.0
                    q_u = float(q_rc[u]) if (fe.enable_la_vq_term and u < len(q_rc)) else 0.0
                    dyn_off = fe.la_gain_scale * (-24.0 * excess_bler - 20.0 * u_exc - 2.0 * (2.0 if q_u > 2.0 else q_u))
                    tot_off = (-fe.la_max_backoff_db if dyn_off < -fe.la_max_backoff_db else dyn_off) if dyn_off < -0.25 else 0.0
                    if tot_off < -1e-9:
                        fe.la_active_grants += 1
                    fl = 0 if is_cpt else fe.pvi_mcs_floor
                    if is_sep_ch:
                        channel.set_la_risk_offset(u, tot_off, fl, batch=batch)  # type: ignore[call-arg]
                    else:
                        channel.set_la_risk_offset(u, tot_off, fl)
                else:
                    if is_sep_ch:
                        channel.set_la_risk_offset(u, 0.0, min_mcs, batch=batch)  # type: ignore[call-arg]
                    else:
                        channel.set_la_risk_offset(u, 0.0, min_mcs)

            if not is_pp:
                continue

            if fe.enable_tscai_track:
                pb = fe._probe_batch[u]
                if pb >= 0 and batch == pb + (1 if fe._probe_pos[u] == 0 else 2):
                    got_ack = st.bsr_public_ns > fe._prev_bsr_pub[u]
                    got_nack = st.retry_pending_count > fe._prev_retry_cnt[u]
                    if got_ack and not got_nack:
                        k_cyc = fe._probe_cycle[u]
                        p_pos = fe._probe_pos[u]
                        fits_one = fe._probe_cap[u] >= st.nominal_msg_ip_bytes
                        if p_pos == 0:
                            if fits_one:
                                cand_empty = (k_cyc >= 0) and (k_cyc not in st.timely_cycles_nwtt) and (st.upper_bytes == 0)
                            else:
                                cand_empty = (st.upper_bytes == 0) and (st.acked_bytes_since_empty == 0)
                        else:
                            cand_empty = (st.upper_bytes == 0) and (st.acked_bytes_since_empty == 0)
                        if cand_empty:
                            fe._empty_cand_ns[u] = st.bsr_sample_ns
                            fe._empty_cand_pos[u] = p_pos
                        else:
                            fe._empty_cand_ns[u] = -1
                            if p_pos == 0:
                                fe.drift_state[u] = 0
                                fe._shifted_cycles[u] = 0
                                fe._was_reprobe[u] = False
                            elif p_pos == 1 and fe._was_reprobe[u]:
                                fe.drift_state[u] = 0
                                fe._shifted_cycles[u] = 0
                                fe._was_reprobe[u] = False

                if fe._empty_cand_ns[u] >= 0:
                    raw_sr_ns = st.sr_sample_ns
                    eff_sr_ns = raw_sr_ns
                    if raw_sr_ns > fe._empty_cand_ns[u]:
                        if fe.sr_drop_prob > 0.0 and keyed_u01("nonideal_sr_event", u, raw_sr_ns) < fe.sr_drop_prob:
                            if fe._seen_dropped_sr[u] != raw_sr_ns:
                                fe.sr_dropped_events += 1
                                fe._seen_dropped_sr[u] = raw_sr_ns
                            eff_sr_ns = -1
                        elif fe.sr_extra_delay_us > 0:
                            delayed_pub_ns = raw_sr_ns + fe.sr_extra_delay_us * US
                            eff_sr_ns = -1 if cut_ns < delayed_pub_ns else delayed_pub_ns
                    dt_sr = eff_sr_ns - fe._empty_cand_ns[u]
                    if eff_sr_ns > 0 and 0 < dt_sr <= 12 * MS + fe.sr_extra_delay_us * US:
                        nxt = 2 if fe._empty_cand_pos[u] == 1 else 1
                        if fe.drift_state[u] != nxt:
                            fe.drift_triggers += 1
                        fe._was_reprobe[u] = False
                        fe.drift_state[u] = nxt
                        fe._shifted_cycles[u] = 0
                        fe._empty_cand_ns[u] = -1
                    elif cut_ns - fe._empty_cand_ns[u] > 15 * MS + fe.sr_extra_delay_us * US:
                        fe._empty_cand_ns[u] = -1

                dm_tscai = st.public_missed_periods - fe._prev_missed_periods[u]
                if fe.drift_state[u] > 0 and (
                    fe._shifted_cycles[u] >= fe.tscai_reprobe_cycles
                    or (dm_tscai > 0 and fe._shifted_cycles[u] >= 4)
                ):
                    fe.drift_state[u] = max(0, fe.drift_state[u] - 1)
                    fe._shifted_cycles[u] = 0
                    fe._was_reprobe[u] = True

            fe._prev_bsr_pub[u] = st.bsr_public_ns
            fe._prev_retry_cnt[u] = st.retry_pending_count
            fe._prev_missed_periods[u] = st.public_missed_periods

    def select_grants(
        self,
        batch: int,
        cut_ns: int,
        ledger: HeteroVQLedger,
        channel: InFCorrelatedChannel,
        cfg: CellConfig,
    ) -> List[GrantSpec]:
        if self.record_cf_audit:
            # Counterfactual audit is an offline evaluation probe, not the real-time gNB loop
            return super().select_grants(batch, cut_ns, ledger, channel, cfg)

        n_ues = cfg.num_ues
        if self._n_cached_ues != n_ues:
            self.reset(cfg)

        if hasattr(channel, "flush_causal_olla"):
            channel.flush_causal_olla(cut_ns)
        fe = self.frontend
        if isinstance(self.calibrator, OARCv5DualAdaptiveCalibrator):
            self.calibrator.set_cell_drift_active(fe.n_ues == n_ues and any(d > 0 for d in fe.drift_state))

        q_rc, v_t, r_hard_vec, _, link_stress = self.calibrator.observe_and_update(ledger, cfg)
        self._fast_frontend_pre_update(batch, cut_ns, ledger, channel, cfg, q_rc, self.calibrator.last_excess_bler)

        ues = ledger.ues
        elig: List[int] = []
        est_b_arr: List[int] = [0] * n_ues
        est_src_arr: List[str] = [""] * n_ues
        start_u = batch % n_ues
        for u in range(start_u, n_ues):
            eb, esrc = ues[u].estimate()
            if eb > 0:
                elig.append(u)
                est_b_arr[u] = eb
                est_src_arr[u] = esrc
        for u in range(0, start_u):
            eb, esrc = ues[u].estimate()
            if eb > 0:
                elig.append(u)
                est_b_arr[u] = eb
                est_src_arr[u] = esrc

        if not elig:
            fe.post_select_commit(batch, cut_ns, [], {}, ledger, cfg)
            self.calibrator.commit_observation([], ledger)
            return []

        cut_next = cut_ns + PERIOD_NS
        ep_dur = cfg.episode_duration_ns
        next_tscai = 0
        per_ns_arr = self._period_ns
        for u in self._per_indices:
            pa = ues[u].phase_anchor_ns
            if pa is None or cut_next < pa + 400_000:
                continue
            p_ns = per_ns_arr[u]
            k = (cut_next - 400_000 - pa) // p_ns
            rel_k = pa + k * p_ns
            if 0 <= rel_k < ep_dur and cut_ns < rel_k + 400_000 <= cut_next:
                next_tscai += 1

        ch_cfg = cfg.channel
        prbs_per_slot = ch_cfg.prbs_per_slot
        max_grants_batch = ch_cfg.max_grants_per_batch
        max_grants_slot = ch_cfg.max_grants_per_slot
        inv_prb = 1.0 / float(prbs_per_slot)
        inv_vt = 1.0 / v_t
        v_max = self.v_max
        inv_vmax = 1.0 / v_max
        prb_w = self.prb_weight
        u1_disc = self.u1_drift_discount
        vq_w = self.vq_drift_weight

        n_elig = len(elig)
        g_scale = 4.0 / float(max(1, max_grants_batch))
        n_elig_eff = max(1, int(round(n_elig * g_scale)))
        next_tscai_eff = int(round(next_tscai * g_scale))
        f17 = 0.5 * (2.0 if n_elig_eff > 16 else n_elig_eff / 8.0) + 0.5 * (next_tscai_eff / 4.0)

        no_vq_mode = self._no_vq_mode
        eff_mode = self._eff_mode
        no_starv_eff = eff_mode in ("no_vq", "vq_sla_only")
        no_fade = eff_mode == "no_fade_feat"
        no_tsn = eff_mode == "no_tsn_gate_feat"

        max_prot_debt = 0.0
        if not no_vq_mode:
            for j in self._prot_indices:
                qj = q_rc[j]
                if qj > max_prot_debt:
                    max_prot_debt = qj
        starv_gate = 1.0 / (1.0 + self.prot_gate_k * (max_prot_debt if max_prot_debt > 0.0 else 0.0))
        starv_scale = self.starv_scale
        allowed_bud = self.calibrator._allowed_budget

        oc = self.oarc_cfg
        en_cliff = oc.enable_cliff_phys
        en_harq_u0 = oc.enable_harq_u0
        min_ovr = self.minimal_override_mode

        is_per_arr = self._is_per
        is_prot_arr = self._is_prot
        is_plc_arr = self._is_plc_f
        is_vis_arr = self._is_vis_f
        is_asy_arr = self._is_asy_f
        nom_dl_arr = self._nom_dl_ns
        nom_ip_arr = self._nom_ip_b

        _tanh = math.tanh
        _min_width = channel.min_width_for_bytes
        _wtable = channel.width_table
        _pub_mcs = channel.public_mcs
        _pub_mean_mcs = channel.public_mean_mcs
        rho = ch_cfg.temporal_rho
        min_mcs = ch_cfg.min_mcs
        max_mcs = ch_cfg.max_mcs
        ms_f = float(MS)
        en_tscai = fe.enable_tscai_track
        drift_states = fe.drift_state

        fresh_flags: Dict[int, bool] = {}
        items: List[Tuple] = []

        for u in elig:
            st = ues[u]
            est_b = est_b_arr[u]
            is_per = is_per_arr[u]
            is_prot = is_prot_arr[u]

            pa = st.phase_anchor_ns
            if is_per and pa is not None and cut_ns >= pa:
                p_ns = per_ns_arr[u]
                k_cyc = (cut_ns - pa) // p_ns
                rem_ns = (pa + k_cyc * p_ns + nom_dl_arr[u]) - cut_ns
            elif st.since_ns is None:
                rem_ns = nom_dl_arr[u]
            else:
                el = cut_ns - st.since_ns
                rem_ns = nom_dl_arr[u] - ((el if el > 0 else 0) + 2_500_000)
            rem_ms = rem_ns / ms_f

            m_now = _pub_mcs(u, batch)
            m_bar = _pub_mean_mcs(u)
            wtab = _wtable(m_now)
            cap_full = wtab[prbs_per_slot]

            completable_1slot = 1.0 if cap_full >= est_b else 0.0
            rel_fade = 0.0 if no_fade else (m_now - m_bar) / 5.0

            if no_tsn:
                f11 = f12 = f13 = f14 = 0.0
            else:
                f11 = 1.0 if (is_per and rem_ms < 4.65) else 0.0
                f12 = 1.0 if (completable_1slot > 0.5 and 4.65 <= rem_ms < 9.70) else 0.0
                f13 = 1.0 if (is_per and completable_1slot < 0.5 and rem_ms < 9.65) else 0.0
                f14 = 1.0 if (completable_1slot < 0.5 and 9.65 <= rem_ms <= 15.2) else 0.0

            if no_vq_mode:
                f15 = 0.0
            else:
                qu = q_rc[u]
                f15 = 2.5 if qu > 2.5 else qu

            if no_starv_eff or is_per:
                f16 = 0.0
            else:
                sv = st.vq_starvation
                f16 = _tanh((sv if sv > 0.0 else 0.0) / starv_scale) * starv_gate

            f3 = est_b / 1000.0
            if f3 > 1.5:
                f3 = 1.5
            f4 = rem_ms / 20.0
            if f4 < -0.5:
                f4 = -0.5
            elif f4 > 1.5:
                f4 = 1.5
            f5 = (m_now - 5.0) / 11.0
            f8 = cap_full / float(est_b)
            if f8 > 1.5:
                f8 = 1.5
            f9 = st.acked_bytes_since_empty / float(nom_ip_arr[u])
            if f9 > 0.99:
                f9 = 0.99
            f10 = 1.0 if st.retry_debt_bytes > 0 else 0.0

            l_u0, l_u1, l_skip = self._forward_ue_unrolled(
                is_plc_arr[u], is_vis_arr[u], is_asy_arr[u], f3, f4, f5,
                rel_fade, completable_1slot, f8, f9, f10, f11,
                f12, f13, f14, f15, f16, f17,
            )

            # Exact `multibatch_mean_capacity_feasibility`
            if is_per:
                if cap_full <= 0:
                    uncomp, needs_u0 = True, False
                elif cap_full >= est_b:
                    uncomp = rem_ms < 4.30
                    needs_u0 = 4.30 <= rem_ms < 9.30
                else:
                    k_future = int(math.floor((rem_ms - 4.30) / 5.0))
                    if k_future <= 0:
                        uncomp, needs_u0 = True, False
                    else:
                        rem_after = est_b - cap_full
                        cap_f_sum = 0
                        rho_k = 1.0
                        for _k in range(k_future):
                            rho_k *= rho
                            mk = int(round(rho_k * m_now + (1.0 - rho_k) * m_bar))
                            if mk < min_mcs:
                                mk = min_mcs
                            elif mk > max_mcs:
                                mk = max_mcs
                            cap_f_sum += _wtable(mk)[prbs_per_slot]
                        uncomp = rem_after > cap_f_sum
                        needs_u0 = False
            else:
                uncomp = (f11 > 0.5) or (f13 > 0.5)
                needs_u0 = f12 > 0.5

            # Exact `is_fresh_tscai` (reusing cached `est_src_arr[u]`!)
            if (
                is_per
                and st.retry_debt_bytes == 0
                and st.upper_bytes == 0
                and est_src_arr[u] == "bsr"
                and pa is not None
                and st.last_cut_ns >= pa + 400_000
            ):
                lcut = st.last_cut_ns
                p_ns = per_ns_arr[u]
                kc2 = (lcut - 400_000 - pa) // p_ns
                rk2 = pa + kc2 * p_ns
                is_fresh = (lcut - PERIOD_NS) < (rk2 + 400_000) <= lcut
            else:
                is_fresh = False
            fresh_flags[u] = is_fresh
            drift_act = drift_states[u] if (en_tscai and is_fresh) else 0

            raw_tier = lex_cbf_tier_for_budget(allowed_bud[u], st.public_missed_periods, r_hard_vec[u]) if (is_per and is_prot) else 0
            lyap_u0 = 0.0 if (no_vq_mode or vq_w <= 0.0 or uncomp or not is_prot) else (vq_w * q_rc[u])
            ct = 0 if (uncomp or not is_prot) else raw_tier

            dl0 = l_u0 - l_skip
            base_u0 = (v_max * math.tanh(dl0 / v_max)) if (is_prot and dl0 >= 0.0) else (v_t * math.tanh(dl0 * inv_vt))
            dl1_eff = (l_u0 if l_u0 >= l_u1 else l_u1) - l_skip if drift_act == 1 else (l_u1 - l_skip)
            base_u1 = (v_max * math.tanh(dl1_eff / v_max)) if (is_prot and dl1_eff >= 0.0) else (v_t * math.tanh(dl1_eff * inv_vt))

            w_full = _min_width(m_now, est_b, prbs_per_slot)
            cap_wfull = wtab[w_full]

            edf_urg = -round(rem_ms, 2) if ct > 0 else 0.0
            cliff_em = 1 if ct == 3 else 0
            ct_bonus = 0.1 * ct
            harq_trig = link_stress or (en_cliff and ct == 3)
            tight_harq_ok = (en_harq_u0 and harq_trig and nom_dl_arr[u] <= 20 * MS) if ct > 0 else False
            force_slot_sr = (
                link_stress or needs_u0 or (ct >= 2) or (st.retry_debt_bytes > 0) or (st.public_missed_periods >= 1)
            ) if (ct > 0 and min_ovr == "slack_retry") else True

            key0_f: Optional[Tuple] = None
            key1_f: Optional[Tuple] = None
            if cap_wfull > 0 and drift_act != 2:
                fin_f = cap_wfull >= est_b
                frac_f = 1.0 if fin_f else (cap_wfull / float(est_b))
                scale_f = 0.35 + 0.65 * frac_f
                prb_pen_f = prb_w * (w_full * inv_prb)

                if drift_act != 1:
                    g0_f = 1.0 if fin_f else 0.85
                    sc0_f = base_u0 * scale_f - prb_pen_f + lyap_u0 * g0_f
                    if ct > 0:
                        if min_ovr == "slack_retry":
                            sp0 = (1 if fin_f else 0) if force_slot_sr else 0
                        elif min_ovr == "no_slot_lock":
                            sp0 = 0
                        else:
                            sp0 = 1 if fin_f else 0
                        key0_f = (1, 1 if needs_u0 else 0, cliff_em, 1 if (tight_harq_ok and fin_f) else 0, edf_urg, sp0, sc0_f + ct_bonus)
                    else:
                        key0_f = (0, 0, 0, 0, 0.0, 0, sc0_f)

                is_lp1 = drift_act == 1
                g1_f = (1.0 if is_lp1 else (0.0 if needs_u0 else u1_disc)) if fin_f else 1.0
                sc1_f = base_u1 * scale_f - prb_pen_f + lyap_u0 * g1_f
                if ct > 0 and not needs_u0:
                    if min_ovr == "slack_retry":
                        sp1 = (1 if ((is_lp1 and fin_f) or (not fin_f)) else 0) if force_slot_sr else 0
                    elif min_ovr == "no_slot_lock":
                        sp1 = 0
                    else:
                        sp1 = 1 if ((is_lp1 and fin_f) or (not fin_f)) else 0
                    key1_f = (1, 0, cliff_em, 0, edf_urg, sp1, sc1_f + ct_bonus)
                else:
                    key1_f = (0, 0, 0, 0, 0.0, 0, sc1_f)

            items.append((
                u, est_b, m_now, wtab, w_full, cap_wfull, base_u0, base_u1, lyap_u0,
                needs_u0, ct, drift_act, edf_urg, cliff_em, ct_bonus, tight_harq_ok, force_slot_sr,
                key0_f, key1_f,
            ))

        chosen_full: List[Tuple[int, int, int]] = []
        used_mask = [False] * n_elig
        free0 = prbs_per_slot
        free1 = prbs_per_slot
        cnt0 = 0
        cnt1 = 0
        zero_key = (0, 0, 0, 0, 0.0, 0, 0.0)

        for _ in range(max_grants_batch):
            best_key = zero_key
            best_idx = -1
            best_pos = -1
            best_w = 0
            best_cap = 0

            if cnt0 < max_grants_slot and free0 > 0:
                for idx in range(n_elig):
                    if used_mask[idx]:
                        continue
                    it = items[idx]
                    d_act = it[11]
                    if d_act == 2 or d_act == 1:
                        continue
                    w_full = it[4]
                    if free0 >= w_full:
                        key = it[17]
                        if key is not None and key > best_key:
                            best_key = key
                            best_idx = idx
                            best_pos = 0
                            best_w = w_full
                            best_cap = it[5]
                    else:
                        est_b = it[1]
                        w = _min_width(it[2], est_b, free0)
                        cap_b = it[3][w]
                        if cap_b <= 0:
                            continue
                        fin = cap_b >= est_b
                        frac = 1.0 if fin else (cap_b / float(est_b))
                        g0 = 1.0 if fin else 0.85
                        sc = it[6] * (0.35 + 0.65 * frac) - prb_w * (w * inv_prb) + it[8] * g0
                        ct = it[10]
                        if ct > 0:
                            if min_ovr == "slack_retry":
                                sp0 = (1 if fin else 0) if it[16] else 0
                            elif min_ovr == "no_slot_lock":
                                sp0 = 0
                            else:
                                sp0 = 1 if fin else 0
                            key = (1, 1 if it[9] else 0, it[13], 1 if (it[15] and fin) else 0, it[12], sp0, sc + it[14])
                        else:
                            key = (0, 0, 0, 0, 0.0, 0, sc)
                        if key > best_key:
                            best_key = key
                            best_idx = idx
                            best_pos = 0
                            best_w = w
                            best_cap = cap_b

            if cnt1 < max_grants_slot and free1 > 0:
                for idx in range(n_elig):
                    if used_mask[idx]:
                        continue
                    it = items[idx]
                    d_act = it[11]
                    if d_act == 2:
                        continue
                    w_full = it[4]
                    if free1 >= w_full:
                        key = it[18]
                        if key is not None and key > best_key:
                            best_key = key
                            best_idx = idx
                            best_pos = 1
                            best_w = w_full
                            best_cap = it[5]
                    else:
                        est_b = it[1]
                        w = _min_width(it[2], est_b, free1)
                        cap_b = it[3][w]
                        if cap_b <= 0:
                            continue
                        fin = cap_b >= est_b
                        frac = 1.0 if fin else (cap_b / float(est_b))
                        is_lp1 = d_act == 1
                        needs_u0 = it[9]
                        g1 = (1.0 if is_lp1 else (0.0 if needs_u0 else u1_disc)) if fin else 1.0
                        sc = it[7] * (0.35 + 0.65 * frac) - prb_w * (w * inv_prb) + it[8] * g1
                        ct = it[10]
                        if ct > 0 and not needs_u0:
                            if min_ovr == "slack_retry":
                                sp1 = (1 if ((is_lp1 and fin) or (not fin)) else 0) if it[16] else 0
                            elif min_ovr == "no_slot_lock":
                                sp1 = 0
                            else:
                                sp1 = 1 if ((is_lp1 and fin) or (not fin)) else 0
                            key = (1, 0, it[13], 0, it[12], sp1, sc + it[14])
                        else:
                            key = (0, 0, 0, 0, 0.0, 0, sc)
                        if key > best_key:
                            best_key = key
                            best_idx = idx
                            best_pos = 1
                            best_w = w
                            best_cap = cap_b

            if best_idx < 0:
                break
            used_mask[best_idx] = True
            u_pick = items[best_idx][0]
            chosen_full.append((u_pick, best_pos, best_cap))
            if best_pos == 0:
                cnt0 += 1
                free0 -= best_w
            else:
                cnt1 += 1
                free1 -= best_w

        fe.post_select_commit(batch, cut_ns, chosen_full, fresh_flags, ledger, cfg)
        plan = order_slot_grants_general([u for u, p, _ in chosen_full if p == 0], 0, batch, ledger, channel, cfg) + order_slot_grants_general(
            [u for u, p, _ in chosen_full if p == 1], 1, batch, ledger, channel, cfg
        )
        self.calibrator.commit_observation(plan, ledger)
        return plan


# ---------------------------------------------------------------------------
# 3. [Item 4] Genuinely Independent External Baselines (ZERO `OARC-v5` Frontend / 18D Features)
# ---------------------------------------------------------------------------

class ExtRHCLP3StepPolicy:
    """Independent 3-Step (`15 ms` = `6` UL slots) Receding-Horizon LP-Relaxation + PRB-Rounding Baseline.

    Strictly decoupled from `OARC-v5`:
      - ZERO `CrossLayerCausalFrontendV45` (`OARC-LA`, `CausalTSCAI`);
      - ZERO `OARCv5DualAdaptiveCalibrator` / Freedman-Bernstein / `Lex-BBF` shield;
      - ZERO 18-dim handcrafted `extract_hlg_causal_features` or Virtual Queues (`vq_sla_debt`, `vq_starvation`).
    Uses ONLY raw 3GPP MAC/QoS observables:
      `(BSR_bytes, TTD_ms, CQI_MCS, HARQ_retx, empirical_ACK_EWMA, QoS_miss_budget_remaining)`.

    Solves the 6-slot (`s = 0..5` across batches `b, b+1, b+2`) continuous resource-allocation relaxation:
      max_{x_{u,s} >= 0} sum_{u, s} w_{u,s} * r_{u,s} * x_{u,s}
      s.t. sum_s r_{u,s} * x_{u,s} <= B_u                     (per-UE buffer demand cap)
           sum_u x_{u,s} <= P_slot                            (per-slot PRB budget)
           sum_u x_{u,s} / w_req_{u,s} <= G_slot              (per-slot DCI/grant budget)
    via exact per-UE fractional-knapsack dual coordinate updates, followed by feasible integer rounding
    for the current batch's two UL slots (`s = 0 -> U0`, `s = 1 -> U1`).
    """

    # Pure 3GPP radio-plus-bridge delivery offsets (ms from `cut_ns = +0.50 ms`) across 3 batches (`b, b+1, b+2`):
    # Independent of TSN TAS gate internals (`U0` +4.50ms, `U1` +5.00ms, `b+1` +9.50/+10.00ms, `b+2` +14.50/+15.00ms)
    _SLOT_READY_MS: Tuple[float, ...] = (4.50, 5.00, 9.50, 10.00, 14.50, 15.00)

    def __init__(
        self,
        params: Optional[dict] = None,
        name: str = "ext_rhc_lp_3step",
    ):
        p = params or {}
        self.name = name
        self.prot_weight = float(p.get("prot_weight", 20.0))
        self.deficit_gain = float(p.get("deficit_gain", 8.0))
        self.early_slot_decay = float(p.get("early_slot_decay", 0.85))
        self.future_cap_keep = float(p.get("future_cap_keep", 0.62))
        self.dual_iters = int(p.get("dual_iters", 18))
        self._n_ues: int = 0
        self._allowed_miss: List[int] = []
        self._ack_ewma: List[float] = []
        self._prev_done: List[int] = []
        self._prev_ret: List[int] = []

    def reset(self, cfg: CellConfig) -> None:
        n = cfg.num_ues
        self._n_ues = n
        self._allowed_miss = [
            max(1, episode_allowed_miss_budget(cfg.class_of_ue(u).sla_target_timely, cfg.class_of_ue(u).period_ns, cfg.episode_duration_ns))
            if (cfg.class_of_ue(u).is_periodic and cfg.class_of_ue(u).is_protected_sla) else 0
            for u in range(n)
        ]
        self._ack_ewma = [0.90] * n
        self._prev_done = [0] * n
        self._prev_ret = [0] * n

    def select_grants(
        self,
        batch: int,
        cut_ns: int,
        ledger: HeteroVQLedger,
        channel: InFCorrelatedChannel,
        cfg: CellConfig,
    ) -> List[GrantSpec]:
        if self._n_ues != cfg.num_ues:
            self.reset(cfg)
        if hasattr(channel, "flush_causal_olla"):
            channel.flush_causal_olla(cut_ns)

        # Update raw per-UE empirical ACK rate EWMA from public HARQ counters
        for u in range(cfg.num_ues):
            st = ledger.ues[u]
            done = st.issued - len(st.inflight)
            d_tb = done - self._prev_done[u]
            if d_tb > 0:
                d_nack = max(0, st.retry_pending_count - self._prev_ret[u])
                ack_obs = 1.0 - min(1.0, d_nack / float(d_tb))
                self._ack_ewma[u] = 0.85 * self._ack_ewma[u] + 0.15 * ack_obs
            self._prev_done[u] = done
            self._prev_ret[u] = st.retry_pending_count

        elig = ledger.eligible_ues(batch, set())
        if not elig:
            return []

        prbs_slot = float(cfg.channel.prbs_per_slot)
        g_slot = float(cfg.channel.max_grants_per_slot)
        rho = cfg.channel.temporal_rho
        min_m, max_m = cfg.channel.min_mcs, cfg.channel.max_mcs

        # Build per-UE 6-slot rate & priority tables from raw 3GPP observables ONLY
        n_e = len(elig)
        demands: List[float] = []
        r_mat: List[List[float]] = []       # expected bytes per PRB in slot s
        wreq_mat: List[List[float]] = []    # canonical PRB width in slot s
        u_val_mat: List[List[float]] = []   # objective value per byte w_{u,s}
        m_cur_map: Dict[int, int] = {}
        est_map: Dict[int, int] = {}

        for u in elig:
            st = ledger.ues[u]
            est_b, _ = st.estimate()
            est_map[u] = est_b
            demands.append(float(est_b))
            rem_ms = st.estimated_remaining_ns(cut_ns) / float(MS)
            m0 = channel.public_mcs(u, batch)
            m_cur_map[u] = m0
            m_bar = channel.public_mean_mcs(u)
            p_ack = max(0.35, self._ack_ewma[u])
            is_retx = 1.0 if st.retry_debt_bytes > 0 else 0.0

            if st.spec.is_periodic and st.spec.is_protected_sla:
                rem_bud = max(0.25, float(self._allowed_miss[u] - st.public_missed_periods))
                urg = self.prot_weight / max(1.0, rem_ms)
                base_w = urg * (1.0 + self.deficit_gain / (rem_bud * rem_bud)) * (1.0 + 0.45 * is_retx)
                decay = self.early_slot_decay
                deadline_slack_pad_ms = 0.0
            else:
                # Best-effort async_event has 15ms/20ms mixed deadlines (public ledger uses conservative 15ms)
                # and HOL clearing unblocks subsequent arrivals -> keep active down to -5.0ms nominal!
                age_ms = max(0.0, (cut_ns - st.since_ns) / float(MS)) if st.since_ns is not None else 5.0
                eff_rem = max(2.5, rem_ms + 5.0)
                base_w = (2.2 / eff_rem) * (1.0 + 0.04 * min(40.0, age_ms)) * (1.0 + 0.25 * is_retx)
                decay = 0.88
                deadline_slack_pad_ms = 5.5

            r_row = [0.0] * 6
            wq_row = [prbs_slot] * 6
            uv_row = [0.0] * 6
            for s in range(6):
                # Multi-grant periodic packets (`est_b > full_slot_TBS`) can start transmitting early fragments
                # as long as final completion fits, whereas single-slot periodic packets must finish before rem_ms
                cap_full_m0 = channel.width_table(m0)[cfg.channel.prbs_per_slot]
                is_multigrant = est_b > cap_full_m0
                if st.spec.is_periodic and (not is_multigrant) and (rem_ms + deadline_slack_pad_ms < self._SLOT_READY_MS[s]):
                    continue
                if st.spec.is_periodic and is_multigrant and rem_ms < 4.50:
                    continue
                if (not st.spec.is_periodic) and (rem_ms + deadline_slack_pad_ms < self._SLOT_READY_MS[0] and s >= 2):
                    continue
                b_off = s // 2
                if b_off == 0:
                    ms = m0
                else:
                    rk = rho ** b_off
                    ms = max(min_m, min(max_m, int(round(rk * m0 + (1.0 - rk) * m_bar))))
                w_req = max(1, channel.min_width_for_bytes(ms, est_b, cfg.channel.prbs_per_slot))
                cap_req = channel.width_table(ms)[w_req]
                if cap_req <= 0:
                    continue
                eff_b_per_prb = p_ack * (min(float(est_b), float(cap_req)) / float(w_req))
                r_row[s] = eff_b_per_prb
                wq_row[s] = float(w_req)
                # Prefer U0 over U1 for single-slot periodic URLLC packets to maximize HARQ retransmission headroom
                u0_headroom_boost = 1.18 if (st.spec.is_periodic and not is_multigrant and (s % 2 == 0)) else (
                    1.12 if (is_multigrant and (s % 2 == 1)) else 1.0
                )
                uv_row[s] = base_w * (decay ** s) * u0_headroom_boost
            r_mat.append(r_row)
            wreq_mat.append(wq_row)
            u_val_mat.append(uv_row)

        # Solve 6-slot continuous LP relaxation via projected dual subgradient with exact per-UE knapsack!
        # Future batches (s >= 2) discount available capacity by `future_cap_keep` to account for steady-state new arrivals.
        slot_prb_cap = [prbs_slot if s < 2 else (self.future_cap_keep * prbs_slot) for s in range(6)]
        slot_dci_cap = [g_slot if s < 2 else (self.future_cap_keep * g_slot) for s in range(6)]
        lam_prb = [0.0] * 6
        mu_dci = [0.0] * 6
        x_alloc = [[0.0] * 6 for _ in range(n_e)]

        for it in range(self.dual_iters):
            step_prb = 0.08 / math.sqrt(1.0 + 0.5 * it)
            step_dci = 0.45 / math.sqrt(1.0 + 0.5 * it)
            prb_use = [0.0] * 6
            dci_use = [0.0] * 6

            for i in range(n_e):
                rem_dem = demands[i]
                r_row = r_mat[i]
                wq_row = wreq_mat[i]
                uv_row = u_val_mat[i]
                x_row = x_alloc[i]
                cand_s: List[Tuple[float, int]] = []
                for s in range(6):
                    rs = r_row[s]
                    if rs <= 1e-9:
                        x_row[s] = 0.0
                        continue
                    cost_per_prb = lam_prb[s] + mu_dci[s] / wq_row[s]
                    net_per_byte = uv_row[s] - (cost_per_prb / rs)
                    x_row[s] = 0.0
                    if net_per_byte > 0.0:
                        cand_s.append((net_per_byte, s))
                if cand_s and rem_dem > 0.0:
                    cand_s.sort(reverse=True)
                    for _npb, s in cand_s:
                        if rem_dem <= 1e-6:
                            break
                        max_prb_s = wq_row[s]
                        prb_need = rem_dem / r_row[s]
                        xs = max_prb_s if prb_need >= max_prb_s else prb_need
                        x_row[s] = xs
                        rem_dem -= xs * r_row[s]
                        prb_use[s] += xs
                        dci_use[s] += xs / wq_row[s]

            for s in range(6):
                lam_prb[s] = max(0.0, lam_prb[s] + step_prb * (prb_use[s] - slot_prb_cap[s]) / prbs_slot)
                mu_dci[s] = max(0.0, mu_dci[s] + step_dci * (dci_use[s] - slot_dci_cap[s]) / max(1.0, g_slot))

        # Work-conserving LP-guided integer rounding on current batch (`s = 0 -> U0`, `s = 1 -> U1`)
        chosen_u0: List[int] = []
        chosen_u1: List[int] = []
        used: set[int] = set()
        free = [cfg.channel.prbs_per_slot, cfg.channel.prbs_per_slot]
        cnt = [0, 0]

        for _ in range(cfg.channel.max_grants_per_batch):
            best_score = 0.0
            best_pick: Optional[Tuple[int, int, int]] = None
            for pos in (0, 1):
                if cnt[pos] >= cfg.channel.max_grants_per_slot or free[pos] <= 0:
                    continue
                for i, u in enumerate(elig):
                    if u in used or u_val_mat[i][pos] <= 0.0 or r_mat[i][pos] <= 0.0:
                        continue
                    m_now = m_cur_map[u]
                    est_b = est_map[u]
                    w = channel.min_width_for_bytes(m_now, est_b, free[pos])
                    if w <= 0:
                        continue
                    cap_b = channel.width_table(m_now)[w]
                    if cap_b <= 0:
                        continue
                    frac_fit = min(1.0, cap_b / float(max(1, est_b)))
                    lp_frac_grant = x_alloc[i][pos] / max(1.0, wreq_mat[i][pos])
                    # LP primal allocation boosts priority, while positive fallback weight ensures work-conservation
                    sc = (1.0 + 2.5 * lp_frac_grant) * u_val_mat[i][pos] * (0.40 + 0.60 * frac_fit) * self._ack_ewma[u] / (
                        1.0 + 0.18 * (w / prbs_slot)
                    )
                    if sc > best_score:
                        best_score = sc
                        best_pick = (u, pos, w)
            if best_pick is None:
                break
            u_p, pos_p, w_p = best_pick
            used.add(u_p)
            cnt[pos_p] += 1
            free[pos_p] -= w_p
            if pos_p == 0:
                chosen_u0.append(u_p)
            else:
                chosen_u1.append(u_p)

        return order_slot_grants_general(chosen_u0, 0, batch, ledger, channel, cfg) + order_slot_grants_general(
            chosen_u1, 1, batch, ledger, channel, cfg
        )


# Raw 8-dim wireless state extractor & `8 -> 32 -> 16 -> 3` (`867`-param) independent Lag-PPO actor
EXT_RAW8_IN_DIM = 8
EXT_RAW8_H1 = 32
EXT_RAW8_H2 = 16
EXT_RAW8_OUT = 3
EXT_RAW8_PARAM_DIM = (
    EXT_RAW8_IN_DIM * EXT_RAW8_H1
    + EXT_RAW8_H1
    + EXT_RAW8_H1 * EXT_RAW8_H2
    + EXT_RAW8_H2
    + EXT_RAW8_H2 * EXT_RAW8_OUT
    + EXT_RAW8_OUT
)  # 256 + 32 + 512 + 16 + 48 + 3 = 867


def extract_raw8_wireless_state(
    u: int,
    batch: int,
    cut_ns: int,
    ledger: HeteroVQLedger,
    channel: InFCorrelatedChannel,
) -> List[float]:
    """Extract strictly raw 8-dim 3GPP MAC/PHY state for UE `u` — ZERO `OARC-v5` frontend,
    ZERO Virtual Queues (`vq_sla_debt`, `vq_starvation`), ZERO TSN gate/cliff engineered features!"""
    st = ledger.ues[u]
    est_b, _ = st.estimate()
    rem_ms = st.estimated_remaining_ns(cut_ns) / float(MS)
    m_now = channel.public_mcs(u, batch)
    is_plc = 1.0 if st.spec.name == "motion_plc" else 0.0
    is_vis = 1.0 if st.spec.name == "vision_sensor" else 0.0
    is_asy = 1.0 if st.spec.name == "async_event" else 0.0
    if st.spec.is_periodic and st.spec.is_protected_sla:
        tot_p = max(1, st.public_completed_periods)
        emp_miss = st.public_missed_periods / float(tot_p)
        tgt_miss = max(0.0, 1.0 - st.spec.sla_target_timely)
        miss_exc = max(-1.0, min(2.0, (emp_miss - tgt_miss) * 20.0))
    else:
        miss_exc = 0.0
    return [
        is_plc,
        is_vis,
        is_asy,
        min(2.0, est_b / 1000.0),
        max(-0.5, min(2.0, rem_ms / 20.0)),
        (m_now - 8.0) / 8.0,
        1.0 if st.retry_debt_bytes > 0 else 0.0,
        miss_exc,
    ]


def raw8_mlp_forward(theta: Sequence[float], x: Sequence[float]) -> Tuple[float, float, float]:
    """Forward pass of standalone `8 -> 32 -> 16 -> 3` tanh MLP (`867` params)."""
    _tanh = math.tanh
    off_b1 = EXT_RAW8_IN_DIM * EXT_RAW8_H1
    off_w2 = off_b1 + EXT_RAW8_H1
    off_b2 = off_w2 + EXT_RAW8_H1 * EXT_RAW8_H2
    off_w3 = off_b2 + EXT_RAW8_H2
    off_b3 = off_w3 + EXT_RAW8_H2 * EXT_RAW8_OUT

    h1 = [0.0] * EXT_RAW8_H1
    for i in range(EXT_RAW8_H1):
        base = i * EXT_RAW8_IN_DIM
        s = theta[off_b1 + i]
        for j in range(EXT_RAW8_IN_DIM):
            s += theta[base + j] * x[j]
        h1[i] = _tanh(s)

    h2 = [0.0] * EXT_RAW8_H2
    for k in range(EXT_RAW8_H2):
        base = off_w2 + k * EXT_RAW8_H1
        s = theta[off_b2 + k]
        for i in range(EXT_RAW8_H1):
            s += theta[base + i] * h1[i]
        h2[k] = _tanh(s)

    out = [0.0, 0.0, 0.0]
    for o in range(EXT_RAW8_OUT):
        base = off_w3 + o * EXT_RAW8_H2
        s = theta[off_b3 + o]
        for k in range(EXT_RAW8_H2):
            s += theta[base + k] * h2[k]
        out[o] = s
    return out[0], out[1], out[2]


def raw8_mlp_forward_and_backprop(
    theta: Sequence[float],
    x: Sequence[float],
    d_out: Tuple[float, float, float],
    grads: List[float],
) -> Tuple[float, float, float]:
    """Exact analytical backprop for `8 -> 32 -> 16 -> 3` tanh MLP (`867` params)."""
    _tanh = math.tanh
    off_b1 = EXT_RAW8_IN_DIM * EXT_RAW8_H1
    off_w2 = off_b1 + EXT_RAW8_H1
    off_b2 = off_w2 + EXT_RAW8_H1 * EXT_RAW8_H2
    off_w3 = off_b2 + EXT_RAW8_H2
    off_b3 = off_w3 + EXT_RAW8_H2 * EXT_RAW8_OUT

    h1 = [0.0] * EXT_RAW8_H1
    for i in range(EXT_RAW8_H1):
        base = i * EXT_RAW8_IN_DIM
        s = theta[off_b1 + i]
        for j in range(EXT_RAW8_IN_DIM):
            s += theta[base + j] * x[j]
        h1[i] = _tanh(s)

    h2 = [0.0] * EXT_RAW8_H2
    for k in range(EXT_RAW8_H2):
        base = off_w2 + k * EXT_RAW8_H1
        s = theta[off_b2 + k]
        for i in range(EXT_RAW8_H1):
            s += theta[base + i] * h1[i]
        h2[k] = _tanh(s)

    out = [0.0, 0.0, 0.0]
    dh2 = [0.0] * EXT_RAW8_H2
    for o in range(EXT_RAW8_OUT):
        base = off_w3 + o * EXT_RAW8_H2
        s = theta[off_b3 + o]
        go = d_out[o]
        grads[off_b3 + o] += go
        for k in range(EXT_RAW8_H2):
            s += theta[base + k] * h2[k]
            grads[base + k] += go * h2[k]
            dh2[k] += go * theta[base + k]
        out[o] = s

    dh1 = [0.0] * EXT_RAW8_H1
    for k in range(EXT_RAW8_H2):
        dz2 = dh2[k] * (1.0 - h2[k] * h2[k])
        if dz2 == 0.0:
            continue
        grads[off_b2 + k] += dz2
        base = off_w2 + k * EXT_RAW8_H1
        for i in range(EXT_RAW8_H1):
            grads[base + i] += dz2 * h1[i]
            dh1[i] += dz2 * theta[base + i]

    for i in range(EXT_RAW8_H1):
        dz1 = dh1[i] * (1.0 - h1[i] * h1[i])
        if dz1 == 0.0:
            continue
        grads[off_b1 + i] += dz1
        base = i * EXT_RAW8_IN_DIM
        for j in range(EXT_RAW8_IN_DIM):
            grads[base + j] += dz1 * x[j]

    return out[0], out[1], out[2]


class ExtRawStateLagPPOPolicy:
    """Deterministic deployment policy for `Ext_RawState_LagPPO` (`8 -> 32 -> 16 -> 3`, `867` params).

    Completely independent from `OARC-v5`:
      - ZERO `CrossLayerCausalFrontendV45` (`OARC-LA`, `CausalTSCAI`);
      - ZERO `Lex-BBF` / adaptive safety shield;
      - ZERO 18-dim TSN/VQ features (`extract_raw8_wireless_state` ONLY).
    """

    def __init__(self, theta: Sequence[float], name: str = "ext_rawstate8_lagppo"):
        if len(theta) != EXT_RAW8_PARAM_DIM:
            raise ValueError(f"Expected {EXT_RAW8_PARAM_DIM} params, got {len(theta)}")
        self.theta = tuple(float(v) for v in theta)
        self.name = name

    def reset(self, cfg: CellConfig) -> None:
        pass

    def select_grants(
        self,
        batch: int,
        cut_ns: int,
        ledger: HeteroVQLedger,
        channel: InFCorrelatedChannel,
        cfg: CellConfig,
    ) -> List[GrantSpec]:
        if hasattr(channel, "flush_causal_olla"):
            channel.flush_causal_olla(cut_ns)
        elig = ledger.eligible_ues(batch, set())
        if not elig:
            return []

        logits_map: Dict[int, Tuple[float, float, float]] = {}
        est_map: Dict[int, int] = {}
        mcs_map: Dict[int, int] = {}
        for u in elig:
            x8 = extract_raw8_wireless_state(u, batch, cut_ns, ledger, channel)
            logits_map[u] = raw8_mlp_forward(self.theta, x8)
            est_map[u] = ledger.ues[u].estimate()[0]
            mcs_map[u] = channel.public_mcs(u, batch)

        chosen_u0: List[int] = []
        chosen_u1: List[int] = []
        used: set[int] = set()
        free = [cfg.channel.prbs_per_slot, cfg.channel.prbs_per_slot]
        cnt = [0, 0]
        inv_prb = 1.0 / float(max(1, cfg.channel.prbs_per_slot))

        for _ in range(cfg.channel.max_grants_per_batch):
            best_sc = 0.0  # stop action logit = 0.0
            best_pick: Optional[Tuple[int, int, int]] = None
            for pos in (0, 1):
                if cnt[pos] >= cfg.channel.max_grants_per_slot or free[pos] <= 0:
                    continue
                for u in elig:
                    if u in used:
                        continue
                    est_b = est_map[u]
                    m_now = mcs_map[u]
                    w = channel.min_width_for_bytes(m_now, est_b, free[pos])
                    if w <= 0:
                        continue
                    cap_b = channel.width_table(m_now)[w]
                    if cap_b <= 0:
                        continue
                    l0, l1, ls = logits_map[u]
                    sc = ((l0 if pos == 0 else l1) - ls) - 0.05 * (w * inv_prb)
                    if sc > best_sc:
                        best_sc = sc
                        best_pick = (u, pos, w)
            if best_pick is None:
                break
            u_p, pos_p, w_p = best_pick
            used.add(u_p)
            cnt[pos_p] += 1
            free[pos_p] -= w_p
            if pos_p == 0:
                chosen_u0.append(u_p)
            else:
                chosen_u1.append(u_p)

        return order_slot_grants_general(chosen_u0, 0, batch, ledger, channel, cfg) + order_slot_grants_general(
            chosen_u1, 1, batch, ledger, channel, cfg
        )


# ---------------------------------------------------------------------------
# 4. [P1 Core Study] Independent Frequency-Selective EESM + LDPC CB-Segmented NR Channel
# ---------------------------------------------------------------------------

class IndepEESMFreqSelNRChannel(CausalSeparatedSINRChannel):
    """Genuinely Independent 3GPP NR Physical-Layer Realism Model for External Validation:
      1. `N_sb = 6` frequency-selective subbands across 51 PRBs (`[(0,9),(9,18),(18,26),(26,35),(35,43),(43,51)]`)
         with correlated 3-tap multipath frequency selectivity (`sigma_mp = 3.0 dB`) + temporal Gauss-Markov
         shadowing (`rho_sh = 0.92, sigma_sh = 3.2 dB`);
      2. Optional 2-neighbor-cell bursty subband Inter-Cell Interference (`enable_multicell_ici = True`);
      3. 4-bit quantized noisy wideband CQI (`sigma_cqi = 1.0 dB`, `1.5 dB` quantization steps) +
         strictly causal `fb_pub_ns < cut_ns` OLLA (`observed_cqi_mcs` read-only, zero cache poisoning);
      4. Modulation-specific EESM effective SINR compression across the exact subbands overlapped by each
         allocated grant (`beta_QPSK = 1.52`, `beta_16QAM = 4.35`, `beta_64QAM = 11.80`);
      5. `0.82`-efficiency Incremental Redundancy HARQ (`10 * log10(1 + 0.82 * (attempt - 1))` dB);
      6. 3GPP TS 38.212 LDPC Base Graph 2 code-block segmentation `C = ceil((8*TBS + 24) / 3840)` with
         Gaussian `0.5 * erfc(...)` CB-BLER, short-packet finite-blocklength dispersion penalty, and
         `TB-BLER = 1 - (1 - CB-BLER)^C`.
    """

    _SINR_THRESH_DB = NR_TS38214_URLLC_SINR_THRESH_DB
    _SUBBAND_SPANS: Tuple[Tuple[int, int], ...] = (
        (0, 9),
        (9, 18),
        (18, 26),
        (26, 35),
        (35, 43),
        (43, 51),
    )
    _EESM_BETA_BY_QM: Dict[int, float] = {2: 1.52, 4: 4.35, 6: 11.80}
    # Shift so `0.5 * erfc(z + _ERFC_SHIFT_10PCT) == 0.10` at 0 dB margin above 10%-BLER `_SINR_THRESH_DB`
    _ERFC_SHIFT_10PCT: float = 1.2815515655446004 / math.sqrt(2.0)

    # Exogenous nominal ~10% initial-BLER calibration offset determined strictly on `TRAIN [0..15]`
    # under standard CG OLLA (verified in unit tests; ZERO DEV/CERT episodes touched!).
    DEFAULT_EESM_CAL_OFFSET_DB: float = 0.25

    def __init__(
        self,
        split: str,
        episode_id: int,
        num_ues: int,
        total_batches: int,
        cfg: InFChannelConfig,
        sinr_offset_db: float = 0.0,
        eesm_cal_offset_db: float = DEFAULT_EESM_CAL_OFFSET_DB,
        target_bler: float = 0.10,
        olla_step_down_db: float = 0.45,
        olla_init_bias_db: float = 0.0,
        cqi_noise_std_db: float = 1.0,
        cqi_quant_step_db: float = 1.5,
        ir_harq_eff: float = 0.82,
        ldpc_sigma_db: float = 1.15,
        fixed_bler_override: Optional[float] = None,
        enable_multicell_ici: bool = False,
        ici_load_prob: float = 0.45,
        ici_penalty_db: float = 4.6,
    ):
        self.eesm_cal_offset_db = float(eesm_cal_offset_db)
        self.cqi_noise_std_db = float(cqi_noise_std_db)
        self.cqi_quant_step_db = float(cqi_quant_step_db)
        self.ir_harq_eff = float(ir_harq_eff)
        self.ldpc_sigma_db = float(ldpc_sigma_db)
        self.fixed_bler_override = None if fixed_bler_override is None else float(fixed_bler_override)
        self.enable_multicell_ici = bool(enable_multicell_ici)
        self.ici_load_prob = float(ici_load_prob)
        self.ici_penalty_db = float(ici_penalty_db)
        self.subband_sinr_db: List[List[Tuple[float, ...]]] = []
        self.cqi_obs_sinr_db: List[List[float]] = []
        self._slot_prb_cursor: Dict[Tuple[int, int], int] = {}
        self._active_tb_cap_bytes: Optional[int] = None
        super().__init__(
            split=split,
            episode_id=episode_id,
            num_ues=num_ues,
            total_batches=total_batches,
            cfg=cfg,
            sinr_offset_db=sinr_offset_db,
            alpha_slope=2.40,
            target_bler=target_bler,
            olla_step_down_db=olla_step_down_db,
            olla_init_bias_db=olla_init_bias_db,
            persistent_cqi_bias_db=0.0,
            crc_tag="crc_indep_eesm",
        )

    def _quantize_4bit_cqi_sinr(self, raw_sinr_db: float) -> float:
        if self.cqi_quant_step_db <= 0.0:
            return raw_sinr_db
        # 16-level (4-bit) uniform CQI SINR quantizer spanning [-6.0, +16.5] dB in 1.5 dB steps
        q_idx = max(0, min(15, int(round((raw_sinr_db - (-6.0)) / self.cqi_quant_step_db))))
        return -6.0 + q_idx * self.cqi_quant_step_db

    def _build_traces(self) -> None:
        rho_t = self.cfg.temporal_rho
        inno_t = math.sqrt(max(0.0, 1.0 - rho_t * rho_t))
        rho_sh = 0.92
        inno_sh = math.sqrt(max(0.0, 1.0 - rho_sh * rho_sh))
        # Normalization of 3-tap subband filter `0.72*z_k + 0.48*z_{k-1} + 0.50*z_{k+1}` -> sqrt(0.5184+0.2304+0.25)=0.9994
        mp_norm = 1.0 / math.sqrt(0.72 * 0.72 + 0.48 * 0.48 + 0.50 * 0.50)

        self.ue_distances_m = []
        self.ue_mean_sinr_db_list = []
        self.mcs_trace = []
        self.inst_sinr_trace = []
        self.subband_sinr_db = []
        self.cqi_obs_sinr_db = []

        # Optional 2-neighbor-cell bursty subband interference trace (shared across cell at batch b)
        ici_subband_db: List[Tuple[float, ...]] = []
        if self.enable_multicell_ici:
            for b in range(self.total_batches + 2):
                sb_pen = []
                for k in range(6):
                    hit1 = 1.0 if keyed_u01(self.ns_tag, self.episode_id, "ici_c1", b, k) < self.ici_load_prob else 0.0
                    hit2 = 1.0 if keyed_u01(self.ns_tag, self.episode_id, "ici_c2", b, k) < (0.65 * self.ici_load_prob) else 0.0
                    sb_pen.append(self.ici_penalty_db * (0.65 * hit1 + 0.45 * hit2))
                ici_subband_db.append(tuple(sb_pen))

        for ue in range(self.num_ues):
            u_d = keyed_u01(self.ns_tag, self.episode_id, "dist", ue)
            dist_m = 20.0 + 48.0 * u_d
            self.ue_distances_m.append(dist_m)
            pl_db = inf_dl_nlos_path_loss_db(dist_m, 4.0)
            pl_ref = inf_dl_nlos_path_loss_db(40.0, 4.0)
            mean_sinr_db = 9.5 - 0.55 * (pl_db - pl_ref) + self.sinr_offset_db + self.eesm_cal_offset_db
            self.ue_mean_sinr_db_list.append(mean_sinr_db)

            z_sh = keyed_normal(self.ns_tag, self.episode_id, "eesm_sh0", ue)
            z_sb = [keyed_normal(self.ns_tag, self.episode_id, "eesm_sb0", ue, k) for k in range(6)]
            # Cell-edge UEs experience stronger neighbor-cell coupling (`[0.55..1.25]`)
            edge_ici_scale = 0.55 + 0.70 * ((dist_m - 20.0) / 48.0)

            mcs_row: List[int] = []
            wide_row: List[float] = []
            sb_rows: List[Tuple[float, ...]] = []
            cqi_row: List[float] = []

            for b in range(self.total_batches + 2):
                corr_z = [
                    mp_norm * (0.72 * z_sb[k] + 0.48 * z_sb[(k - 1) % 6] + 0.50 * z_sb[(k + 1) % 6])
                    for k in range(6)
                ]
                sb_vals: List[float] = []
                for k in range(6):
                    ici_k = (edge_ici_scale * ici_subband_db[b][k]) if self.enable_multicell_ici else 0.0
                    g_uk = mean_sinr_db + 3.2 * z_sh + 3.0 * corr_z[k] - ici_k
                    sb_vals.append(g_uk)
                sb_tup = tuple(sb_vals)
                sb_rows.append(sb_tup)

                # Wideband reference EESM (`beta = 4.35`, 16QAM midrange) for wideband SRS/CQI measurement
                w_eff = self.eesm_effective_sinr_db(sb_tup, (9, 9, 8, 9, 8, 8), beta=4.35)
                wide_row.append(w_eff)
                mcs_row.append(self._sinr_to_mcs(w_eff))

                cqi_err = self.cqi_noise_std_db * keyed_normal(self.ns_tag, self.episode_id, "eesm_cqi_err", ue, b)
                cqi_row.append(self._quantize_4bit_cqi_sinr(w_eff + cqi_err))

                z_sh = rho_sh * z_sh + inno_sh * keyed_normal(self.ns_tag, self.episode_id, "eesm_sh_inno", ue, b)
                for k in range(6):
                    z_sb[k] = rho_t * z_sb[k] + inno_t * keyed_normal(self.ns_tag, self.episode_id, "eesm_sb_inno", ue, b, k)

            self.mcs_trace.append(mcs_row)
            self.inst_sinr_trace.append(wide_row)
            self.subband_sinr_db.append(sb_rows)
            self.cqi_obs_sinr_db.append(cqi_row)

    @staticmethod
    def eesm_effective_sinr_db(
        subband_sinr_db: Sequence[float],
        prb_weights: Sequence[int],
        beta: float,
    ) -> float:
        """Compute modulation-specific EESM effective SINR (dB) with overflow/underflow-safe log-sum-exp."""
        tot_w = sum(prb_weights)
        if tot_w <= 0:
            return subband_sinr_db[0]
        # exponents `a_k = -gamma_{lin, k} / beta <= 0`
        exps: List[Tuple[int, float]] = []
        max_a = -1e30
        for k, wk in enumerate(prb_weights):
            if wk <= 0:
                continue
            g_db = max(-20.0, min(40.0, subband_sinr_db[k]))
            g_lin = 10.0 ** (g_db * 0.1)
            ak = -g_lin / beta
            exps.append((wk, ak))
            if ak > max_a:
                max_a = ak
        acc = 0.0
        for wk, ak in exps:
            acc += wk * math.exp(max(-60.0, ak - max_a))
        log_mean = max_a + math.log(max(1e-30, acc / float(tot_w)))
        gamma_eff_lin = max(1e-3, -beta * log_mean)
        return 10.0 * math.log10(gamma_eff_lin)

    def _subband_prb_overlap(self, start_prb: int, width_prbs: int) -> Tuple[int, ...]:
        """Count PRBs in each of the 6 subbands covered by contiguous wrap-around allocation `[start_prb, +w)`."""
        total_prbs = self.cfg.prbs_per_slot
        w = max(1, min(total_prbs, int(width_prbs)))
        counts = [0, 0, 0, 0, 0, 0]
        s0 = start_prb % total_prbs
        end = s0 + w
        segs = ((s0, end),) if end <= total_prbs else ((s0, total_prbs), (0, end - total_prbs))
        for a, b in segs:
            for k, (lo, hi) in enumerate(self._SUBBAND_SPANS):
                ov = min(b, hi) - max(a, lo)
                if ov > 0:
                    counts[k] += ov
        return tuple(counts)

    def observed_cqi_mcs(self, ue: int, batch: int) -> int:
        self._ensure_flushed_for_batch(batch)
        prev_b = max(0, min(batch - 1, len(self.cqi_obs_sinr_db[ue]) - 1))
        base_est = self.cqi_obs_sinr_db[ue][prev_b] + self.delta_olla[ue]
        return self._sinr_to_mcs(base_est)

    def public_mcs(self, ue: int, batch: int) -> int:
        self._ensure_flushed_for_batch(batch)
        key = (ue, batch)
        cached = self._scheduled_mcs.get(key)
        if cached is not None:
            return cached
        prev_b = max(0, min(batch - 1, len(self.cqi_obs_sinr_db[ue]) - 1))
        base_est = self.cqi_obs_sinr_db[ue][prev_b] + self.delta_olla[ue]
        m_base = self._sinr_to_mcs(base_est)
        off = self._la_risk_offset_db[ue]
        if off < -1e-9:
            m_safe = self._sinr_to_mcs(base_est + off)
            m = max(min(m_base, self._la_mcs_floor[ue]), m_safe)
        else:
            m = m_base
        self._scheduled_mcs[key] = m
        self.sum_pub_mcs += m
        self.cnt_pub_mcs += 1
        return m

    def notify_active_tb_cap(self, cap_bytes: int) -> None:
        self._active_tb_cap_bytes = int(cap_bytes)

    def tb_bler_eesm_cb(
        self,
        ue: int,
        batch: int,
        pos: int,
        attempt: int,
        pub_m: int,
        width_prbs: int,
        tbs_bytes: int,
        start_prb: int,
    ) -> float:
        """Compute exact EESM + LDPC BG2 code-block-segmented TB BLER."""
        if self.fixed_bler_override is not None and attempt <= 1:
            return self.fixed_bler_override
        b_idx = min(batch, len(self.subband_sinr_db[ue]) - 1)
        qm, r_code = MCS_TABLE_1[min(pub_m, len(MCS_TABLE_1) - 1)]
        beta = self._EESM_BETA_BY_QM.get(qm, 4.35)
        ov_weights = self._subband_prb_overlap(start_prb, width_prbs)
        gamma_eff_db = self.eesm_effective_sinr_db(self.subband_sinr_db[ue][b_idx], ov_weights, beta=beta)
        ir_gain_db = 10.0 * math.log10(1.0 + self.ir_harq_eff * max(0, int(attempt) - 1))

        # 3GPP TS 38.212 LDPC BG2 max code-block size K_cb = 3840 bits
        tbs_bits = max(64, int(tbs_bytes) * 8 + 24)
        n_cb = max(1, (tbs_bits + 3839) // 3840)
        cb_info_bits = tbs_bits / float(n_cb)
        coded_cb_bits = cb_info_bits / max(0.08, r_code / 1024.0)
        fbl_pen_db = 0.45 * math.sqrt(256.0 / max(256.0, coded_cb_bits))

        req_db = self._SINR_THRESH_DB[min(pub_m, len(self._SINR_THRESH_DB) - 1)] + fbl_pen_db
        z = ((gamma_eff_db + ir_gain_db) - req_db) / (math.sqrt(2.0) * self.ldpc_sigma_db) + self._ERFC_SHIFT_10PCT
        p_cb = 0.5 * math.erfc(max(-8.0, min(8.0, z)))
        if n_cb == 1:
            tb_bler = p_cb
        else:
            tb_bler = 1.0 - ((1.0 - p_cb) ** n_cb)
        if self.fixed_bler_override is not None and attempt > 1:
            # Under exogenous BLER20 stress, preserve realistic HARQ combining gain on retransmissions
            return min(self.fixed_bler_override, tb_bler)
        return max(1e-6, min(0.999999, tb_bler))

    def decode_succeeds(
        self,
        ue: int,
        batch: int,
        pos: int,
        attempt: int,
        width_prbs: Optional[int] = None,
        tbs_bytes: Optional[int] = None,
    ) -> bool:
        m_cqi = self.observed_cqi_mcs(ue, batch)
        pub_m = self.public_mcs(ue, batch)
        if attempt <= 1:
            self.la_total_grants += 1
            if pub_m < m_cqi:
                self.la_changed_grants += 1
                self.la_mcs_delta_sum += (m_cqi - pub_m)

        cap_b = tbs_bytes if tbs_bytes is not None else self._active_tb_cap_bytes
        self._active_tb_cap_bytes = None
        if width_prbs is not None:
            w = max(1, min(self.cfg.prbs_per_slot, int(width_prbs)))
            if cap_b is None:
                cap_b = max(32, self.width_table(pub_m)[w])
        elif cap_b is not None:
            w = max(1, self.min_width_for_bytes(pub_m, int(cap_b), self.cfg.prbs_per_slot))
        else:
            w = 17
            cap_b = max(32, self.width_table(pub_m)[w])

        slot_key = (int(batch), int(pos))
        if slot_key not in self._slot_prb_cursor:
            self._slot_prb_cursor[slot_key] = (int(batch) * 17 + int(pos) * 23) % self.cfg.prbs_per_slot
        start_prb = self._slot_prb_cursor[slot_key]
        self._slot_prb_cursor[slot_key] = (start_prb + w) % self.cfg.prbs_per_slot

        bler = self.tb_bler_eesm_cb(ue, batch, pos, attempt, pub_m, w, int(cap_b), start_prb)
        ok = keyed_u01(self.ns_tag, self.episode_id, self.crc_tag, batch, pos, ue, attempt) >= bler
        if attempt <= 1:
            self.init_tx_count += 1
            self.sum_init_bler += bler
            if not ok:
                self.init_nack_count += 1
            fb_pub_ns = batch * PERIOD_NS + SLOT_OFFSETS_NS[pos] + SLOT_NS + self.cfg.feedback_delay_ns
            la_active = self._la_risk_offset_db[ue] < -1e-9
            self._pending_olla.append((fb_pub_ns, ue, ok, la_active, batch, pos))
        return ok


def make_indep_eesm_cfg_and_channel(
    regime: str,
    split: str,
    ep_id: int,
    episode_duration_ns: int = 5_000 * MS,
) -> Tuple[CellConfig, IndepEESMFreqSelNRChannel]:
    """Construct `(CellConfig, IndepEESMFreqSelNRChannel)` for all 7 pre-registered EESM external-validation regimes."""
    from dataclasses import replace as dc_replace
    from r20_6g_tsn.std_rl.oarc_v45_crosslayer import make_congested_scaled_cell_config

    if regime in ("eesm_nom", "eesm_nom_raw"):
        cfg = make_v4_cell_config(episode_duration_ns=episode_duration_ns)
        cfg = dc_replace(cfg, channel=dc_replace(cfg.channel, min_mcs=0))
        ch = IndepEESMFreqSelNRChannel(split, ep_id, cfg.num_ues, cfg.total_batches, cfg.channel)
        return cfg, ch
    if regime == "eesm_olla_shock":
        cfg = make_v4_cell_config(episode_duration_ns=episode_duration_ns)
        cfg = dc_replace(cfg, channel=dc_replace(cfg.channel, min_mcs=0))
        ch = IndepEESMFreqSelNRChannel(
            split, ep_id, cfg.num_ues, cfg.total_batches, cfg.channel,
            sinr_offset_db=-1.0, olla_step_down_db=0.18, olla_init_bias_db=2.5,
        )
        return cfg, ch
    if regime == "eesm_bler20":
        cfg = make_v4_cell_config(episode_duration_ns=episode_duration_ns)
        cfg = dc_replace(cfg, channel=dc_replace(cfg.channel, min_mcs=0))
        # Severe industrial blockage (-3.0 dB) + 20% target-BLER OLLA operating point (~20% realized initial BLER)
        ch = IndepEESMFreqSelNRChannel(
            split, ep_id, cfg.num_ues, cfg.total_batches, cfg.channel,
            sinr_offset_db=-3.0, target_bler=0.20, olla_step_down_db=0.35, olla_init_bias_db=1.2,
        )
        return cfg, ch
    if regime == "eesm_m5_nom":
        cfg = make_v4_cell_config(episode_duration_ns=episode_duration_ns)
        cfg = dc_replace(cfg, channel=dc_replace(cfg.channel, min_mcs=5))
        ch = IndepEESMFreqSelNRChannel(split, ep_id, cfg.num_ues, cfg.total_batches, cfg.channel)
        return cfg, ch
    if regime in ("eesm_pdcch_3dci", "eesm_pdcch_4dci"):
        cfg = make_v4_cell_config(episode_duration_ns=episode_duration_ns)
        # Tightened 3-DCI batch cap (`max_grants_per_batch = 3` vs nominal `4`) under high-AL PDCCH CCE contention
        cfg = dc_replace(cfg, channel=dc_replace(cfg.channel, min_mcs=0, max_grants_per_batch=3, max_grants_per_slot=2))
        ch = IndepEESMFreqSelNRChannel(split, ep_id, cfg.num_ues, cfg.total_batches, cfg.channel)
        return cfg, ch
    if regime == "eesm_congested_32ue":
        cfg = make_congested_scaled_cell_config("congested_32ue", episode_duration_ns=episode_duration_ns)
        cfg = dc_replace(cfg, channel=dc_replace(cfg.channel, min_mcs=0))
        ch = IndepEESMFreqSelNRChannel(split, ep_id, cfg.num_ues, cfg.total_batches, cfg.channel)
        return cfg, ch
    if regime == "eesm_multicell_ici":
        cfg = make_v4_cell_config(episode_duration_ns=episode_duration_ns)
        cfg = dc_replace(cfg, channel=dc_replace(cfg.channel, min_mcs=0))
        ch = IndepEESMFreqSelNRChannel(
            split, ep_id, cfg.num_ues, cfg.total_batches, cfg.channel,
            enable_multicell_ici=True, ici_load_prob=0.45, ici_penalty_db=4.6,
        )
        return cfg, ch
    raise ValueError(f"Unknown independent EESM regime: {regime!r}")


def run_episode_indep_eesm(
    split: str,
    ep_id: int,
    cfg: CellConfig,
    policy,
    seed_cfg: SeedSplitConfig,
    channel: IndepEESMFreqSelNRChannel,
    allow_cert: bool = False,
):
    """Run an episode on `IndepEESMFreqSelNRChannel` forwarding exact committed `cap_b` (TBS bytes)
    from `_PrivateUEBuffer.build_tb` into `channel.notify_active_tb_cap` without editing `env.py`."""
    if allow_cert:
        raise RuntimeError("Independent EESM validation MUST NEVER touch CERT (`allow_cert=False` enforced)!")
    buf_cls = env_mod._PrivateUEBuffer
    orig_build = buf_cls.build_tb

    def _wrapped_build(self_b, slot_start_ns: int, capacity_bytes: int):
        attempt, segs, used_b, b_idx = orig_build(self_b, slot_start_ns, capacity_bytes)
        if used_b > 0:
            channel.notify_active_tb_cap(capacity_bytes)
        return attempt, segs, used_b, b_idx

    buf_cls.build_tb = _wrapped_build  # type: ignore[method-assign]
    try:
        return run_episode(
            split, ep_id, cfg, policy, seed_cfg, False,
            custom_channel=channel,
        )
    finally:
        buf_cls.build_tb = orig_build  # type: ignore[method-assign]
