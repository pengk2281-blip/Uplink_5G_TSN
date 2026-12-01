"""v5.1 Unified Cross-Layer Safe-RL Runtime (`OARC-v4`): Multi-Batch Mean-Capacity Feasibility,
Zero-False-Trigger 3-State Causal TSCAI Phase-Drift Tracking, Pure-Dynamic OLLA-Consistent Link
Adaptation (`OARC-LA`), Minimal-Intervention `Lex-BBF` (`SlackRetry`), and Equal-Frontend Wrappers
(`NoVQ`, `LinearIdx`, `HybridSlack`, `VQ-DPP`, `M-LWDF`).

ZERO modifications to ANY of the `96/96` frozen SHA-256 locked files (`83` prior + `13` P2 CERT14).
All runtime signals are 100% strictly causal (`pub_ns < cut_ns`) and shared symmetrically across
all neural policies, component ablations, and rule baselines.
"""
from __future__ import annotations

from dataclasses import replace
import math
from typing import Dict, List, Optional, Sequence, Tuple

from r20_6g_tsn.hetero_vq.config import CellConfig, MS, PERIOD_NS, US, make_v4_cell_config
from r20_6g_tsn.hetero_vq.env import GrantSpec
from r20_6g_tsn.hetero_vq.hlg_lex_cbf_v4 import lex_cbf_tier_for_budget
from r20_6g_tsn.hetero_vq.hlg_vq_rl import extract_hlg_causal_features
from r20_6g_tsn.hetero_vq.oarc_v3_clean_v4 import ExactFreedmanCausalCalibrator, OARCv3CleanPolicy, OARCv3Config
from r20_6g_tsn.hetero_vq.physics import AppMessage, InFCorrelatedChannel, generate_workload, keyed_u01
from r20_6g_tsn.hetero_vq.sci_extensions_v4 import order_slot_grants_general
from r20_6g_tsn.hetero_vq.stage_c7_hardening_v4 import C7_OARC_DYNV_R5_CFG
from r20_6g_tsn.hetero_vq.stage_e3_7_v4 import E3_7_U1_DISCOUNT
from r20_6g_tsn.hetero_vq.vq_ledger import HeteroVQLedger
from r20_6g_tsn.std_rl.p1_3_4_credibility_and_generalization import SINRMarginBLERChannel
from r20_6g_tsn.std_rl.p1_linear_and_hybrid import (
    HybridCGSlackAwareTunedEDFPolicy,
    LinearIndexOARCPolicy,
    _count_next_tscai_generic,
    _score_async_gate_edf,
    linear_actor_forward_ue,
)


# ---------------------------------------------------------------------------
# 1. Multi-Batch Mean-Capacity Periodic Feasibility Estimator (`FixMB`)
# ---------------------------------------------------------------------------

def multibatch_mean_capacity_feasibility(
    u: int,
    batch: int,
    cut_ns: int,
    ledger: HeteroVQLedger,
    channel: InFCorrelatedChannel,
    cfg: CellConfig,
) -> Tuple[bool, bool]:
    """Return `(uncompletable, needs_u0)` via a strictly causal multi-batch mean-capacity heuristic.

    Uses Gauss-Markov mean-reverting MCS forecasts and full-PRB per-batch slot capacities across
    all remaining batches before the periodic deadline (NOT an exact joint multi-UE/PRB/DCI/TSN
    reachability solver). Fixes legacy `rem_after > 2 * cap_next` truncation in
    `causal_periodic_feasibility()`, which prematurely abandoned 30 ms (`6`-batch) `PVI` frames
    whenever `MCS <= 5`.
    """
    st = ledger.ues[u]
    est_b, _ = st.estimate()
    if est_b <= 0:
        return True, False
    m_now = channel.public_mcs(u, batch)
    cap_full = channel.width_table(m_now)[cfg.channel.prbs_per_slot]
    rem_ms = st.estimated_remaining_ns(cut_ns) / float(MS)
    if cap_full <= 0:
        return True, False
    if cap_full >= est_b:
        uncomp_u0 = st.spec.is_periodic and rem_ms < 4.30
        needs_u0 = st.spec.is_periodic and (4.30 <= rem_ms < 9.30)
        return uncomp_u0, needs_u0
    if not st.spec.is_periodic:
        return False, False
    k_future = max(0, int(math.floor((rem_ms - 4.30) / 5.0)))
    if k_future <= 0:
        return True, False
    rho = cfg.channel.temporal_rho
    m_bar = channel.public_mean_mcs(u)
    rem_after = est_b - cap_full
    cap_future_sum = 0
    for k in range(1, k_future + 1):
        mk = max(
            cfg.channel.min_mcs,
            min(cfg.channel.max_mcs, int(round((rho ** k) * m_now + (1.0 - rho ** k) * m_bar))),
        )
        cap_future_sum += channel.width_table(mk)[cfg.channel.prbs_per_slot]
    return (rem_after > cap_future_sum), False


# Backward-compatible alias for legacy v5 callers/tests
exact_multibatch_periodic_feasibility = multibatch_mean_capacity_feasibility


# ---------------------------------------------------------------------------
# 2. Continuous SINR-BLER Channels: OLLA-Consistent Cross-Layer Hook & Fair 3% URLLC-OLLA
# ---------------------------------------------------------------------------

class OARCCoupledSINRChannel(SINRMarginBLERChannel):
    """Continuous SINR-margin logistic BLER + Chase + closed-loop OLLA channel exposing a standard
    3GPP gNB MAC-PHY conservative link-margin hook (`offset_db <= 0`, `m_safe <= m_base`).

    OLLA consistency: when a conservative risk backoff (`offset_db < 0`) is active on a TB and
    that TB ACKs, the base OLLA bias `delta_olla[ue]` is frozen (not stepped upward) so risk
    backoff never fights or corrupts base OLLA convergence.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._la_risk_offset_db: List[float] = [0.0] * self.num_ues
        self._la_mcs_floor: List[int] = [self.cfg.min_mcs] * self.num_ues

    def set_la_risk_offset(self, ue: int, offset_db: float, mcs_floor: int = 0) -> None:
        self._la_risk_offset_db[ue] = min(0.0, float(offset_db))
        self._la_mcs_floor[ue] = max(self.cfg.min_mcs, int(mcs_floor))

    def public_mcs(self, ue: int, batch: int) -> int:
        key = (ue, batch)
        cached = self._scheduled_mcs.get(key)
        if cached is not None:
            return cached
        prev_b = max(0, min(batch - 1, len(self.inst_sinr_trace[ue]) - 1))
        base_est = self.inst_sinr_trace[ue][prev_b] + self.delta_olla[ue] + self.persistent_cqi_bias_db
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

    def decode_succeeds(self, ue: int, batch: int, pos: int, attempt: int) -> bool:
        pub_m = self.public_mcs(ue, batch)
        b_idx = min(batch, len(self.inst_sinr_trace[ue]) - 1)
        inst_sinr = self.inst_sinr_trace[ue][b_idx]
        chase_gain_db = 3.0103 * math.log2(max(1, int(attempt)))
        margin_db = (inst_sinr + chase_gain_db) - self._SINR_THRESH_DB[pub_m]
        bler = self.bler_for_margin(margin_db)
        ok = keyed_u01(self.ns_tag, self.episode_id, "crc", batch, pos, ue, attempt) >= bler
        if attempt <= 1:
            self.init_tx_count += 1
            self.sum_init_bler += bler
            if ok:
                if self._la_risk_offset_db[ue] >= -1e-9:
                    self.delta_olla[ue] = min(self.olla_bias_ceil_db, self.delta_olla[ue] + self.olla_step_up_db)
            else:
                self.init_nack_count += 1
                self.delta_olla[ue] = max(self.olla_bias_floor_db, self.delta_olla[ue] - self.olla_step_down_db)
        return ok


class ClassAwareURLLCOLLAChannel(SINRMarginBLERChannel):
    """Fair standard 3GPP industrial URLLC/TSN baseline channel with class-differentiated OLLA
    (`target_bler = 0.03` for protected `CPT/PVI` UEs, `0.10` for best-effort `AET` UEs)."""

    def __init__(self, *args, prot_target_bler: float = 0.03, prot_ue_ids: Sequence[int] = (0, 1, 2, 3, 4, 5, 6, 7), **kwargs):
        self.prot_target_bler = float(prot_target_bler)
        self.prot_ue_set = set(prot_ue_ids)
        super().__init__(*args, **kwargs)
        self.prot_step_up_db = self.olla_step_down_db * (self.prot_target_bler / max(1e-6, 1.0 - self.prot_target_bler))

    def decode_succeeds(self, ue: int, batch: int, pos: int, attempt: int) -> bool:
        pub_m = self.public_mcs(ue, batch)
        b_idx = min(batch, len(self.inst_sinr_trace[ue]) - 1)
        inst_sinr = self.inst_sinr_trace[ue][b_idx]
        chase_gain_db = 3.0103 * math.log2(max(1, int(attempt)))
        margin_db = (inst_sinr + chase_gain_db) - self._SINR_THRESH_DB[pub_m]
        bler = self.bler_for_margin(margin_db)
        ok = keyed_u01(self.ns_tag, self.episode_id, "crc", batch, pos, ue, attempt) >= bler
        if attempt <= 1:
            self.init_tx_count += 1
            self.sum_init_bler += bler
            if ok:
                su = self.prot_step_up_db if ue in self.prot_ue_set else self.olla_step_up_db
                self.delta_olla[ue] = min(self.olla_bias_ceil_db, self.delta_olla[ue] + su)
            else:
                self.init_nack_count += 1
                self.delta_olla[ue] = max(self.olla_bias_floor_db, self.delta_olla[ue] - self.olla_step_down_db)
        return ok


def make_v5_phy_cfg(min_mcs: int = 0, episode_duration_ns: int = 5_000 * MS) -> CellConfig:
    base = make_v4_cell_config(episode_duration_ns=episode_duration_ns)
    return replace(base, channel=replace(base.channel, min_mcs=int(min_mcs)))


def make_v5_phy_channel(mode: str, split: str, ep: int, cfg: CellConfig, urllc_olla: bool = False) -> SINRMarginBLERChannel:
    cls = ClassAwareURLLCOLLAChannel if urllc_olla else OARCCoupledSINRChannel
    if mode == "phy_sinr_bler_nominal":
        return cls(
            split=split, episode_id=ep, num_ues=cfg.num_ues, total_batches=cfg.total_batches,
            cfg=cfg.channel, sinr_offset_db=0.0, alpha_slope=1.6, target_bler=0.10,
            olla_step_down_db=0.50, olla_init_bias_db=-1.0, persistent_cqi_bias_db=0.0,
        )
    if mode == "phy_sinr_bler_olla_shock":
        return cls(
            split=split, episode_id=ep, num_ues=cfg.num_ues, total_batches=cfg.total_batches,
            cfg=cfg.channel, sinr_offset_db=-1.0, alpha_slope=1.6, target_bler=0.10,
            olla_step_down_db=0.18, olla_init_bias_db=2.5, persistent_cqi_bias_db=0.0,
        )
    raise ValueError(f"unknown phy mode={mode!r}")


# ---------------------------------------------------------------------------
# 3. Shared Strictly-Causal Cross-Layer Helper (TSCAI Drift Tracker + Pure-Dynamic OARC-LA)
# ---------------------------------------------------------------------------

class CrossLayerCausalFrontend:
    """Shared strictly causal (`pub_ns < cut_ns`) MAC-PHY frontend used symmetrically across
    `OARCv4CrossLayerPolicy`, `LinearIndexOARCv4Policy`, and `HybridCGSlackOARCv4Policy`.

    Components:
      1. Zero-false-trigger 2-stage TSCAI BAT drift detector (`empty U0 ACK` + intra-period delayed `SR`);
      2. Pure-dynamic OLLA-consistent `OARC-LA` (`base_off = 0.0`, driven strictly by cell `excess_bler`,
         per-UE causal NACK EWMA excess, and Lyapunov VQ debt `Q_buf`, with `PVI` TBS floor `MCS >= 3`).
    """

    def __init__(
        self,
        enable_tscai_track: bool = True,
        enable_pure_dyn_la: bool = True,
        la_gain_scale: float = 1.0,
        pvi_mcs_floor: int = 3,
        tscai_reprobe_cycles: int = 20,
    ):
        self.enable_tscai_track = bool(enable_tscai_track)
        self.enable_pure_dyn_la = bool(enable_pure_dyn_la)
        self.la_gain_scale = float(la_gain_scale)
        self.pvi_mcs_floor = int(pvi_mcs_floor)
        self.tscai_reprobe_cycles = max(1, int(tscai_reprobe_cycles))
        self.n_ues: int = 0
        # 3-state strictly causal TSCAI BAT phase-shift tracker (`pub_ns < cut_ns`):
        #   0: nominal `b U0 (+4.0 ms)`
        #   1: shifted `b U1 (+4.5 ms)` (catches drift in `[+4.0, +4.5) ms`)
        #   2: shifted `b+1 U0 (+9.0 ms)` (skips empty batch `b` when drift pushes past `U1 = +4.5 ms`!)
        self.drift_state: List[int] = []
        self._probe_batch: List[int] = []
        self._probe_pos: List[int] = []
        self._probe_cycle: List[int] = []
        self._probe_cap: List[int] = []
        self._empty_cand_ns: List[int] = []
        self._empty_cand_pos: List[int] = []
        self._prev_bsr_pub: List[int] = []
        self._prev_retry_cnt: List[int] = []
        self._shifted_cycles: List[int] = []
        self.ue_nack_ewma: List[float] = []
        self._prev_done: List[int] = []
        self._prev_ret: List[int] = []
        self._retx_prev: List[int] = []
        self.drift_triggers: int = 0
        self.la_active_grants: int = 0

    def reset(self, cfg: CellConfig) -> None:
        n = cfg.num_ues
        self.n_ues = n
        self.drift_state = [0] * n
        self._probe_batch = [-99] * n
        self._probe_pos = [-1] * n
        self._probe_cycle = [-1] * n
        self._probe_cap = [0] * n
        self._empty_cand_ns = [-1] * n
        self._empty_cand_pos = [-1] * n
        self._prev_bsr_pub = [-1] * n
        self._prev_retry_cnt = [0] * n
        self._shifted_cycles = [0] * n
        self.ue_nack_ewma = [0.10] * n
        self._prev_done = [0] * n
        self._prev_ret = [0] * n
        self._retx_prev = [0] * n
        self.drift_triggers = 0
        self.la_active_grants = 0

    def pre_select_update(
        self,
        batch: int,
        cut_ns: int,
        ledger: HeteroVQLedger,
        channel: InFCorrelatedChannel,
        cfg: CellConfig,
        q_rc: Sequence[float],
        excess_bler: float,
    ) -> None:
        if self.n_ues != cfg.num_ues:
            self.reset(cfg)
        is_la_ch = self.enable_pure_dyn_la and isinstance(channel, OARCCoupledSINRChannel)

        for u in range(cfg.num_ues):
            st = ledger.ues[u]
            # 1. Per-UE causal HARQ NACK EWMA
            cur_done = st.issued - len(st.inflight)
            d_tb = max(0, cur_done - self._prev_done[u])
            exp_ret = max(0, self._prev_ret[u] - self._retx_prev[u])
            d_nack = min(d_tb, max(0, st.retry_pending_count - exp_ret))
            if d_tb > 0:
                a = 1.0 - (0.88 ** d_tb)
                self.ue_nack_ewma[u] = (1.0 - a) * self.ue_nack_ewma[u] + a * (d_nack / float(d_tb))

            # 2. Pure-dynamic OLLA-consistent OARC-LA (base_off = 0.0!)
            if is_la_ch:
                if st.spec.is_periodic and st.spec.is_protected_sla:
                    is_cpt = st.nominal_deadline_ns <= 20 * MS
                    u_exc = max(0.0, self.ue_nack_ewma[u] - 0.10)
                    q_u = float(q_rc[u]) if u < len(q_rc) else 0.0
                    dyn_off = self.la_gain_scale * (-24.0 * excess_bler - 20.0 * u_exc - 2.0 * min(2.0, q_u))
                    tot_off = max(-5.0, dyn_off) if dyn_off < -0.25 else 0.0
                    if tot_off < -1e-9:
                        self.la_active_grants += 1
                    channel.set_la_risk_offset(u, tot_off, 0 if is_cpt else self.pvi_mcs_floor)
                else:
                    channel.set_la_risk_offset(u, 0.0, cfg.channel.min_mcs)

            if not (st.spec.is_periodic and st.spec.is_protected_sla):
                continue

            # 3. Zero-false-trigger 3-state causal TSCAI phase-drift FSM (`0: U0 -> 1: U1 -> 2: b+1 U0`)
            if self.enable_tscai_track:
                # Stage 1: Detect empty proactive grant ACK (w/o NACK, w/o NW-TT egress, upper_bytes==0)
                # Note exact causal feedback timing (`pub_ns < cut_ns`):
                #   - U0 (+4.0ms) feedback pub = +5.0ms < cut_{b+1} (+5.5ms) -> settles at `probe_batch + 1`
                #   - U1 (+4.5ms) feedback pub = +5.5ms == cut_{b+1} (+5.5ms) -> settles at `probe_batch + 2`!
                exp_settle_b = self._probe_batch[u] + (1 if self._probe_pos[u] == 0 else 2)
                if self._probe_batch[u] >= 0 and batch == exp_settle_b:
                    got_ack = st.bsr_public_ns > self._prev_bsr_pub[u]
                    got_nack = st.retry_pending_count > self._prev_retry_cnt[u]
                    k_cyc = self._probe_cycle[u]
                    p_pos = self._probe_pos[u]
                    if got_ack and not got_nack:
                        fits_one = self._probe_cap[u] >= st.nominal_msg_ip_bytes
                        if p_pos == 0:
                            if fits_one:
                                cand_empty = (k_cyc >= 0) and (k_cyc not in st.timely_cycles_nwtt) and (st.upper_bytes == 0)
                            else:
                                cand_empty = (st.upper_bytes == 0) and (st.acked_bytes_since_empty == 0)
                        else:
                            cand_empty = (st.upper_bytes == 0) and (st.acked_bytes_since_empty == 0)
                        if cand_empty:
                            self._empty_cand_ns[u] = st.bsr_sample_ns
                            self._empty_cand_pos[u] = p_pos
                        else:
                            self._empty_cand_ns[u] = -1
                            if p_pos == 0:
                                self.drift_state[u] = 0
                                self._shifted_cycles[u] = 0

                # Stage 2: Confirming intra-period delayed PUCCH SR (`0 < dt_sr <= 12 ms`)!
                if self._empty_cand_ns[u] >= 0:
                    dt_sr = st.sr_sample_ns - self._empty_cand_ns[u]
                    if 0 < dt_sr <= 12 * MS:
                        nxt = 2 if self._empty_cand_pos[u] == 1 else 1
                        if self.drift_state[u] != nxt:
                            self.drift_triggers += 1
                        self.drift_state[u] = nxt
                        self._shifted_cycles[u] = 0
                        self._empty_cand_ns[u] = -1
                    elif cut_ns - self._empty_cand_ns[u] > 15 * MS:
                        self._empty_cand_ns[u] = -1

                # Periodically re-probe U0 after `tscai_reprobe_cycles` shifted cycles to recover when clock drift ends
                if self.drift_state[u] > 0 and self._shifted_cycles[u] >= self.tscai_reprobe_cycles:
                    self.drift_state[u] = 0
                    self._shifted_cycles[u] = 0

            self._prev_bsr_pub[u] = st.bsr_public_ns
            self._prev_retry_cnt[u] = st.retry_pending_count

    def is_fresh_tscai(self, u: int, rem_ms: float, ledger: HeteroVQLedger) -> bool:
        st = ledger.ues[u]
        _, est_src = st.estimate()
        return (
            st.spec.is_periodic
            and st.retry_debt_bytes == 0
            and st.upper_bytes == 0
            and est_src == "bsr"
            and st.phase_anchor_ns is not None
            and rem_ms >= 10.5  # strictly initial arrival batch b (not b+1 where rem_ms ~ 9.5ms!)
        )

    def drift_slot_action(self, u: int, is_fresh: bool) -> int:
        """Return 0 (normal), 1 (skip U0 -> use U1), or 2 (skip entire batch b -> serve at b+1 U0)."""
        if not (self.enable_tscai_track and is_fresh):
            return 0
        return self.drift_state[u]

    def post_select_commit(
        self,
        batch: int,
        cut_ns: int,
        chosen_full: Sequence[Tuple[int, int, int]],
        fresh_flags: Dict[int, bool],
        ledger: HeteroVQLedger,
        cfg: CellConfig,
    ) -> None:
        chosen_ues = {u for u, _, _ in chosen_full}
        for u in range(cfg.num_ues):
            st = ledger.ues[u]
            will_g = u in chosen_ues
            self._prev_done[u] = (st.issued + (1 if will_g else 0)) - (len(st.inflight) + (1 if will_g else 0))
            self._prev_ret[u] = st.retry_pending_count
            self._retx_prev[u] = 1 if (will_g and st.retry_debt_bytes > 0 and st.retry_pending_count > 0) else 0
            if self.enable_tscai_track and self.drift_state[u] == 2 and fresh_flags.get(u, False) and not will_g:
                # Skipped empty batch b in State 2 -> count shifted cycle so State 2 recovers cleanly!
                self._shifted_cycles[u] += 1
        if self.enable_tscai_track:
            for u, pos, cap_b in chosen_full:
                st = ledger.ues[u]
                if fresh_flags.get(u, False) and st.phase_anchor_ns is not None:
                    k_cyc = (cut_ns - st.phase_anchor_ns) // st.spec.period_ns
                    if pos == 0 or (pos == 1 and self.drift_state[u] == 1):
                        self._probe_batch[u] = batch
                        self._probe_pos[u] = pos
                        self._probe_cycle[u] = k_cyc
                        self._probe_cap[u] = cap_b
                    if pos == 1 and self.drift_state[u] == 1:
                        self._shifted_cycles[u] += 1


# ---------------------------------------------------------------------------
# 4. Mainline B v5 Policy (`OARCv4CrossLayerPolicy`) + Audit Counters
# ---------------------------------------------------------------------------

class OARCv4CrossLayerPolicy(OARCv3CleanPolicy):
    """Mainline B v5.1 Cross-Layer Policy (`AsymCredit/RD/Shield/NoVQ/CreditAbl + OARC-v4`).

    Features:
      - `FixMB`: Causal multi-batch mean-capacity periodic feasibility estimator;
      - `CausalTSCAI`: Zero-false-trigger 3-state BAT phase-drift tracker;
      - `OARC-LA`: Pure-dynamic OLLA-consistent link-margin coupling (`base_off = 0.0`);
      - `minimal_override_mode`: `"none"` (Safe-Default `r=5`) or `"slack_retry"` (Low-Override);
      - `use_vq=False` (`ablation_mode="no_vq"`, `allow_lex_cbf_when_novq=True`) for same-frontend `NoVQ` isolation;
      - Built-in bit-exact counterfactual override tracking (`record_cf_audit=True`) reporting
        BOTH batch-level (`cbf_true_override_frac`, `ue_set_change_frac`, `slot_only_swap_frac`)
        AND grant-level (`rl_unchanged_grant_frac`, `rl_same_ue_grant_frac`) metrics.
    """

    def __init__(
        self,
        theta: Sequence[float],
        name: str = "oarc_v4_crosslayer",
        oarc_cfg: OARCv3Config = C7_OARC_DYNV_R5_CFG,
        enable_tscai_track: bool = True,
        enable_pure_dyn_la: bool = True,
        minimal_override_mode: str = "none",
        record_cf_audit: bool = False,
        use_vq: bool = True,
        ablation_mode: str = "full",
        allow_lex_cbf_when_novq: bool = True,
        la_gain_scale: float = 1.0,
        pvi_mcs_floor: int = 3,
        tscai_reprobe_cycles: int = 20,
    ):
        eff_ablation = "no_vq" if (not use_vq) else ablation_mode
        super().__init__(
            theta=theta,
            use_vq=use_vq,
            name=name,
            ablation_mode=eff_ablation,
            oarc_cfg=oarc_cfg,
            allow_lex_cbf_when_novq=allow_lex_cbf_when_novq,
        )
        self.minimal_override_mode = minimal_override_mode
        self.record_cf_audit = bool(record_cf_audit)
        self.frontend = CrossLayerCausalFrontend(
            enable_tscai_track=enable_tscai_track,
            enable_pure_dyn_la=enable_pure_dyn_la,
            la_gain_scale=la_gain_scale,
            pvi_mcs_floor=pvi_mcs_floor,
            tscai_reprobe_cycles=tscai_reprobe_cycles,
        )
        self.cf_tot_batches: int = 0
        self.cf_cbf_ovr_batches: int = 0
        self.cf_ue_change_batches: int = 0
        self.cf_slot_only_batches: int = 0
        self.cf_tot_grants: int = 0
        self.cf_unchanged_grants: int = 0
        self.cf_same_ue_grants: int = 0

    def reset(self, cfg: CellConfig) -> None:
        super().reset(cfg)
        self.frontend.reset(cfg)
        self.cf_tot_batches = 0
        self.cf_cbf_ovr_batches = 0
        self.cf_ue_change_batches = 0
        self.cf_slot_only_batches = 0
        self.cf_tot_grants = 0
        self.cf_unchanged_grants = 0
        self.cf_same_ue_grants = 0

    def summary_rates(self) -> Dict[str, float]:
        db = float(max(1, self.cf_tot_batches))
        dg = float(max(1, self.cf_tot_grants))
        return {
            "cbf_true_override_frac": self.cf_cbf_ovr_batches / db,
            "ue_set_change_frac": self.cf_ue_change_batches / db,
            "slot_only_swap_frac": self.cf_slot_only_batches / db,
            "rl_unchanged_grant_frac": self.cf_unchanged_grants / dg,
            "rl_same_ue_grant_frac": self.cf_same_ue_grants / dg,
            "tscai_drift_triggers": float(self.frontend.drift_triggers),
            "la_active_grants": float(self.frontend.la_active_grants),
        }

    def select_grants(
        self,
        batch: int,
        cut_ns: int,
        ledger: HeteroVQLedger,
        channel: InFCorrelatedChannel,
        cfg: CellConfig,
    ) -> List[GrantSpec]:
        q_rc, v_t, r_hard_vec, _, link_stress = self.calibrator.observe_and_update(ledger, cfg)
        no_vq_mode = (not self.use_vq) or (self.ablation_mode == "no_vq")
        q_eff = [0.0] * cfg.num_ues if no_vq_mode else q_rc
        self.frontend.pre_select_update(batch, cut_ns, ledger, channel, cfg, q_eff, self.calibrator.last_excess_bler)

        elig = ledger.eligible_ues(batch, set())
        if not elig:
            self.frontend.post_select_commit(batch, cut_ns, [], {}, ledger, cfg)
            self.calibrator.commit_observation([], ledger)
            return []

        oc = self.oarc_cfg
        next_tscai = self._count_next_tscai(cut_ns, ledger, cfg)
        g_scale = 4.0 / float(max(1, cfg.channel.max_grants_per_batch))
        n_elig_eff = max(1, int(round(len(elig) * g_scale)))
        next_tscai_eff = int(round(next_tscai * g_scale))
        max_prot_debt = 0.0 if no_vq_mode else max(
            (q_rc[j] for j in range(cfg.num_ues) if ledger.ues[j].spec.is_protected_sla),
            default=0.0,
        )
        lex_tiers = [
            lex_cbf_tier_for_budget(self.calibrator._allowed_budget[u], ledger.ues[u].public_missed_periods, r_hard_vec[u])
            if (ledger.ues[u].spec.is_periodic and ledger.ues[u].spec.is_protected_sla) else 0
            for u in range(cfg.num_ues)
        ]

        ue_info: Dict[int, tuple] = {}
        fresh_flags: Dict[int, bool] = {}
        for u in elig:
            st = ledger.ues[u]
            feat = extract_hlg_causal_features(
                u=u, elig_count=n_elig_eff, next_tscai_count=next_tscai_eff, max_prot_debt=max_prot_debt,
                batch=batch, cut_ns=cut_ns, ledger=ledger, channel=channel, cfg=cfg,
                use_vq=self.use_vq, ablation_mode=self.ablation_mode, starv_scale=self.starv_scale, prot_gate_k=self.prot_gate_k,
            )
            if not no_vq_mode:
                feat[15] = min(2.5, q_rc[u])
            l_u0, l_u1, l_skip = self._forward_ue(feat)
            est_b, _ = st.estimate()
            m_now = channel.public_mcs(u, batch)
            rem_ms = st.estimated_remaining_ns(cut_ns) / float(MS)
            if st.spec.is_periodic:
                uncompletable, needs_u0 = multibatch_mean_capacity_feasibility(u, batch, cut_ns, ledger, channel, cfg)
            else:
                uncompletable = (feat[11] > 0.5) or (feat[13] > 0.5)
                needs_u0 = feat[12] > 0.5

            is_fresh = self.frontend.is_fresh_tscai(u, rem_ms, ledger)
            fresh_flags[u] = is_fresh
            drift_act = self.frontend.drift_slot_action(u, is_fresh)
            lyap_u0 = 0.0 if (no_vq_mode or self.vq_drift_weight <= 0.0 or uncompletable or not st.spec.is_protected_sla) else self.vq_drift_weight * q_rc[u]
            ct = 0 if (uncompletable or not st.spec.is_protected_sla) else lex_tiers[u]
            ue_info[u] = (l_u0, l_u1, l_skip, est_b, m_now, rem_ms, lyap_u0, needs_u0, ct, drift_act)

        def _pick(use_cbf: bool) -> List[Tuple[int, int, int]]:
            chosen: List[Tuple[int, int, int]] = []
            used: set[int] = set()
            free = [cfg.channel.prbs_per_slot, cfg.channel.prbs_per_slot]
            cnt = [0, 0]
            inv_vt = 1.0 / v_t
            inv_prb = 1.0 / float(cfg.channel.prbs_per_slot)
            for _ in range(cfg.channel.max_grants_per_batch):
                best_key: Tuple = (0, 0, 0, 0, 0.0, 0, 0.0)
                best_pick = None
                for pos in (0, 1):
                    if cnt[pos] >= cfg.channel.max_grants_per_slot or free[pos] <= 0:
                        continue
                    for u in elig:
                        if u in used:
                            continue
                        l_u0, l_u1, l_skip, est_b, m_now, rem_ms, lyap_u0, needs_u0, ct, drift_act = ue_info[u]
                        if drift_act == 2 or (drift_act == 1 and pos == 0):
                            continue
                        w = channel.min_width_for_bytes(m_now, est_b, free[pos])
                        cap_b = channel.width_table(m_now)[w]
                        if cap_b <= 0:
                            continue
                        frac = min(1.0, cap_b / float(max(1, est_b)))
                        finishes_now = cap_b >= est_b
                        dl_u = (l_u0 if pos == 0 else l_u1) - l_skip
                        if ledger.ues[u].spec.is_protected_sla and dl_u >= 0.0:
                            base_u = self.v_max * math.tanh(dl_u / self.v_max)
                        else:
                            base_u = v_t * math.tanh(dl_u * inv_vt)
                        gate_ok = not (pos == 1 and needs_u0)
                        g_pos = (1.0 if pos == 0 else (0.0 if needs_u0 else self.u1_drift_discount)) if finishes_now else (1.0 if pos == 1 else 0.85)
                        sc = base_u * (0.35 + 0.65 * frac) - self.prb_weight * (w * inv_prb) + lyap_u0 * g_pos
                        is_crit = 1 if (use_cbf and ct > 0 and gate_ok) else 0
                        if is_crit:
                            crit_u0_emerg = 1 if (pos == 0 and needs_u0) else 0
                            cliff_emerg = 1 if ct == 3 else 0
                            harq_trigger = link_stress or (oc.enable_cliff_phys and ct == 3)
                            tight_harq_u0 = 1 if (oc.enable_harq_u0 and harq_trigger and pos == 0 and finishes_now and ledger.ues[u].nominal_deadline_ns <= 20 * MS) else 0
                            edf_urg = -round(rem_ms, 2)
                            if self.minimal_override_mode == "slack_retry":
                                # Release U0 lock ONLY while UE still has 0 misses (fresh slack-rich packets);
                                # lock U0 immediately on first miss (rem_b < B_u), HARQ retx, needs_u0, or link_stress!
                                force_slot = link_stress or needs_u0 or (ct >= 2) or (ledger.ues[u].retry_debt_bytes > 0) or (ledger.ues[u].public_missed_periods >= 1)
                                slot_pref = (1 if ((pos == 0 and finishes_now) or (pos == 1 and not finishes_now)) else 0) if force_slot else 0
                            elif self.minimal_override_mode == "no_slot_lock":
                                # Unconditional slot-lock removal (retains full UE inclusion `is_crit=1` & `needs_u0`/`tight_harq_u0`,
                                # drops non-emergency `slot_pref` tie-breaker across all batches).
                                slot_pref = 0
                            else:
                                slot_pref = 1 if ((pos == 0 and finishes_now) or (pos == 1 and not finishes_now)) else 0
                            key = (1, crit_u0_emerg, cliff_emerg, tight_harq_u0, edf_urg, slot_pref, sc + 0.1 * ct)
                        else:
                            key = (0, 0, 0, 0, 0.0, 0, sc)
                        if key > best_key:
                            best_key = key
                            best_pick = (u, pos, w, cap_b)
                if best_pick is None:
                    break
                u, pos, w, cap_b = best_pick
                chosen.append((u, pos, cap_b))
                used.add(u)
                cnt[pos] += 1
                free[pos] -= w
            return chosen

        chosen_full = _pick(True)
        if self.record_cf_audit:
            chosen_raw = _pick(False)
            self.cf_tot_batches += 1
            s_full = {(u, p) for u, p, _ in chosen_full}
            s_raw = {(u, p) for u, p, _ in chosen_raw}
            u_full = {u for u, _ in s_full}
            u_raw = {u for u, _ in s_raw}
            self.cf_tot_grants += len(s_full)
            self.cf_unchanged_grants += len(s_full & s_raw)
            self.cf_same_ue_grants += len(u_full & u_raw)
            if s_full != s_raw:
                self.cf_cbf_ovr_batches += 1
                if u_full != u_raw:
                    self.cf_ue_change_batches += 1
                else:
                    self.cf_slot_only_batches += 1

        self.frontend.post_select_commit(batch, cut_ns, chosen_full, fresh_flags, ledger, cfg)
        plan = order_slot_grants_general([u for u, p, _ in chosen_full if p == 0], 0, batch, ledger, channel, cfg) + order_slot_grants_general(
            [u for u, p, _ in chosen_full if p == 1], 1, batch, ledger, channel, cfg
        )
        self.calibrator.commit_observation(plan, ledger)
        return plan


# ---------------------------------------------------------------------------
# 5. Symmetric Equal-Frontend Baselines (`LinearIdx_v5` & `HybridSlack_v5`)
# ---------------------------------------------------------------------------

class LinearIndexOARCv4Policy(LinearIndexOARCPolicy):
    """Equal-budget 40-param Linear Priority Index upgraded with the EXACT SAME `OARC-v4` frontend
    (`FixMB + CausalTSCAI + PureDyn OARC-LA`) for 100% fair apples-to-apples comparison."""

    def __init__(
        self,
        weights: Sequence[float],
        name: str = "linear_idx_oarc_v4",
        oarc_cfg: OARCv3Config = C7_OARC_DYNV_R5_CFG,
        enable_tscai_track: bool = True,
        enable_pure_dyn_la: bool = True,
    ):
        super().__init__(weights=weights, name=name, oarc_cfg=oarc_cfg)
        self.frontend = CrossLayerCausalFrontend(enable_tscai_track=enable_tscai_track, enable_pure_dyn_la=enable_pure_dyn_la)

    def reset(self, cfg: CellConfig) -> None:
        super().reset(cfg)
        self.frontend.reset(cfg)

    def select_grants(
        self,
        batch: int,
        cut_ns: int,
        ledger: HeteroVQLedger,
        channel: InFCorrelatedChannel,
        cfg: CellConfig,
    ) -> List[GrantSpec]:
        q_rc, v_t, r_hard_vec, _, link_stress = self.calibrator.observe_and_update(ledger, cfg)
        self.frontend.pre_select_update(batch, cut_ns, ledger, channel, cfg, q_rc, self.calibrator.last_excess_bler)
        elig = ledger.eligible_ues(batch, set())
        if not elig:
            self.frontend.post_select_commit(batch, cut_ns, [], {}, ledger, cfg)
            self.calibrator.commit_observation([], ledger)
            return []

        oc = self.oarc_cfg
        next_tscai = _count_next_tscai_generic(cut_ns, ledger, cfg)
        g_scale = 4.0 / float(max(1, cfg.channel.max_grants_per_batch))
        n_elig_eff = max(1, int(round(len(elig) * g_scale)))
        next_tscai_eff = int(round(next_tscai * g_scale))
        max_prot_debt = max((q_rc[j] for j in range(cfg.num_ues) if ledger.ues[j].spec.is_protected_sla), default=0.0)
        lex_tiers = [
            lex_cbf_tier_for_budget(self.calibrator._allowed_budget[u], ledger.ues[u].public_missed_periods, r_hard_vec[u])
            if (ledger.ues[u].spec.is_periodic and ledger.ues[u].spec.is_protected_sla) else 0
            for u in range(cfg.num_ues)
        ]

        ue_info: Dict[int, tuple] = {}
        fresh_flags: Dict[int, bool] = {}
        for u in elig:
            st = ledger.ues[u]
            feat = extract_hlg_causal_features(
                u=u, elig_count=n_elig_eff, next_tscai_count=next_tscai_eff, max_prot_debt=max_prot_debt,
                batch=batch, cut_ns=cut_ns, ledger=ledger, channel=channel, cfg=cfg,
                use_vq=True, ablation_mode="full", starv_scale=2.0, prot_gate_k=3.0,
            )
            feat[15] = min(2.5, q_rc[u])
            dl_u0, dl_u1 = linear_actor_forward_ue(self.weights, feat)
            est_b, _ = st.estimate()
            m_now = channel.public_mcs(u, batch)
            rem_ms = st.estimated_remaining_ns(cut_ns) / float(MS)
            if st.spec.is_periodic:
                uncompletable, needs_u0 = multibatch_mean_capacity_feasibility(u, batch, cut_ns, ledger, channel, cfg)
            else:
                uncompletable = (feat[11] > 0.5) or (feat[13] > 0.5)
                needs_u0 = feat[12] > 0.5
            is_fresh = self.frontend.is_fresh_tscai(u, rem_ms, ledger)
            fresh_flags[u] = is_fresh
            drift_act = self.frontend.drift_slot_action(u, is_fresh)
            lyap_u0 = 0.0 if (self.vq_drift_weight <= 0.0 or uncompletable or not st.spec.is_protected_sla) else self.vq_drift_weight * q_rc[u]
            ct = 0 if (uncompletable or not st.spec.is_protected_sla) else lex_tiers[u]
            ue_info[u] = (dl_u0, dl_u1, est_b, m_now, rem_ms, lyap_u0, needs_u0, ct, drift_act)

        chosen_full: List[Tuple[int, int, int]] = []
        used: set[int] = set()
        free = [cfg.channel.prbs_per_slot, cfg.channel.prbs_per_slot]
        cnt = [0, 0]
        inv_vt = 1.0 / v_t
        inv_prb = 1.0 / float(cfg.channel.prbs_per_slot)
        for _ in range(cfg.channel.max_grants_per_batch):
            best_key: Tuple = (0, 0, 0, 0, 0.0, 0, 0.0)
            best_pick = None
            for pos in (0, 1):
                if cnt[pos] >= cfg.channel.max_grants_per_slot or free[pos] <= 0:
                    continue
                for u in elig:
                    if u in used:
                        continue
                    dl_u0, dl_u1, est_b, m_now, rem_ms, lyap_u0, needs_u0, ct, drift_act = ue_info[u]
                    if drift_act == 2 or (drift_act == 1 and pos == 0):
                        continue
                    w = channel.min_width_for_bytes(m_now, est_b, free[pos])
                    cap_b = channel.width_table(m_now)[w]
                    if cap_b <= 0:
                        continue
                    frac = min(1.0, cap_b / float(max(1, est_b)))
                    finishes_now = cap_b >= est_b
                    dl_u = dl_u0 if pos == 0 else dl_u1
                    base_u = (self.v_max * math.tanh(dl_u / self.v_max)) if (ledger.ues[u].spec.is_protected_sla and dl_u >= 0.0) else (v_t * math.tanh(dl_u * inv_vt))
                    gate_ok = not (pos == 1 and needs_u0)
                    g_pos = (1.0 if pos == 0 else (0.0 if needs_u0 else self.u1_drift_discount)) if finishes_now else (1.0 if pos == 1 else 0.85)
                    sc = base_u * (0.35 + 0.65 * frac) - self.prb_weight * (w * inv_prb) + lyap_u0 * g_pos
                    is_crit = 1 if (ct > 0 and gate_ok) else 0
                    if is_crit:
                        crit_u0_emerg = 1 if (pos == 0 and needs_u0) else 0
                        cliff_emerg = 1 if ct == 3 else 0
                        harq_trigger = link_stress or (oc.enable_cliff_phys and ct == 3)
                        tight_harq_u0 = 1 if (oc.enable_harq_u0 and harq_trigger and pos == 0 and finishes_now and ledger.ues[u].nominal_deadline_ns <= 20 * MS) else 0
                        edf_urg = -round(rem_ms, 2)
                        slot_pref = 1 if ((pos == 0 and finishes_now) or (pos == 1 and not finishes_now)) else 0
                        key = (1, crit_u0_emerg, cliff_emerg, tight_harq_u0, edf_urg, slot_pref, sc + 0.1 * ct)
                    else:
                        key = (0, 0, 0, 0, 0.0, 0, sc)
                    if key > best_key:
                        best_key = key
                        best_pick = (u, pos, w, cap_b)
            if best_pick is None:
                break
            u, pos, w, cap_b = best_pick
            chosen_full.append((u, pos, cap_b))
            used.add(u)
            cnt[pos] += 1
            free[pos] -= w

        self.frontend.post_select_commit(batch, cut_ns, chosen_full, fresh_flags, ledger, cfg)
        plan = order_slot_grants_general([u for u, p, _ in chosen_full if p == 0], 0, batch, ledger, channel, cfg) + order_slot_grants_general(
            [u for u, p, _ in chosen_full if p == 1], 1, batch, ledger, channel, cfg
        )
        self.calibrator.commit_observation(plan, ledger)
        return plan


class HybridCGSlackOARCv4Policy(HybridCGSlackAwareTunedEDFPolicy):
    """Equal-budget Hybrid CG + Slack-Aware Tuned EDF upgraded with the EXACT SAME `OARC-v4` frontend
    (`FixMB + CausalTSCAI + PureDyn OARC-LA`) for 100% fair apples-to-apples comparison."""

    def __init__(
        self,
        params: Sequence[float],
        name: str = "hybrid_cg_slack_oarc_v4",
        oarc_cfg: OARCv3Config = C7_OARC_DYNV_R5_CFG,
        enable_tscai_track: bool = True,
        enable_pure_dyn_la: bool = True,
    ):
        super().__init__(params=params, name=name, oarc_cfg=oarc_cfg)
        self.frontend = CrossLayerCausalFrontend(enable_tscai_track=enable_tscai_track, enable_pure_dyn_la=enable_pure_dyn_la)

    def reset(self, cfg: CellConfig) -> None:
        super().reset(cfg)
        self.frontend.reset(cfg)

    def select_grants(
        self,
        batch: int,
        cut_ns: int,
        ledger: HeteroVQLedger,
        channel: InFCorrelatedChannel,
        cfg: CellConfig,
    ) -> List[GrantSpec]:
        q_rc, v_t, r_hard_vec, _, link_stress = self.calibrator.observe_and_update(ledger, cfg)
        self.frontend.pre_select_update(batch, cut_ns, ledger, channel, cfg, q_rc, self.calibrator.last_excess_bler)
        elig = ledger.eligible_ues(batch, set())
        if not elig:
            self.frontend.post_select_commit(batch, cut_ns, [], {}, ledger, cfg)
            self.calibrator.commit_observation([], ledger)
            return []

        max_q = max((q_rc[j] for j in range(cfg.num_ues) if ledger.ues[j].spec.is_protected_sla), default=0.0)
        gate_starv = 1.0 / (1.0 + 3.0 * max_q)
        v_scale = v_t / max(1e-6, self.oarc_cfg.v_max)

        fresh_flags: Dict[int, bool] = {}
        ue_pre: Dict[int, tuple] = {}
        for u in elig:
            st = ledger.ues[u]
            est_b, _ = st.estimate()
            if est_b <= 0:
                continue
            m_now = channel.public_mcs(u, batch)
            rem_ms = st.estimated_remaining_ns(cut_ns) / float(MS)
            if st.spec.is_periodic and st.spec.is_protected_sla:
                uncomp, needs_u0 = multibatch_mean_capacity_feasibility(u, batch, cut_ns, ledger, channel, cfg)
                is_fresh = self.frontend.is_fresh_tscai(u, rem_ms, ledger)
                fresh_flags[u] = is_fresh
                drift_act = self.frontend.drift_slot_action(u, is_fresh)
                ct = lex_cbf_tier_for_budget(self.calibrator._allowed_budget[u], st.public_missed_periods, r_hard_vec[u]) if (r_hard_vec[u] >= 0 and not uncomp) else 0
            else:
                uncomp, needs_u0, drift_act, ct = False, False, 0, 0
                fresh_flags[u] = False
            ue_pre[u] = (est_b, m_now, rem_ms, uncomp, needs_u0, ct, drift_act)

        chosen_full: List[Tuple[int, int, int]] = []
        used: set[int] = set()
        free = [cfg.channel.prbs_per_slot, cfg.channel.prbs_per_slot]
        cnt = [0, 0]
        for _ in range(cfg.channel.max_grants_per_batch):
            best_key: Tuple = (0, 0, 0, 0, 0.0, 0, 0.0)
            best_pick = None
            for pos in (0, 1):
                if cnt[pos] >= cfg.channel.max_grants_per_slot or free[pos] <= 0:
                    continue
                for u, (est_b, m_now, rem_ms, uncomp, needs_u0, ct, drift_act) in ue_pre.items():
                    if u in used or drift_act == 2 or (drift_act == 1 and pos == 0):
                        continue
                    w = channel.min_width_for_bytes(m_now, est_b, free[pos])
                    cap_b = channel.width_table(m_now)[w]
                    if cap_b <= 0:
                        continue
                    st = ledger.ues[u]
                    fin = cap_b >= est_b
                    frac = min(1.0, cap_b / float(max(1, est_b)))
                    if st.spec.is_periodic and st.spec.is_protected_sla:
                        if uncomp or (pos == 1 and needs_u0):
                            continue
                        is_plc = st.spec.name == "motion_plc"
                        cg_urg = needs_u0 or (st.retry_debt_bytes > 0) or (rem_ms <= (self.tau_plc_ms if is_plc else self.tau_vis_ms))
                        g_pos = (1.0 if pos == 0 else E3_7_U1_DISCOUNT) if fin else (1.0 if pos == 1 else 0.85)
                        sc = (self.base_prot + self.w_vq_prot * q_rc[u]) * g_pos * (0.35 + 0.65 * frac) - 0.05 * (w / float(cfg.channel.prbs_per_slot))
                        if ct > 0:
                            key: Tuple = (2, 1 if (pos == 0 and needs_u0) else 0, 1 if ct == 3 else 0, 0, -round(rem_ms, 2),
                                          1 if ((pos == 0 and fin) or (pos == 1 and not fin)) else 0, sc + 0.1 * ct)
                        elif cg_urg:
                            key = (1, 1 if (pos == 0 and needs_u0) else 0, 1 if st.retry_debt_bytes > 0 else 0, 0, -round(rem_ms, 2),
                                   1 if ((pos == 0 and fin) or (pos == 1 and not fin)) else 0, sc)
                        else:
                            key = (0, 0, 0, 0, 0.0, 0, sc)
                    else:
                        m_bar = channel.public_mean_mcs(u)
                        starv_g = math.tanh(max(0.0, st.vq_starvation) / 2.0) * gate_starv
                        raw_sc = _score_async_gate_edf(self.params, pos, rem_ms, m_now, m_bar, est_b, cap_b, w, cfg.channel.prbs_per_slot, starv_g)
                        if raw_sc is None:
                            continue
                        key = (0, 0, 0, 0, 0.0, 0, v_scale * raw_sc)
                    if key > best_key:
                        best_key = key
                        best_pick = (u, pos, w, cap_b)
            if best_pick is None:
                break
            u, pos, w, cap_b = best_pick
            chosen_full.append((u, pos, cap_b))
            used.add(u)
            cnt[pos] += 1
            free[pos] -= w

        self.frontend.post_select_commit(batch, cut_ns, chosen_full, fresh_flags, ledger, cfg)
        plan = order_slot_grants_general([u for u, p, _ in chosen_full if p == 0], 0, batch, ledger, channel, cfg) + order_slot_grants_general(
            [u for u, p, _ in chosen_full if p == 1], 1, batch, ledger, channel, cfg
        )
        self.calibrator.commit_observation(plan, ledger)
        return plan


# ---------------------------------------------------------------------------
# 6. Equal-Frontend Historical Strong Rule Baselines (`VQ-DPP` & `M-LWDF` on `OARC-v4`)
# ---------------------------------------------------------------------------

class BufferedVQDPPOARCv4Policy:
    """120-episode `TRAIN`-tuned Buffered Lyapunov VQ-DPP upgraded with the EXACT SAME
    `OARC-v4` frontend (`FixMB + CausalTSCAI + PureDyn OARC-LA + OARC-DynV r=5 + Lex-BBF`)
    for 100% fair same-frontend comparison against `AsymCredit-CPPO`."""

    def __init__(
        self,
        params: Dict[str, float],
        name: str = "vqdpp_oarc_v4",
        oarc_cfg: OARCv3Config = C7_OARC_DYNV_R5_CFG,
        enable_tscai_track: bool = True,
        enable_pure_dyn_la: bool = True,
    ):
        self.name = name
        self.v_async = float(params["v_async"])
        self.base_plc = float(params["base_plc"])
        self.base_vis = float(params["base_vis"])
        self.w_plc = float(params["w_plc"])
        self.w_vis = float(params["w_vis"])
        self.w_fair = float(params["w_fair"])
        self.prb_pen = float(params["prb_pen"])
        self.oarc_cfg = oarc_cfg
        self.calibrator = ExactFreedmanCausalCalibrator(oarc_cfg)
        self.frontend = CrossLayerCausalFrontend(
            enable_tscai_track=enable_tscai_track,
            enable_pure_dyn_la=enable_pure_dyn_la,
        )

    def reset(self, cfg: CellConfig) -> None:
        self.calibrator.reset(cfg)
        self.frontend.reset(cfg)

    def select_grants(
        self,
        batch: int,
        cut_ns: int,
        ledger: HeteroVQLedger,
        channel: InFCorrelatedChannel,
        cfg: CellConfig,
    ) -> List[GrantSpec]:
        q_rc, v_t, r_hard_vec, _, link_stress = self.calibrator.observe_and_update(ledger, cfg)
        self.frontend.pre_select_update(batch, cut_ns, ledger, channel, cfg, q_rc, self.calibrator.last_excess_bler)
        elig = ledger.eligible_ues(batch, set())
        if not elig:
            self.frontend.post_select_commit(batch, cut_ns, [], {}, ledger, cfg)
            self.calibrator.commit_observation([], ledger)
            return []

        oc = self.oarc_cfg
        v_scale = v_t / max(1e-6, oc.v_max)
        max_q = max((q_rc[j] for j in range(cfg.num_ues) if ledger.ues[j].spec.is_protected_sla), default=0.0)
        gate_starv = 1.0 / (1.0 + 3.0 * max_q)

        fresh_flags: Dict[int, bool] = {}
        ue_pre: Dict[int, tuple] = {}
        for u in elig:
            st = ledger.ues[u]
            est_b, _ = st.estimate()
            if est_b <= 0:
                continue
            m_now = channel.public_mcs(u, batch)
            rem_ms = st.estimated_remaining_ns(cut_ns) / float(MS)
            if st.spec.is_periodic and st.spec.is_protected_sla:
                uncomp, needs_u0 = multibatch_mean_capacity_feasibility(u, batch, cut_ns, ledger, channel, cfg)
                is_fresh = self.frontend.is_fresh_tscai(u, rem_ms, ledger)
                fresh_flags[u] = is_fresh
                drift_act = self.frontend.drift_slot_action(u, is_fresh)
                ct = (
                    lex_cbf_tier_for_budget(self.calibrator._allowed_budget[u], st.public_missed_periods, r_hard_vec[u])
                    if (r_hard_vec[u] >= 0 and not uncomp)
                    else 0
                )
            else:
                uncomp, needs_u0, drift_act, ct = False, False, 0, 0
                fresh_flags[u] = False
            ue_pre[u] = (est_b, m_now, rem_ms, uncomp, needs_u0, ct, drift_act)

        chosen_full: List[Tuple[int, int, int]] = []
        used: set[int] = set()
        free = [cfg.channel.prbs_per_slot, cfg.channel.prbs_per_slot]
        cnt = [0, 0]
        for _ in range(cfg.channel.max_grants_per_batch):
            best_key: Tuple = (0, 0, 0, 0, 0.0, 0, -1e9)
            best_pick = None
            for pos in (0, 1):
                if cnt[pos] >= cfg.channel.max_grants_per_slot or free[pos] <= 0:
                    continue
                for u, (est_b, m_now, rem_ms, uncomp, needs_u0, ct, drift_act) in ue_pre.items():
                    if u in used or drift_act == 2 or (drift_act == 1 and pos == 0):
                        continue
                    w = channel.min_width_for_bytes(m_now, est_b, free[pos])
                    cap_b = channel.width_table(m_now)[w]
                    if w <= 0 or cap_b <= 0:
                        continue
                    st = ledger.ues[u]
                    fin = cap_b >= est_b
                    frac = min(1.0, cap_b / float(max(1, est_b)))
                    urg = min(2.4, 15.0 / max(4.0, rem_ms))
                    if st.spec.is_protected_sla and st.spec.is_periodic:
                        if uncomp or (pos == 1 and needs_u0):
                            continue
                        is_plc = st.spec.name == "motion_plc"
                        base = self.base_plc if is_plc else self.base_vis
                        wq = self.w_plc if is_plc else self.w_vis
                        qw = base + wq * q_rc[u]
                        if st.retry_debt_bytes > 0:
                            qw *= 1.30
                        g_pos = (1.0 if pos == 0 else E3_7_U1_DISCOUNT) if fin else (1.0 if pos == 1 else 0.85)
                        sc = qw * g_pos * (0.40 + 0.60 * frac) * (0.6 + 0.4 * urg) - self.prb_pen * w
                        if ct > 0:
                            crit_u0_emerg = 1 if (pos == 0 and needs_u0) else 0
                            cliff_emerg = 1 if ct == 3 else 0
                            harq_trigger = link_stress or (oc.enable_cliff_phys and ct == 3)
                            tight_harq_u0 = (
                                1
                                if (oc.enable_harq_u0 and harq_trigger and pos == 0 and fin and st.nominal_deadline_ns <= 20 * MS)
                                else 0
                            )
                            slot_pref = 1 if ((pos == 0 and fin) or (pos == 1 and not fin)) else 0
                            key: Tuple = (1, crit_u0_emerg, cliff_emerg, tight_harq_u0, -round(rem_ms, 2), slot_pref, sc + 0.1 * ct)
                        else:
                            key = (0, 0, 0, 0, 0.0, 0, sc)
                    else:
                        if fin and rem_ms < (4.65 if pos == 0 else 9.65):
                            continue
                        starv = 2.0 * math.tanh(st.vq_starvation / 2.0) * gate_starv
                        sc = (
                            (self.v_async * v_scale)
                            * (1.0 + self.w_fair * starv)
                            * urg
                            * (0.35 + 0.65 * frac)
                            * (1.0 if pos == 0 else 0.85)
                            - self.prb_pen * w
                        )
                        key = (0, 0, 0, 0, 0.0, 0, sc)
                    if key > best_key:
                        best_key = key
                        best_pick = (u, pos, w, cap_b)
            if best_pick is None:
                break
            u, pos, w, cap_b = best_pick
            chosen_full.append((u, pos, cap_b))
            used.add(u)
            cnt[pos] += 1
            free[pos] -= w

        self.frontend.post_select_commit(batch, cut_ns, chosen_full, fresh_flags, ledger, cfg)
        plan = order_slot_grants_general([u for u, p, _ in chosen_full if p == 0], 0, batch, ledger, channel, cfg) + order_slot_grants_general(
            [u for u, p, _ in chosen_full if p == 1], 1, batch, ledger, channel, cfg
        )
        self.calibrator.commit_observation(plan, ledger)
        return plan


class BufferedMLWDFOARCv4Policy:
    """120-episode `TRAIN`-tuned Buffered Andrews M-LWDF upgraded with the EXACT SAME
    `OARC-v4` frontend (`FixMB + CausalTSCAI + PureDyn OARC-LA + OARC-DynV r=5 + Lex-BBF`)
    for 100% fair same-frontend comparison against `AsymCredit-CPPO`."""

    def __init__(
        self,
        params: Dict[str, float],
        name: str = "mlwdf_oarc_v4",
        oarc_cfg: OARCv3Config = C7_OARC_DYNV_R5_CFG,
        enable_tscai_track: bool = True,
        enable_pure_dyn_la: bool = True,
        pf_beta: float = 0.05,
    ):
        self.name = name
        self.w_q_buf = float(params["w_q_buf"])
        self.async_scale = float(params["async_scale"])
        self.prb_pen = float(params["prb_pen"])
        self.pf_beta = float(pf_beta)
        self.oarc_cfg = oarc_cfg
        self.calibrator = ExactFreedmanCausalCalibrator(oarc_cfg)
        self.frontend = CrossLayerCausalFrontend(
            enable_tscai_track=enable_tscai_track,
            enable_pure_dyn_la=enable_pure_dyn_la,
        )
        self._ema_rate: List[float] = []

    def reset(self, cfg: CellConfig) -> None:
        self.calibrator.reset(cfg)
        self.frontend.reset(cfg)
        self._ema_rate = [60.0] * cfg.num_ues

    def select_grants(
        self,
        batch: int,
        cut_ns: int,
        ledger: HeteroVQLedger,
        channel: InFCorrelatedChannel,
        cfg: CellConfig,
    ) -> List[GrantSpec]:
        if len(self._ema_rate) != cfg.num_ues:
            self.reset(cfg)
        q_rc, v_t, r_hard_vec, _, link_stress = self.calibrator.observe_and_update(ledger, cfg)
        self.frontend.pre_select_update(batch, cut_ns, ledger, channel, cfg, q_rc, self.calibrator.last_excess_bler)
        elig = ledger.eligible_ues(batch, set())
        if not elig:
            self.frontend.post_select_commit(batch, cut_ns, [], {}, ledger, cfg)
            self.calibrator.commit_observation([], ledger)
            return []

        oc = self.oarc_cfg
        v_scale = v_t / max(1e-6, oc.v_max)
        fresh_flags: Dict[int, bool] = {}
        ue_pre: Dict[int, tuple] = {}
        for u in elig:
            st = ledger.ues[u]
            est_b, _ = st.estimate()
            if est_b <= 0:
                continue
            m_now = channel.public_mcs(u, batch)
            rem_ms = st.estimated_remaining_ns(cut_ns) / float(MS)
            if st.spec.is_periodic and st.spec.is_protected_sla:
                uncomp, needs_u0 = multibatch_mean_capacity_feasibility(u, batch, cut_ns, ledger, channel, cfg)
                is_fresh = self.frontend.is_fresh_tscai(u, rem_ms, ledger)
                fresh_flags[u] = is_fresh
                drift_act = self.frontend.drift_slot_action(u, is_fresh)
                ct = (
                    lex_cbf_tier_for_budget(self.calibrator._allowed_budget[u], st.public_missed_periods, r_hard_vec[u])
                    if (r_hard_vec[u] >= 0 and not uncomp)
                    else 0
                )
            else:
                uncomp, needs_u0, drift_act, ct = False, False, 0, 0
                fresh_flags[u] = False
            ue_pre[u] = (est_b, m_now, rem_ms, uncomp, needs_u0, ct, drift_act)

        chosen_full: List[Tuple[int, int, int]] = []
        used: set[int] = set()
        free = [cfg.channel.prbs_per_slot, cfg.channel.prbs_per_slot]
        cnt = [0, 0]
        served_b: Dict[int, int] = {}
        for _ in range(cfg.channel.max_grants_per_batch):
            best_key: Tuple = (0, 0, 0, 0, 0.0, 0, -1e9)
            best_pick = None
            for pos in (0, 1):
                if cnt[pos] >= cfg.channel.max_grants_per_slot or free[pos] <= 0:
                    continue
                for u, (est_b, m_now, rem_ms, uncomp, needs_u0, ct, drift_act) in ue_pre.items():
                    if u in used or drift_act == 2 or (drift_act == 1 and pos == 0):
                        continue
                    w = channel.min_width_for_bytes(m_now, est_b, free[pos])
                    cap_b = channel.width_table(m_now)[w]
                    if w <= 0 or cap_b <= 0:
                        continue
                    st = ledger.ues[u]
                    fin = cap_b >= est_b
                    dl_ms = max(5.0, st.nominal_deadline_ns / float(MS))
                    hol_wait_ms = max(0.5, dl_ms - rem_ms)
                    inst_rate = channel.width_table(m_now)[min(10, cfg.channel.prbs_per_slot)] / float(min(10, cfg.channel.prbs_per_slot))
                    pf_ratio = inst_rate / max(8.0, self._ema_rate[u])
                    if st.spec.is_protected_sla and st.spec.is_periodic:
                        if uncomp or (pos == 1 and needs_u0):
                            continue
                        delta_u = max(0.005, self.calibrator._eps_nom[u] if u < len(self.calibrator._eps_nom) else 0.02)
                        a_u = -math.log(delta_u) / dl_ms
                        q_boost = 1.0 + self.w_q_buf * q_rc[u]
                        slot_g = (1.0 if pos == 0 else 0.78) if fin else (1.0 if pos == 1 else 0.85)
                        sc = a_u * q_boost * (hol_wait_ms + 2.5) * pf_ratio * slot_g - self.prb_pen * w
                        if ct > 0:
                            crit_u0_emerg = 1 if (pos == 0 and needs_u0) else 0
                            cliff_emerg = 1 if ct == 3 else 0
                            harq_trigger = link_stress or (oc.enable_cliff_phys and ct == 3)
                            tight_harq_u0 = (
                                1
                                if (oc.enable_harq_u0 and harq_trigger and pos == 0 and fin and st.nominal_deadline_ns <= 20 * MS)
                                else 0
                            )
                            slot_pref = 1 if ((pos == 0 and fin) or (pos == 1 and not fin)) else 0
                            key: Tuple = (1, crit_u0_emerg, cliff_emerg, tight_harq_u0, -round(rem_ms, 2), slot_pref, sc + 0.1 * ct)
                        else:
                            key = (0, 0, 0, 0, 0.0, 0, sc)
                    else:
                        if fin and rem_ms < (4.65 if pos == 0 else 9.65):
                            continue
                        a_async = (-math.log(0.25) / dl_ms) * self.async_scale * v_scale
                        slot_g = 1.0 if pos == 0 else 0.85
                        sc = (
                            a_async
                            * (hol_wait_ms + 3.0)
                            * pf_ratio
                            * slot_g
                            * (0.4 + 0.6 * min(1.0, cap_b / float(max(1, est_b))))
                            - self.prb_pen * w
                        )
                        key = (0, 0, 0, 0, 0.0, 0, sc)
                    if key > best_key:
                        best_key = key
                        best_pick = (u, pos, w, cap_b, min(est_b, cap_b))
            if best_pick is None:
                break
            u, pos, w, cap_b, sb = best_pick
            chosen_full.append((u, pos, cap_b))
            used.add(u)
            cnt[pos] += 1
            free[pos] -= w
            served_b[u] = sb

        for u in range(cfg.num_ues):
            got = float(served_b.get(u, 0))
            self._ema_rate[u] = (1.0 - self.pf_beta) * self._ema_rate[u] + self.pf_beta * got

        self.frontend.post_select_commit(batch, cut_ns, chosen_full, fresh_flags, ledger, cfg)
        plan = order_slot_grants_general([u for u, p, _ in chosen_full if p == 0], 0, batch, ledger, channel, cfg) + order_slot_grants_general(
            [u for u, p, _ in chosen_full if p == 1], 1, batch, ledger, channel, cfg
        )
        self.calibrator.commit_observation(plan, ledger)
        return plan


# ---------------------------------------------------------------------------
# 7. Multi-Regime Non-BLER TSCAI Phase-Drift Sweep Builder (`P1-7`)
# ---------------------------------------------------------------------------

def build_tscai_drift_sweep_messages(
    split: str,
    ep: int,
    cfg: CellConfig,
    drift_us: int,
    jitter_us: int = 0,
    drift_lo_ms: int = 1_500,
    drift_hi_ms: int = 3_500,
    drifted_ues: Sequence[int] = (0, 1, 4, 5),
) -> List[AppMessage]:
    """Parameterized strictly non-BLER periodic BAT clock-drift generator (zero radio BLER change!).

    Supports negative skew (`-2000 us`), small positive (`+2000 us`), slot-straddling (`+4150 us`),
    cross-batch (`+6000 us`), per-cycle random jitter (`jitter_us > 0`), and mid-episode recovery
    (`drift_hi_ms < 5000`).
    """
    base_msgs = generate_workload(split, ep, cfg)
    d_set = set(drifted_ues)
    d_lo = int(drift_lo_ms) * MS
    d_hi = int(drift_hi_ms) * MS
    base_d_ns = int(drift_us) * US
    jit_ns = max(0, int(jitter_us)) * US
    ns_tag = f"hetero_vq_tscai_sweep_{split}_{drift_us}_{jitter_us}"

    items: List[Tuple[int, int, str, int, int, int]] = []
    for m in base_msgs:
        bn = m.born_ns
        dl = m.due_ns - m.born_ns
        if m.ue in d_set and d_lo <= bn < d_hi:
            j = 0
            if jit_ns > 0:
                u = keyed_u01(ns_tag, ep, "jit", m.ue, m.seq_in_ue)
                j = int(round((2.0 * u - 1.0) * jit_ns))
            bn = max(0, min(cfg.episode_duration_ns - 1, bn + base_d_ns + j))
        items.append((bn, m.ue, m.class_name, m.seq_in_ue, m.app_bytes, bn + dl))
    items.sort(key=lambda x: (x[0], x[1], x[3]))
    return [
        AppMessage(msg_id=idx, ue=ue, class_name=cn, seq_in_ue=sq, born_ns=bn, due_ns=dn, app_bytes=ab)
        for idx, (bn, ue, cn, sq, ab, dn) in enumerate(items)
    ]
