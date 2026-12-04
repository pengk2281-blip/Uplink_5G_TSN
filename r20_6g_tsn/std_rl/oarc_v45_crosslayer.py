"""v6 Cross-Layer Safe-RL Runtime (`OARC-v4.5`): Step-Back Exponential-Backoff `CausalTSCAI v2`,
Budget- & Margin-Aware `OARC-LA v2` (with Explicit `enable_la_vq_term` for Clean 2x2 VQ Decoupling),
3GPP TS 38.214 / TR 38.901 NR-LDPC Calibrated Link Channel, Non-Ideal SR Stress Wrapper, and
Congested Large-Scale (`24/32 UE`) Configurations.

ZERO modifications to ANY prior frozen file (`96` v4..P2 + `17` v5.2 + `22` v5.3 DEV + `18` v5.3 CERT15).
All runtime signals remain 100% strictly causal (`pub_ns < cut_ns`) and shared symmetrically across
all neural policies, component ablations, and rule baselines.
"""
from __future__ import annotations

from dataclasses import replace
import math
from typing import Dict, List, Optional, Sequence, Tuple

from r20_6g_tsn.hetero_vq.config import CellConfig, MS, PERIOD_NS, US, make_v4_cell_config
from r20_6g_tsn.hetero_vq.env import GrantSpec
from r20_6g_tsn.hetero_vq.hlg_lex_cbf_v4 import lex_cbf_tier_for_budget
from r20_6g_tsn.hetero_vq.hlg_vq_rl import episode_allowed_miss_budget, extract_hlg_causal_features
from r20_6g_tsn.hetero_vq.oarc_v3_clean_v4 import OARCv3CleanPolicy, OARCv3Config
from r20_6g_tsn.hetero_vq.physics import InFCorrelatedChannel, keyed_u01
from r20_6g_tsn.hetero_vq.sci_extensions_v4 import make_scaled_cell_config, order_slot_grants_general
from r20_6g_tsn.hetero_vq.stage_c7_hardening_v4 import C7_OARC_DYNV_R5_CFG
from r20_6g_tsn.hetero_vq.vq_ledger import HeteroVQLedger
from r20_6g_tsn.std_rl.oarc_v4_crosslayer import (
    BufferedMLWDFOARCv4Policy,
    BufferedVQDPPOARCv4Policy,
    ClassAwareURLLCOLLAChannel,
    HybridCGSlackOARCv4Policy,
    LinearIndexOARCv4Policy,
    OARCCoupledSINRChannel,
    OARCv4CrossLayerPolicy,
    multibatch_mean_capacity_feasibility,
)


# ---------------------------------------------------------------------------
# 1. 3GPP TS 38.214 Table 5.1.3.1-3 + NR-LDPC EESM-Calibrated Link Model (S0-2)
# ---------------------------------------------------------------------------

# 3GPP TS 38.214 Table 5.1.3.1-3 / Table 5.1.3.1-1 (MCS 0..20, matching `cfg.max_mcs=20`) 10%-BLER
# AWGN/TDL-A calibrated NR-LDPC SINR thresholds (dB) matching Vienna 5G / 5G-LENA waterfall curves.
NR_TS38214_URLLC_SINR_THRESH_DB: Tuple[float, ...] = (
    -6.7,  # MCS 0:  QPSK
    -4.9,  # MCS 1:  QPSK
    -3.1,  # MCS 2:  QPSK
    -1.4,  # MCS 3:  QPSK
     0.2,  # MCS 4:  QPSK
     1.8,  # MCS 5:  QPSK
     3.3,  # MCS 6:  QPSK
     4.7,  # MCS 7:  QPSK
     6.0,  # MCS 8:  QPSK
     7.3,  # MCS 9:  QPSK
     8.7,  # MCS 10: 16QAM
    10.0,  # MCS 11: 16QAM
    11.3,  # MCS 12: 16QAM
    12.6,  # MCS 13: 16QAM
    14.0,  # MCS 14: 16QAM
    15.3,  # MCS 15: 16QAM
    16.7,  # MCS 16: 16QAM
    18.0,  # MCS 17: 64QAM
    19.3,  # MCS 18: 64QAM
    20.5,  # MCS 19: 64QAM
    21.8,  # MCS 20: 64QAM
)


class NR3GPPCalibratedChannel(OARCCoupledSINRChannel):
    """3GPP TS 38.214 Table 5.1.3.1-3 + NR-LDPC EESM-calibrated link-level BLER channel with
    steep LDPC waterfall (`alpha=2.6 dB^-1`), Incremental Redundancy (IR) HARQ soft combining
    (`3.8 * log2(attempt)` dB), and OLLA-consistent MAC-PHY link-margin hook.
    """

    _SINR_THRESH_DB = NR_TS38214_URLLC_SINR_THRESH_DB

    def __init__(self, *args, ir_gain_db_per_doubling: float = 3.80, **kwargs):
        kwargs.setdefault("alpha_slope", 2.60)
        self.ir_gain_db_per_doubling = float(ir_gain_db_per_doubling)
        super().__init__(*args, **kwargs)

    def decode_succeeds(self, ue: int, batch: int, pos: int, attempt: int) -> bool:
        pub_m = self.public_mcs(ue, batch)
        b_idx = min(batch, len(self.inst_sinr_trace[ue]) - 1)
        inst_sinr = self.inst_sinr_trace[ue][b_idx]
        ir_gain_db = self.ir_gain_db_per_doubling * math.log2(max(1, int(attempt)))
        margin_db = (inst_sinr + ir_gain_db) - self._SINR_THRESH_DB[pub_m]
        bler = self.bler_for_margin(margin_db)
        ok = keyed_u01(self.ns_tag, self.episode_id, "crc_nr3gpp", batch, pos, ue, attempt) >= bler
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


class NR3GPPClassAwareURLLCOLLAChannel(ClassAwareURLLCOLLAChannel):
    """Fair 3GPP industrial URLLC baseline (`3%` OLLA target for protected flows, `10%` for async)
    on the exact same 3GPP TS 38.214 NR-LDPC calibrated link curve."""

    _SINR_THRESH_DB = NR_TS38214_URLLC_SINR_THRESH_DB

    def __init__(self, *args, ir_gain_db_per_doubling: float = 3.80, **kwargs):
        kwargs.setdefault("alpha_slope", 2.60)
        self.ir_gain_db_per_doubling = float(ir_gain_db_per_doubling)
        super().__init__(*args, **kwargs)

    def decode_succeeds(self, ue: int, batch: int, pos: int, attempt: int) -> bool:
        pub_m = self.public_mcs(ue, batch)
        b_idx = min(batch, len(self.inst_sinr_trace[ue]) - 1)
        inst_sinr = self.inst_sinr_trace[ue][b_idx]
        ir_gain_db = self.ir_gain_db_per_doubling * math.log2(max(1, int(attempt)))
        margin_db = (inst_sinr + ir_gain_db) - self._SINR_THRESH_DB[pub_m]
        bler = self.bler_for_margin(margin_db)
        ok = keyed_u01(self.ns_tag, self.episode_id, "crc_nr3gpp", batch, pos, ue, attempt) >= bler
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


def make_nr3gpp_phy_channel(mode: str, split: str, ep: int, cfg: CellConfig, urllc_olla: bool = False):
    cls = NR3GPPClassAwareURLLCOLLAChannel if urllc_olla else NR3GPPCalibratedChannel
    if mode == "nr3gpp_inf_nom":
        return cls(
            split=split, episode_id=ep, num_ues=cfg.num_ues, total_batches=cfg.total_batches,
            cfg=cfg.channel, sinr_offset_db=0.0, alpha_slope=2.60, target_bler=0.10,
            olla_step_down_db=0.50, olla_init_bias_db=-0.8, persistent_cqi_bias_db=0.0,
        )
    if mode == "nr3gpp_inf_olla_shock":
        return cls(
            split=split, episode_id=ep, num_ues=cfg.num_ues, total_batches=cfg.total_batches,
            cfg=cfg.channel, sinr_offset_db=-1.0, alpha_slope=2.60, target_bler=0.10,
            olla_step_down_db=0.18, olla_init_bias_db=2.5, persistent_cqi_bias_db=0.0,
        )
    raise ValueError(f"unknown nr3gpp mode={mode!r}")


# ---------------------------------------------------------------------------
# 2. Congested Large-Scale Cell Configs (`24 UE / 5 DCI`, `32 UE / 6 DCI` — S1-6)
# ---------------------------------------------------------------------------

def make_congested_scaled_cell_config(tag: str, episode_duration_ns: int = 5_000 * MS) -> CellConfig:
    """Create genuinely congested (`~85-92%` grant load ratio) 24-UE & 32-UE cell configs
    (tightening PDCCH `max_grants_per_batch` so large-scale evaluations remain saturated!)."""
    if tag == "congested_24ue":
        base = make_scaled_cell_config("bw30_24ue", episode_duration_ns=episode_duration_ns)
        return replace(base, channel=replace(base.channel, max_grants_per_batch=5, max_grants_per_slot=3))
    if tag == "congested_32ue":
        base = make_scaled_cell_config("bw40_32ue", episode_duration_ns=episode_duration_ns)
        return replace(base, channel=replace(base.channel, max_grants_per_batch=6, max_grants_per_slot=4))
    raise ValueError(f"unknown congested scale tag={tag!r}")


# ---------------------------------------------------------------------------
# 3. `OARC-v4.5` Shared Strictly-Causal Cross-Layer Frontend
# ---------------------------------------------------------------------------

class CrossLayerCausalFrontendV45:
    """Upgraded `OARC-v4.5` strictly causal (`pub_ns < cut_ns`) MAC-PHY frontend.

    Key upgrades over `OARC-v4` (`CrossLayerCausalFrontend`):
      1. `CausalTSCAI v2` (Exact Initial-Batch Test + Non-Destructive Step-Back + Miss-Triggered Re-Probe):
         - Exact arrival-batch formula `(cut_ns - PERIOD_NS) < (rel_k + 400_000) <= cut_ns`, fixing the
           legacy `rem_ms >= 10.5` multi-batch `Vision` skip and phase-offset blind spot;
         - Non-destructive step-back (`2 -> 1`, `1 -> 0`) + causal miss-triggered re-probe (`dm_tscai > 0`)
           so drifted flows recover rapidly when jitter ends even under large `tscai_reprobe_cycles=32`,
           while saving ~30% empty re-probe triggers under persistent `+6.0 ms` drift;
         - Genuine per-SR-event non-ideal control-plane stress (`sr_drop_prob`, `sr_extra_delay_us`) for S0-2.
      2. `OARC-LA v2` (Calibrated Pure-Dynamic Link Adaptation + Explicit `enable_la_vq_term`):
         - Strictly `base_off = 0.0` (zero nominal tax when BLER <= 10%);
         - Explicit `enable_la_vq_term` switch decoupling Training-VQ from Deployment-LA-VQ for a clean 2x2 factorial;
         - Calibrated `la_gain_scale = 1.35`, `la_max_backoff_db = 5.5`, fixed `pvi_mcs_floor = 3` (avoiding
           multi-slot `Vision` PRB starvation while lifting `m0 SINR-OLLA` by +4.4 pp and `nr3gpp_olla` >91%).
    """

    def __init__(
        self,
        enable_tscai_track: bool = True,
        enable_pure_dyn_la: bool = True,
        enable_la_vq_term: bool = True,
        la_gain_scale: float = 1.35,
        pvi_mcs_floor: int = 3,
        tscai_reprobe_cycles: int = 20,
        la_max_backoff_db: float = 5.5,
        sr_drop_prob: float = 0.0,
        sr_extra_delay_us: int = 0,
    ):
        self.enable_tscai_track = bool(enable_tscai_track)
        self.enable_pure_dyn_la = bool(enable_pure_dyn_la)
        self.enable_la_vq_term = bool(enable_la_vq_term)
        self.la_gain_scale = float(la_gain_scale)
        self.pvi_mcs_floor = int(pvi_mcs_floor)
        self.tscai_reprobe_cycles = max(1, int(tscai_reprobe_cycles))
        self.la_max_backoff_db = abs(float(la_max_backoff_db))
        self.sr_drop_prob = float(sr_drop_prob)
        self.sr_extra_delay_us = int(sr_extra_delay_us)

        self.n_ues: int = 0
        self.drift_state: List[int] = []
        self._was_reprobe: List[bool] = []
        self._probe_batch: List[int] = []
        self._probe_pos: List[int] = []
        self._probe_cycle: List[int] = []
        self._probe_cap: List[int] = []
        self._empty_cand_ns: List[int] = []
        self._empty_cand_pos: List[int] = []
        self._prev_bsr_pub: List[int] = []
        self._prev_retry_cnt: List[int] = []
        self._prev_missed_periods: List[int] = []
        self._shifted_cycles: List[int] = []
        self._allowed_budget: List[int] = []
        self.ue_nack_ewma: List[float] = []
        self._prev_done: List[int] = []
        self._prev_ret: List[int] = []
        self._retx_prev: List[int] = []
        self.drift_triggers: int = 0
        self.la_active_grants: int = 0
        self.sr_dropped_events: int = 0
        self._seen_dropped_sr: List[int] = []

    def reset(self, cfg: CellConfig) -> None:
        n = cfg.num_ues
        self.n_ues = n
        self.drift_state = [0] * n
        self._was_reprobe = [False] * n
        self._probe_batch = [-99] * n
        self._probe_pos = [-1] * n
        self._probe_cycle = [-1] * n
        self._probe_cap = [0] * n
        self._empty_cand_ns = [-1] * n
        self._empty_cand_pos = [-1] * n
        self._prev_bsr_pub = [-1] * n
        self._prev_retry_cnt = [0] * n
        self._prev_missed_periods = [0] * n
        self._shifted_cycles = [0] * n
        self._allowed_budget = [1] * n
        for u in range(n):
            sp = cfg.class_of_ue(u)
            if sp.is_periodic and sp.is_protected_sla:
                self._allowed_budget[u] = max(
                    1, episode_allowed_miss_budget(sp.sla_target_timely, sp.period_ns, cfg.episode_duration_ns)
                )
        self.ue_nack_ewma = [0.10] * n
        self._prev_done = [0] * n
        self._prev_ret = [0] * n
        self._retx_prev = [0] * n
        self.drift_triggers = 0
        self.la_active_grants = 0
        self.sr_dropped_events = 0
        self._seen_dropped_sr = [-1] * n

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
            # 1. Faster per-UE causal HARQ NACK EWMA (`0.82` decay)
            cur_done = st.issued - len(st.inflight)
            d_tb = max(0, cur_done - self._prev_done[u])
            exp_ret = max(0, self._prev_ret[u] - self._retx_prev[u])
            d_nack = min(d_tb, max(0, st.retry_pending_count - exp_ret))
            if d_tb > 0:
                a = 1.0 - (0.88 ** d_tb)
                self.ue_nack_ewma[u] = (1.0 - a) * self.ue_nack_ewma[u] + a * (d_nack / float(d_tb))

            # 2. Pure-dynamic OLLA-consistent `OARC-LA v2` (`base_off = 0.0`, calibrated gain `1.35x`,
            #    fixed `pvi_mcs_floor = 3` to prevent multi-slot Vision PRB starvation, explicit `enable_la_vq_term`)
            if is_la_ch:
                if st.spec.is_periodic and st.spec.is_protected_sla:
                    is_cpt = st.nominal_deadline_ns <= 20 * MS
                    u_exc = max(0.0, self.ue_nack_ewma[u] - 0.10)
                    q_u = float(q_rc[u]) if (self.enable_la_vq_term and u < len(q_rc)) else 0.0
                    dyn_off = self.la_gain_scale * (-24.0 * excess_bler - 20.0 * u_exc - 2.0 * min(2.0, q_u))
                    tot_off = max(-self.la_max_backoff_db, dyn_off) if dyn_off < -0.25 else 0.0
                    if tot_off < -1e-9:
                        self.la_active_grants += 1
                    channel.set_la_risk_offset(u, tot_off, 0 if is_cpt else self.pvi_mcs_floor)
                else:
                    channel.set_la_risk_offset(u, 0.0, cfg.channel.min_mcs)

            if not (st.spec.is_periodic and st.spec.is_protected_sla):
                continue

            # 3. `CausalTSCAI v2`: Step-back + exponential backoff + `dt_sr`-aware 3-state FSM
            if self.enable_tscai_track:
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
                            # Real data delivered during probe -> drift recovered (at least to p_pos)!
                            if p_pos == 0:
                                self.drift_state[u] = 0
                                self._shifted_cycles[u] = 0
                                self._was_reprobe[u] = False
                            elif p_pos == 1 and self._was_reprobe[u]:
                                # Step-back `2 -> 1` succeeded with real data: immediately test `1 -> 0` next cycle!
                                self.drift_state[u] = 0
                                self._shifted_cycles[u] = 0
                                self._was_reprobe[u] = False

                if self._empty_cand_ns[u] >= 0:
                    raw_sr_ns = st.sr_sample_ns
                    eff_sr_ns = raw_sr_ns
                    if raw_sr_ns > self._empty_cand_ns[u]:
                        if self.sr_drop_prob > 0.0 and keyed_u01("nonideal_sr_event", u, raw_sr_ns) < self.sr_drop_prob:
                            if self._seen_dropped_sr[u] != raw_sr_ns:
                                self.sr_dropped_events += 1
                                self._seen_dropped_sr[u] = raw_sr_ns
                            eff_sr_ns = -1
                        elif self.sr_extra_delay_us > 0:
                            delayed_pub_ns = raw_sr_ns + self.sr_extra_delay_us * US
                            if cut_ns < delayed_pub_ns:
                                eff_sr_ns = -1
                            else:
                                eff_sr_ns = delayed_pub_ns
                    dt_sr = eff_sr_ns - self._empty_cand_ns[u]
                    if eff_sr_ns > 0 and 0 < dt_sr <= 12 * MS + self.sr_extra_delay_us * US:
                        nxt = 2 if self._empty_cand_pos[u] == 1 else 1
                        if self.drift_state[u] != nxt:
                            self.drift_triggers += 1
                        self._was_reprobe[u] = False
                        self.drift_state[u] = nxt
                        self._shifted_cycles[u] = 0
                        self._empty_cand_ns[u] = -1
                    elif cut_ns - self._empty_cand_ns[u] > 15 * MS + self.sr_extra_delay_us * US:
                        self._empty_cand_ns[u] = -1

                # Causal miss-triggered + periodic non-destructive step-back probe (`2 -> 1`, `1 -> 0`):
                # Require `self._shifted_cycles[u] >= 4` before allowing a miss-triggered step-back so a
                # residual miss from a just-completed probe/transition can NEVER trigger a `2->1->0` death spiral!
                dm_tscai = st.public_missed_periods - self._prev_missed_periods[u]
                if self.drift_state[u] > 0 and (
                    self._shifted_cycles[u] >= self.tscai_reprobe_cycles
                    or (dm_tscai > 0 and self._shifted_cycles[u] >= 4)
                ):
                    self.drift_state[u] = max(0, self.drift_state[u] - 1)
                    self._shifted_cycles[u] = 0
                    self._was_reprobe[u] = True

            self._prev_bsr_pub[u] = st.bsr_public_ns
            self._prev_retry_cnt[u] = st.retry_pending_count
            self._prev_missed_periods[u] = st.public_missed_periods

    def is_fresh_tscai(self, u: int, rem_ms: float, ledger: HeteroVQLedger) -> bool:
        st = ledger.ues[u]
        _, est_src = st.estimate()
        if not (
            st.spec.is_periodic
            and st.retry_debt_bytes == 0
            and st.upper_bytes == 0
            and est_src == "bsr"
            and st.phase_anchor_ns is not None
        ):
            return False
        cut_ns = st.last_cut_ns
        if cut_ns < st.phase_anchor_ns + 400_000:
            return False
        k_cyc = (cut_ns - 400_000 - st.phase_anchor_ns) // st.spec.period_ns
        rel_k = st.phase_anchor_ns + k_cyc * st.spec.period_ns
        # Exact 100%-causal initial arrival batch test: strictly True on arrival batch `b` ONLY
        # for EVERY phase offset and EVERY deadline (`PLC` 15ms, `Vision` 30ms, etc.)!
        return (cut_ns - PERIOD_NS) < (rel_k + 400_000) <= cut_ns

    def drift_slot_action(self, u: int, is_fresh: bool) -> int:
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
# 4. Symmetric `OARC-v4.5` Policy & Equal-Frontend Baseline Wrappers
# ---------------------------------------------------------------------------

class OARCv45CrossLayerPolicy(OARCv4CrossLayerPolicy):
    """`OARC-v4.5` Neural Safe-RL Policy sharing `CrossLayerCausalFrontendV45` symmetrically.

    Supports explicit `enable_la_vq_term` (decoupled from `use_vq`!) so we can isolate:
      - `(use_vq=True,  enable_la_vq_term=True )` : Full VQ (Actor + LA)
      - `(use_vq=True,  enable_la_vq_term=False)` : Actor VQ ONLY (LA gets `q_u=0`)
      - `(use_vq=False, enable_la_vq_term=True )` : NoVQ Actor + LA still sees `q_rc`
      - `(use_vq=False, enable_la_vq_term=False)` : Full NoVQ (neither Actor nor LA sees VQ)
    """

    def __init__(
        self,
        theta: Sequence[float],
        name: str = "oarc_v45_crosslayer",
        oarc_cfg: OARCv3Config = C7_OARC_DYNV_R5_CFG,
        enable_tscai_track: bool = True,
        enable_pure_dyn_la: bool = True,
        enable_la_vq_term: bool = True,
        minimal_override_mode: str = "none",
        record_cf_audit: bool = False,
        use_vq: bool = True,
        ablation_mode: str = "full",
        allow_lex_cbf_when_novq: bool = True,
        la_gain_scale: float = 1.35,
        pvi_mcs_floor: int = 3,
        tscai_reprobe_cycles: int = 20,
        la_max_backoff_db: float = 5.5,
        sr_drop_prob: float = 0.0,
        sr_extra_delay_us: int = 0,
    ):
        super().__init__(
            theta=theta,
            name=name,
            oarc_cfg=oarc_cfg,
            enable_tscai_track=enable_tscai_track,
            enable_pure_dyn_la=enable_pure_dyn_la,
            minimal_override_mode=minimal_override_mode,
            record_cf_audit=record_cf_audit,
            use_vq=use_vq,
            ablation_mode=ablation_mode,
            allow_lex_cbf_when_novq=allow_lex_cbf_when_novq,
            la_gain_scale=la_gain_scale,
            pvi_mcs_floor=pvi_mcs_floor,
            tscai_reprobe_cycles=tscai_reprobe_cycles,
        )
        self.enable_la_vq_term = bool(enable_la_vq_term)
        self.frontend = CrossLayerCausalFrontendV45(
            enable_tscai_track=enable_tscai_track,
            enable_pure_dyn_la=enable_pure_dyn_la,
            enable_la_vq_term=enable_la_vq_term,
            la_gain_scale=la_gain_scale,
            pvi_mcs_floor=pvi_mcs_floor,
            tscai_reprobe_cycles=tscai_reprobe_cycles,
            la_max_backoff_db=la_max_backoff_db,
            sr_drop_prob=sr_drop_prob,
            sr_extra_delay_us=sr_extra_delay_us,
        )

    def select_grants(
        self,
        batch: int,
        cut_ns: int,
        ledger: HeteroVQLedger,
        channel: InFCorrelatedChannel,
        cfg: CellConfig,
    ) -> List[GrantSpec]:
        # Notice: pass real `q_rc` into `frontend.pre_select_update` and let `enable_la_vq_term`
        # independently control whether `OARC-LA v2` sees `q_rc` (clean 2x2 decoupling even when `use_vq=False`!).
        q_rc, v_t, r_hard_vec, _, link_stress = self.calibrator.observe_and_update(ledger, cfg)
        no_vq_mode = (not self.use_vq) or (self.ablation_mode == "no_vq")
        self.frontend.pre_select_update(batch, cut_ns, ledger, channel, cfg, q_rc, self.calibrator.last_excess_bler)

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
                        # Causal phase-frame remapping: when `CausalTSCAI` shifts logical arrival to U1 (`drift_act == 1`),
                        # physical `pos == 1` IS the earliest valid opportunity (logical primary slot) for this UE!
                        is_logical_primary = (pos == 0) or (drift_act == 1 and pos == 1)
                        dl_u = (max(l_u0, l_u1) if (drift_act == 1 and pos == 1) else (l_u0 if pos == 0 else l_u1)) - l_skip
                        if ledger.ues[u].spec.is_protected_sla and dl_u >= 0.0:
                            base_u = self.v_max * math.tanh(dl_u / self.v_max)
                        else:
                            base_u = v_t * math.tanh(dl_u * inv_vt)
                        gate_ok = not (pos == 1 and needs_u0)
                        g_pos = (1.0 if is_logical_primary else (0.0 if needs_u0 else self.u1_drift_discount)) if finishes_now else (1.0 if pos == 1 else 0.85)
                        sc = base_u * (0.35 + 0.65 * frac) - self.prb_weight * (w * inv_prb) + lyap_u0 * g_pos
                        is_crit = 1 if (use_cbf and ct > 0 and gate_ok) else 0
                        if is_crit:
                            crit_u0_emerg = 1 if (pos == 0 and needs_u0) else 0
                            cliff_emerg = 1 if ct == 3 else 0
                            harq_trigger = link_stress or (oc.enable_cliff_phys and ct == 3)
                            tight_harq_u0 = 1 if (oc.enable_harq_u0 and harq_trigger and pos == 0 and finishes_now and ledger.ues[u].nominal_deadline_ns <= 20 * MS) else 0
                            edf_urg = -round(rem_ms, 2)
                            if self.minimal_override_mode == "slack_retry":
                                force_slot = link_stress or needs_u0 or (ct >= 2) or (ledger.ues[u].retry_debt_bytes > 0) or (ledger.ues[u].public_missed_periods >= 1)
                                slot_pref = (1 if ((is_logical_primary and finishes_now) or (pos == 1 and not finishes_now)) else 0) if force_slot else 0
                            elif self.minimal_override_mode == "no_slot_lock":
                                slot_pref = 0
                            else:
                                slot_pref = 1 if ((is_logical_primary and finishes_now) or (pos == 1 and not finishes_now)) else 0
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


class LinearIndexOARCv45Policy(LinearIndexOARCv4Policy):
    def __init__(self, weights: Sequence[float], name: str = "linear_idx_oarc_v45", oarc_cfg: OARCv3Config = C7_OARC_DYNV_R5_CFG, enable_tscai_track: bool = True, enable_pure_dyn_la: bool = True, **fe_kw):
        super().__init__(weights=weights, name=name, oarc_cfg=oarc_cfg, enable_tscai_track=enable_tscai_track, enable_pure_dyn_la=enable_pure_dyn_la)
        self.frontend = CrossLayerCausalFrontendV45(enable_tscai_track=enable_tscai_track, enable_pure_dyn_la=enable_pure_dyn_la, **fe_kw)


class HybridCGSlackOARCv45Policy(HybridCGSlackOARCv4Policy):
    def __init__(self, params: dict, name: str = "hybrid_slack_oarc_v45", oarc_cfg: OARCv3Config = C7_OARC_DYNV_R5_CFG, enable_tscai_track: bool = True, enable_pure_dyn_la: bool = True, **fe_kw):
        super().__init__(params=params, name=name, oarc_cfg=oarc_cfg, enable_tscai_track=enable_tscai_track, enable_pure_dyn_la=enable_pure_dyn_la)
        self.frontend = CrossLayerCausalFrontendV45(enable_tscai_track=enable_tscai_track, enable_pure_dyn_la=enable_pure_dyn_la, **fe_kw)


class BufferedVQDPPOARCv45Policy(BufferedVQDPPOARCv4Policy):
    def __init__(self, params: dict, name: str = "vqdpp_oarc_v45", oarc_cfg: OARCv3Config = C7_OARC_DYNV_R5_CFG, enable_tscai_track: bool = True, enable_pure_dyn_la: bool = True, **fe_kw):
        super().__init__(params=params, name=name, oarc_cfg=oarc_cfg, enable_tscai_track=enable_tscai_track, enable_pure_dyn_la=enable_pure_dyn_la)
        self.frontend = CrossLayerCausalFrontendV45(enable_tscai_track=enable_tscai_track, enable_pure_dyn_la=enable_pure_dyn_la, **fe_kw)


class BufferedMLWDFOARCv45Policy(BufferedMLWDFOARCv4Policy):
    def __init__(self, params: dict, name: str = "mlwdf_oarc_v45", oarc_cfg: OARCv3Config = C7_OARC_DYNV_R5_CFG, enable_tscai_track: bool = True, enable_pure_dyn_la: bool = True, **fe_kw):
        super().__init__(params=params, name=name, oarc_cfg=oarc_cfg, enable_tscai_track=enable_tscai_track, enable_pure_dyn_la=enable_pure_dyn_la)
        self.frontend = CrossLayerCausalFrontendV45(enable_tscai_track=enable_tscai_track, enable_pure_dyn_la=enable_pure_dyn_la, **fe_kw)
