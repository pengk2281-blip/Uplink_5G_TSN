"""P1-3 & P1-4 Study: Continuous SINR-Margin BLER + Real OLLA, PDCCH 4/6/8 DCI, 5-Level Load Sweep & Non-BLER Shocks.

ZERO edits to any of the `83/83` prior frozen SHA-256 locked files (`v4`, `v4.5`, `v4.5-audit`, `v4.6`).
ZERO new training; evaluates frozen checkpoints strictly on untouched `DEV [1016..1079]` (`N = 64`, `allow_cert=False`).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
import math
from pathlib import Path
import time
from typing import Dict, List, Optional, Sequence, Tuple

from r20_6g_tsn.hetero_vq.config import (
    CellConfig,
    InFChannelConfig,
    MS,
    PERIOD_NS,
    SeedSplitConfig,
    TrafficClassSpec,
    US,
    V4_CLASSES,
    make_v4_cell_config,
    write_json,
)
from r20_6g_tsn.hetero_vq.env import GrantSpec, run_episode
from r20_6g_tsn.hetero_vq.external_baselines_c6_v4 import CGType1PFBaseline
from r20_6g_tsn.hetero_vq.oarc_v3_clean_v4 import OARCv3CleanPolicy
from r20_6g_tsn.hetero_vq.physics import (
    AppMessage,
    InFCorrelatedChannel,
    generate_workload,
    inf_dl_nlos_path_loss_db,
    keyed_normal,
    keyed_u01,
)
from r20_6g_tsn.hetero_vq.sci_extensions_v4 import order_slot_grants_general
from r20_6g_tsn.hetero_vq.stage_c5_oarc_dynv_closure_v4 import (
    C5_OARC_DYNV_R3_CFG,
    C5_STATIC_R5_CFG,
)
from r20_6g_tsn.hetero_vq.stage_c6_icc_globecom_v4 import _apply_holm_inplace, clustered_paired_bootstrap_es
from r20_6g_tsn.hetero_vq.stage_c7_hardening_v4 import C7_OARC_DYNV_R5_CFG
from r20_6g_tsn.hetero_vq.stage_e3_v4 import E3_SEEDS_10
from r20_6g_tsn.hetero_vq.vq_ledger import HeteroVQLedger
from r20_6g_tsn.std_rl.p1_linear_and_hybrid import (
    HybridCGSlackAwareTunedEDFPolicy,
    HybridCGStrictTunedEDFPolicy,
    LinearIndexOARCPolicy,
)
from r20_6g_tsn.std_rl.p1_mainline_b_backbone import P1B1_BUNDLE
from r20_6g_tsn.std_rl.run_p1_1_2_study import (
    P1_DEV64_EPISODES,
    P1_TRAIN_BUNDLE,
    verify_all_83_prior_locks_untouched,
)


P134_OUT_DIR = Path("r20_6g_tsn/artifacts/p1_3_4_credibility_20261130")
P13_CACHE = P134_OUT_DIR / "p1_3_phy_pdcch_cache.json"
P14_CACHE = P134_OUT_DIR / "p1_4_load_nonbler_cache.json"


# ---------------------------------------------------------------------------
# 1. P1-3A: Continuous SINR-Margin BLER + Chase Combining + Real Closed-Loop OLLA
# ---------------------------------------------------------------------------

class SINRMarginBLERChannel(InFCorrelatedChannel):
    """Link-level-calibrated continuous SINR-margin logistic BLER + physical Chase combining
    + strictly causal closed-loop Outer-Loop Link Adaptation (OLLA).

    Uses the EXACT same 3GPP TR 38.901 InF-DH path-loss and Gauss-Markov (`rho=0.85`)
    instantaneous SINR realization `inst_sinr_db[ue][batch]` as `InFCorrelatedChannel`,
    replacing the flat 10% BLER stub with:
      1. `public_mcs(ue, batch) = _sinr_to_mcs(inst_sinr_db[ue][max(0, batch-1)] + delta_olla[ue])`
      2. `gamma_eff = inst_sinr_db[ue][batch] + 3.0103 * log2(attempt)` (physical Chase combining)
      3. `BLER = 1 / (1 + exp(alpha_slope * (gamma_eff - sinr_thresh(pub_mcs)) + ln(9)))`
         (exact 10.0% BLER at 0 dB margin, smooth LDPC waterfall across SINR margin)
      4. Strictly causal OLLA update on initial TB (`attempt == 1`):
         `delta_olla[ue] -= step_down_db` on NACK, `+= step_down_db * p_target / (1 - p_target)` on ACK,
         taking effect at `batch + 1` (1-batch HARQ feedback lag).
    """

    def __init__(
        self,
        split: str,
        episode_id: int,
        num_ues: int,
        total_batches: int,
        cfg: InFChannelConfig,
        sinr_offset_db: float = 0.0,
        alpha_slope: float = 1.6,
        target_bler: float = 0.10,
        olla_step_down_db: float = 0.50,
        olla_init_bias_db: float = 0.0,
        olla_bias_floor_db: float = -6.0,
        olla_bias_ceil_db: float = 6.0,
        persistent_cqi_bias_db: float = 0.0,
    ):
        self.alpha_slope = float(alpha_slope)
        self.target_bler = float(target_bler)
        self.olla_step_down_db = float(olla_step_down_db)
        self.olla_step_up_db = self.olla_step_down_db * (self.target_bler / max(1e-6, 1.0 - self.target_bler))
        self.olla_init_bias_db = float(olla_init_bias_db)
        self.olla_bias_floor_db = float(olla_bias_floor_db)
        self.olla_bias_ceil_db = float(olla_bias_ceil_db)
        self.persistent_cqi_bias_db = float(persistent_cqi_bias_db)
        self._ln_odds_target = math.log((1.0 - self.target_bler) / max(1e-6, self.target_bler))
        self.inst_sinr_trace: List[List[float]] = []
        self.delta_olla: List[float] = [self.olla_init_bias_db] * num_ues
        # Causal cache of public MCS actually used in the current batch so decode_succeeds
        # evaluates against the exact scheduled MCS and OLLA update only affects batch + 1!
        self._scheduled_mcs: Dict[Tuple[int, int], int] = {}
        # Diagnostics
        self.init_tx_count: int = 0
        self.init_nack_count: int = 0
        self.sum_init_bler: float = 0.0
        self.sum_pub_mcs: int = 0
        self.cnt_pub_mcs: int = 0
        super().__init__(split, episode_id, num_ues, total_batches, cfg, sinr_offset_db=sinr_offset_db)

    def _build_traces(self) -> None:
        rho = self.cfg.temporal_rho
        innovation_scale = math.sqrt(max(0.0, 1.0 - rho * rho))
        self.ue_distances_m = []
        self.ue_mean_sinr_db_list = []
        self.mcs_trace = []
        self.inst_sinr_trace = []
        for ue in range(self.num_ues):
            u_d = keyed_u01(self.ns_tag, self.episode_id, "dist", ue)
            dist_m = 20.0 + 48.0 * u_d
            self.ue_distances_m.append(dist_m)
            pl_db = inf_dl_nlos_path_loss_db(dist_m, 4.0)
            pl_ref = inf_dl_nlos_path_loss_db(40.0, 4.0)
            mean_sinr_db = 9.5 - 0.55 * (pl_db - pl_ref) + self.sinr_offset_db
            self.ue_mean_sinr_db_list.append(mean_sinr_db)

            z = keyed_normal(self.ns_tag, self.episode_id, "z0", ue)
            mcs_row: List[int] = []
            sinr_row: List[float] = []
            for b in range(self.total_batches + 2):
                inst_sinr_db = mean_sinr_db + 4.2 * z
                sinr_row.append(inst_sinr_db)
                mcs_row.append(self._sinr_to_mcs(inst_sinr_db))
                eps = keyed_normal(self.ns_tag, self.episode_id, "innovation", ue, b)
                z = rho * z + innovation_scale * eps
            self.inst_sinr_trace.append(sinr_row)
            self.mcs_trace.append(mcs_row)

    def public_mcs(self, ue: int, batch: int) -> int:
        key = (ue, batch)
        cached = self._scheduled_mcs.get(key)
        if cached is not None:
            return cached
        prev_b = max(0, min(batch - 1, len(self.inst_sinr_trace[ue]) - 1))
        est_sinr = self.inst_sinr_trace[ue][prev_b] + self.delta_olla[ue] + self.persistent_cqi_bias_db
        m = self._sinr_to_mcs(est_sinr)
        self._scheduled_mcs[key] = m
        self.sum_pub_mcs += m
        self.cnt_pub_mcs += 1
        return m

    def bler_for_margin(self, margin_db: float) -> float:
        x = max(-20.0, min(20.0, self.alpha_slope * margin_db + self._ln_odds_target))
        return 1.0 / (1.0 + math.exp(x))

    def decode_succeeds(self, ue: int, batch: int, pos: int, attempt: int) -> bool:
        pub_m = self.public_mcs(ue, batch)
        b_idx = min(batch, len(self.inst_sinr_trace[ue]) - 1)
        inst_sinr = self.inst_sinr_trace[ue][b_idx]
        # Physical Chase combining SNR gain (+3.01 dB per doubling of combined copies)
        chase_gain_db = 3.0103 * math.log2(max(1, int(attempt)))
        margin_db = (inst_sinr + chase_gain_db) - self._SINR_THRESH_DB[pub_m]
        bler = self.bler_for_margin(margin_db)
        u = keyed_u01(self.ns_tag, self.episode_id, "crc", batch, pos, ue, attempt)
        ok = u >= bler

        # Strictly causal closed-loop OLLA update on initial TB (takes effect from batch + 1)
        if attempt <= 1:
            self.init_tx_count += 1
            self.sum_init_bler += bler
            if ok:
                self.delta_olla[ue] = min(self.olla_bias_ceil_db, self.delta_olla[ue] + self.olla_step_up_db)
            else:
                self.init_nack_count += 1
                self.delta_olla[ue] = max(self.olla_bias_floor_db, self.delta_olla[ue] - self.olla_step_down_db)
        return ok


def make_p13_phy_channel(mode: str, split: str, ep: int, cfg: CellConfig) -> SINRMarginBLERChannel:
    if mode == "phy_sinr_bler_nominal":
        return SINRMarginBLERChannel(
            split=split, episode_id=ep, num_ues=cfg.num_ues, total_batches=cfg.total_batches,
            cfg=cfg.channel, sinr_offset_db=0.0, alpha_slope=1.6, target_bler=0.10,
            olla_step_down_db=0.50, olla_init_bias_db=-1.0, persistent_cqi_bias_db=0.0,
        )
    if mode == "phy_sinr_bler_olla_shock":
        # Genuine optimistic OLLA miscalibration (+2.5 dB initial bias, slow convergence 0.18 dB/NACK) + -1.0 dB clutter
        return SINRMarginBLERChannel(
            split=split, episode_id=ep, num_ues=cfg.num_ues, total_batches=cfg.total_batches,
            cfg=cfg.channel, sinr_offset_db=-1.0, alpha_slope=1.6, target_bler=0.10,
            olla_step_down_db=0.18, olla_init_bias_db=2.5, persistent_cqi_bias_db=0.0,
        )
    raise ValueError(f"unknown phy mode={mode!r}")


# ---------------------------------------------------------------------------
# 2. P1-3B: PDCCH Capacity Configs & P1-4A: 5-Level Load Configs + Capacity Bounds
# ---------------------------------------------------------------------------

def make_pdcch_cfg(max_dci: int, episode_duration_ns: int = 5_000 * MS) -> CellConfig:
    if max_dci not in (4, 6, 8):
        raise ValueError(f"unsupported max_dci={max_dci}")
    base = make_v4_cell_config(episode_duration_ns=episode_duration_ns)
    ch = replace(base.channel, max_grants_per_batch=max_dci, max_grants_per_slot=max_dci // 2)
    return replace(base, channel=ch)


def make_load_scaled_cfg(load_mult: float, episode_duration_ns: int = 5_000 * MS) -> CellConfig:
    """Scale async_event arrival rate by `load_mult` (`0.50..1.50`) while holding periodic flows fixed."""
    base = make_v4_cell_config(episode_duration_ns=episode_duration_ns)
    new_classes: List[TrafficClassSpec] = []
    for sp in base.classes:
        if sp.name == "async_event":
            new_min = max(5 * MS, int(round(sp.min_gap_ns / float(load_mult))))
            new_max = max(new_min + MS, int(round(sp.max_gap_ns / float(load_mult))))
            new_per = max(new_min, int(round(sp.period_ns / float(load_mult))))
            new_classes.append(replace(sp, period_ns=new_per, min_gap_ns=new_min, max_gap_ns=new_max))
        else:
            new_classes.append(sp)
    return replace(base, classes=tuple(new_classes))


class AsyncOnlyEDFCeilingPolicy:
    """Unconstrained single-cell async ceiling: dedicates 100% of UL grants to `async_event` UEs via EDF
    (ignoring periodic protected flows completely) to mark the empirical wireless+TSN upper bound."""

    name = "async_only_edf_ceiling"

    def reset(self, cfg: CellConfig) -> None:
        pass

    def select_grants(
        self, batch: int, cut_ns: int, ledger: HeteroVQLedger, channel: InFCorrelatedChannel, cfg: CellConfig
    ) -> List[GrantSpec]:
        elig = [u for u in ledger.eligible_ues(batch, set()) if not ledger.ues[u].spec.is_periodic]
        if not elig:
            return []
        chosen: List[Tuple[int, int]] = []
        used: set[int] = set()
        free = [cfg.channel.prbs_per_slot, cfg.channel.prbs_per_slot]
        cnt = [0, 0]
        while len(chosen) < cfg.channel.max_grants_per_batch:
            best_key = None
            best_pick = None
            for pos in (0, 1):
                if cnt[pos] >= cfg.channel.max_grants_per_slot or free[pos] <= 0:
                    continue
                for u in elig:
                    if u in used:
                        continue
                    st = ledger.ues[u]
                    est_b, _ = st.estimate()
                    if est_b <= 0:
                        continue
                    m_now = channel.public_mcs(u, batch)
                    w = channel.min_width_for_bytes(m_now, est_b, free[pos])
                    cap_b = channel.width_table(m_now)[w]
                    if cap_b <= 0:
                        continue
                    rem_ms = st.estimated_remaining_ns(cut_ns) / float(MS)
                    fin = cap_b >= est_b
                    # Drop strictly uncompletable messages to avoid wasting grant budget
                    if fin and rem_ms < (4.65 if pos == 0 else 9.65):
                        continue
                    needs_u0 = fin and (4.65 <= rem_ms < 9.65)
                    key = (1 if (pos == 0 and needs_u0) else 0, -rem_ms, 1 if fin else 0, m_now)
                    if best_key is None or key > best_key:
                        best_key = key
                        best_pick = (u, pos, w)
            if best_pick is None:
                break
            u, pos, w = best_pick
            chosen.append((u, pos))
            used.add(u)
            cnt[pos] += 1
            free[pos] -= w
        u0 = [u for u, p in chosen if p == 0]
        u1 = [u for u, p in chosen if p == 1]
        return order_slot_grants_general(u0, 0, batch, ledger, channel, cfg) + order_slot_grants_general(
            u1, 1, batch, ledger, channel, cfg
        )


def compute_exogenous_grant_capacity_bound(split: str, episodes: Sequence[int], cfg: CellConfig) -> dict:
    """Analytical per-episode grant-capacity upper bound under protected periodic SLA preservation.

    Computes total available UL grants (`source_batches * max_grants_per_batch`), subtracts minimum
    expected grants needed to satisfy protected periodic flows (1 / (1 - bler_init) * min_TBs),
    and bounds feasible async message delivery `min(1.0, residual_grants / expected_async_grants)`.
    """
    bounds: List[float] = []
    dem_ratios: List[float] = []
    async_counts: List[int] = []
    tot_grants = float(cfg.source_batches * cfg.channel.max_grants_per_batch)
    retx_mult = 1.0 / max(0.2, 1.0 - cfg.channel.bler_init)
    for ep in episodes:
        msgs = generate_workload(split, ep, cfg)
        ch = InFCorrelatedChannel(split, ep, cfg.num_ues, cfg.total_batches, cfg.channel)
        prot_grants = 0.0
        async_grants = 0.0
        n_async = 0
        for m in msgs:
            b_idx = min(cfg.source_batches - 1, m.born_ns // PERIOD_NS)
            mcs = ch.actual_mcs(m.ue, b_idx)
            max_tb = max(1, ch.width_table(mcs)[cfg.channel.prbs_per_slot])
            min_tbs = math.ceil(m.radio_bytes / float(max_tb))
            if m.class_name in ("motion_plc", "vision_sensor"):
                sla = cfg.class_of_ue(m.ue).sla_target_timely
                prot_grants += sla * min_tbs * retx_mult
            else:
                n_async += 1
                async_grants += min_tbs * retx_mult
        residual = max(0.0, tot_grants - prot_grants)
        bounds.append(min(1.0, residual / max(1.0, async_grants)))
        dem_ratios.append((prot_grants + async_grants) / max(1.0, tot_grants))
        async_counts.append(n_async)
    n = float(len(episodes))
    return {
        "grant_cap_async_bound_mean": round(sum(bounds) / n, 5),
        "total_grant_load_ratio_mean": round(sum(dem_ratios) / n, 4),
        "mean_async_msgs_per_ep": round(sum(async_counts) / n, 1),
    }


# ---------------------------------------------------------------------------
# 3. P1-4B: Two Genuinely Non-BLER Held-Out Disturbances (Zero Radio BLER Change!)
# ---------------------------------------------------------------------------

def build_nonbler_async_burst_messages(split: str, ep: int, cfg: CellConfig) -> List[AppMessage]:
    """Strictly non-BLER congestion shock: keeps periodic arrivals 100% identical to nominal,
    injects two unannounced `3.0x` async arrival burst storms during `[1.0s, 2.2s)` and `[3.0s, 4.2s)`."""
    base_msgs = generate_workload(split, ep, cfg)
    periodic_items = [
        (m.born_ns, m.ue, m.class_name, m.seq_in_ue, m.app_bytes, m.due_ns)
        for m in base_msgs
        if m.class_name != "async_event"
    ]
    ns_tag = f"hetero_vq_nonbler_burst_{split}"
    horizon = cfg.episode_duration_ns
    async_spec = next(sp for sp in cfg.classes if sp.name == "async_event")
    storm_windows = ((1_000 * MS, 2_200 * MS), (3_000 * MS, 4_200 * MS))

    async_items: List[Tuple[int, int, str, int, int, int]] = []
    for ue in async_spec.ue_ids:
        t = int(keyed_u01(ns_tag, ep, "init", ue) * async_spec.max_gap_ns)
        seq = 0
        while t < horizon:
            u_sz = keyed_u01(ns_tag, ep, "sz", ue, seq)
            p_b = async_spec.payload_choices_B[min(int(u_sz * len(async_spec.payload_choices_B)), len(async_spec.payload_choices_B) - 1)]
            u_dl = keyed_u01(ns_tag, ep, "dl", ue, seq)
            d_ns = async_spec.deadline_choices_ns[min(int(u_dl * len(async_spec.deadline_choices_ns)), len(async_spec.deadline_choices_ns) - 1)]
            async_items.append((t, ue, async_spec.name, seq, p_b, t + d_ns))
            in_storm = any(lo <= t < hi for lo, hi in storm_windows)
            mult = 3.0 if in_storm else 1.0
            min_g = max(5 * MS, int(round(async_spec.min_gap_ns / mult)))
            max_g = max(min_g + MS, int(round(async_spec.max_gap_ns / mult)))
            u_gap = keyed_u01(ns_tag, ep, "gap", ue, seq)
            t += min_g + int(u_gap * (max_g - min_g))
            seq += 1

    all_items = periodic_items + async_items
    all_items.sort(key=lambda x: (x[0], x[1], x[3]))
    return [
        AppMessage(msg_id=idx, ue=ue, class_name=cn, seq_in_ue=sq, born_ns=bn, due_ns=dn, app_bytes=ab)
        for idx, (bn, ue, cn, sq, ab, dn) in enumerate(all_items)
    ]


def build_nonbler_periodic_tscai_drift_messages(split: str, ep: int, cfg: CellConfig) -> List[AppMessage]:
    """Strictly non-BLER periodic TSCAI clock/phase drift shock: zero radio BLER change!

    During `[1.5 s, 4.0 s)`, half of the periodic UEs (2 PLC: UEs 0,1; 2 Vision: UEs 4,5) suffer
    an uncompensated `+4.15 ms` Burst Arrival Time (BAT) clock skew relative to configured TSCAI
    anchors — arriving after `U0 (+4.0 ms)` and before `U1 (+4.5 ms)`, inducing causal empty-U0
    grants, PUCCH SR recovery, and reduced slack under strictly nominal 10% BLER.
    """
    base_msgs = generate_workload(split, ep, cfg)
    drifted_ues = {0, 1, 4, 5}
    drift_lo, drift_hi = 1_500 * MS, 3_500 * MS
    drift_ns = 4_150 * US  # +4.15 ms skew (lands between U0=+4.0ms and U1=+4.5ms!)
    items: List[Tuple[int, int, str, int, int, int]] = []
    for m in base_msgs:
        bn = m.born_ns
        dn = m.due_ns
        if m.ue in drifted_ues and drift_lo <= bn < drift_hi:
            bn = min(cfg.episode_duration_ns - 1, bn + drift_ns)
            dn = bn + (m.due_ns - m.born_ns)
        items.append((bn, m.ue, m.class_name, m.seq_in_ue, m.app_bytes, dn))
    items.sort(key=lambda x: (x[0], x[1], x[3]))
    return [
        AppMessage(msg_id=idx, ue=ue, class_name=cn, seq_in_ue=sq, born_ns=bn, due_ns=dn, app_bytes=ab)
        for idx, (bn, ue, cn, sq, ab, dn) in enumerate(items)
    ]


# ---------------------------------------------------------------------------
# 4. Parallel Single-Scenario Evaluator & Statistical Suite (`DEV [1016..1079]`)
# ---------------------------------------------------------------------------

def _eval_single_scenario_worker(args):
    scen_name, arm_name, sd, pol, split, episodes, allow_cert = args
    seed_cfg = SeedSplitConfig()
    if scen_name in ("phy_sinr_bler_nominal", "phy_sinr_bler_olla_shock"):
        cfg = make_v4_cell_config(episode_duration_ns=5_000 * MS)
    elif scen_name == "pdcch_4dci" or scen_name == "load_1.00x":
        cfg = make_pdcch_cfg(4)
    elif scen_name == "pdcch_6dci":
        cfg = make_pdcch_cfg(6)
    elif scen_name == "pdcch_8dci":
        cfg = make_pdcch_cfg(8)
    elif scen_name.startswith("load_"):
        lm = float(scen_name[5:-1])
        cfg = make_load_scaled_cfg(lm)
    elif scen_name in ("nonbler_async_burst", "nonbler_periodic_tscai_drift"):
        cfg = make_v4_cell_config(episode_duration_ns=5_000 * MS)
    else:
        raise ValueError(f"unknown scen_name={scen_name!r}")

    ep_rows: List[dict] = []
    init_tx_sum = init_nack_sum = 0
    bler_sum = 0.0
    for ep in episodes:
        cm = None
        cc = None
        if scen_name in ("phy_sinr_bler_nominal", "phy_sinr_bler_olla_shock"):
            cc = make_p13_phy_channel(scen_name, split, ep, cfg)
        elif scen_name == "nonbler_async_burst":
            cm = build_nonbler_async_burst_messages(split, ep, cfg)
        elif scen_name == "nonbler_periodic_tscai_drift":
            cm = build_nonbler_periodic_tscai_drift_messages(split, ep, cfg)

        res = run_episode(split, ep, cfg, pol, seed_cfg, allow_cert, custom_messages=cm, custom_channel=cc)
        if cc is not None:
            init_tx_sum += cc.init_tx_count
            init_nack_sum += cc.init_nack_count
            bler_sum += cc.sum_init_bler
        ep_rows.append({
            "ep": int(ep),
            "met": 1.0 if res.all_protected_slas_met else 0.0,
            "sf": float(res.sla_shortfall_sum),
            "plc": float(res.class_timely_rate["motion_plc"]),
            "vis": float(res.class_timely_rate["vision_sensor"]),
            "async": float(res.class_timely_rate["async_event"]),
            "wue": float(res.class_worst_ue_rate["async_event"]),
            "plc_fail": 1 if res.class_timely_rate["motion_plc"] < cfg.class_of_ue(0).sla_target_timely - 1e-9 else 0,
            "vis_fail": 1 if res.class_timely_rate["vision_sensor"] < cfg.class_of_ue(4).sla_target_timely - 1e-9 else 0,
            "prb": float(res.prb_utilization),
        })

    n = float(len(ep_rows))
    agg = {
        "met": round(sum(r["met"] for r in ep_rows) / n, 5),
        "sf": round(sum(r["sf"] for r in ep_rows) / n, 6),
        "plc": round(sum(r["plc"] for r in ep_rows) / n, 5),
        "vis": round(sum(r["vis"] for r in ep_rows) / n, 5),
        "async": round(sum(r["async"] for r in ep_rows) / n, 5),
        "wue": round(sum(r["wue"] for r in ep_rows) / n, 5),
        "prb": round(sum(r["prb"] for r in ep_rows) / n, 5),
        "emp_init_bler": round(init_nack_sum / float(max(1, init_tx_sum)), 5) if init_tx_sum > 0 else None,
        "mean_theory_bler": round(bler_sum / float(max(1, init_tx_sum)), 5) if init_tx_sum > 0 else None,
    }
    return scen_name, arm_name, sd, agg, ep_rows


def _build_arm_policies(b1_bundle: dict, p1_bundle: dict) -> List[Tuple[str, int, object]]:
    """Build the 9 core arms (81 policy instances) from frozen P1-B1 and P1-1/2 bundles."""
    out: List[Tuple[str, int, object]] = []
    asym_ck = b1_bundle["checkpoints"]["asym_credit"]
    sh_ck = b1_bundle["checkpoints"]["shield_in_loop_r5"]
    rd_ck = p1_bundle["checkpoints"]["learned_rd"]
    lin_ck = p1_bundle["checkpoints"]["linear_idx_cem"]
    hyb_sl_ck = p1_bundle["checkpoints"]["hybrid_cg_slack_edf"]
    hyb_st_ck = p1_bundle["checkpoints"]["hybrid_cg_strict_edf"]

    for sd in E3_SEEDS_10:
        s = str(sd)
        out.append(("AsymCredit_r5", sd, OARCv3CleanPolicy(asym_ck[s], True, f"asym_r5_{sd}", "full", C7_OARC_DYNV_R5_CFG)))
        out.append(("AsymCredit_Static_r5", sd, OARCv3CleanPolicy(asym_ck[s], True, f"asym_st5_{sd}", "full", C5_STATIC_R5_CFG)))
        out.append(("AsymCredit_r3", sd, OARCv3CleanPolicy(asym_ck[s], True, f"asym_r3_{sd}", "full", C5_OARC_DYNV_R3_CFG)))
        out.append(("Learned_RD_r5", sd, OARCv3CleanPolicy(rd_ck[s], True, f"rd_r5_{sd}", "full", C7_OARC_DYNV_R5_CFG)))
        out.append(("ShieldInLoop_r5_r5", sd, OARCv3CleanPolicy(sh_ck[s], True, f"sh_r5_{sd}", "full", C7_OARC_DYNV_R5_CFG)))
        out.append(("LinearIdx_CEM_r5", sd, LinearIndexOARCPolicy(lin_ck[s], f"lin_r5_{sd}", C7_OARC_DYNV_R5_CFG)))
        out.append(("Hybrid_CG_Slack_EDF_r5", sd, HybridCGSlackAwareTunedEDFPolicy(hyb_sl_ck[s], f"hsl_r5_{sd}", C7_OARC_DYNV_R5_CFG)))
        out.append(("Hybrid_CG_Strict_EDF", sd, HybridCGStrictTunedEDFPolicy(hyb_st_ck[s], f"hst_{sd}")))
    out.append(("CG_Type1_PF", -1, CGType1PFBaseline("cg_type1_pf")))
    return out


def _agg_scenario_dict(scen_raw: Dict[str, Dict[str, dict]]) -> Dict[str, dict]:
    out: Dict[str, dict] = {}
    for arm, sd_map in scen_raw.items():
        rows = list(sd_map.values())
        n = float(len(rows))
        out[arm] = {
            "n_seeds": len(rows),
            "met": round(sum(r["met"] for r in rows) / n, 5),
            "sf": round(sum(r["sf"] for r in rows) / n, 6),
            "plc": round(sum(r["plc"] for r in rows) / n, 5),
            "vis": round(sum(r["vis"] for r in rows) / n, 5),
            "async": round(sum(r["async"] for r in rows) / n, 5),
            "async_std": round(
                math.sqrt(sum((r["async"] - sum(x["async"] for x in rows) / n) ** 2 for r in rows) / max(1.0, n - 1.0))
                if len(rows) > 1 else 0.0, 5
            ),
            "wue": round(sum(r["wue"] for r in rows) / n, 5),
            "prb": round(sum(r["prb"] for r in rows) / n, 5),
            "emp_init_bler": round(sum(r["emp_init_bler"] for r in rows) / n, 5) if rows[0].get("emp_init_bler") is not None else None,
        }
    return out


def run_p1_3_4_study(max_workers: int = 16) -> dict:
    t0 = time.perf_counter()
    P134_OUT_DIR.mkdir(parents=True, exist_ok=True)
    verify_all_83_prior_locks_untouched()

    b1_bundle = json.loads(P1B1_BUNDLE.read_text(encoding="utf-8"))
    p1_bundle = json.loads(P1_TRAIN_BUNDLE.read_text(encoding="utf-8"))
    split, episodes, allow_cert = "dev", P1_DEV64_EPISODES, False

    p13_scenarios = ("phy_sinr_bler_nominal", "phy_sinr_bler_olla_shock", "pdcch_4dci", "pdcch_6dci", "pdcch_8dci")
    p14_scenarios = ("load_0.50x", "load_0.75x", "load_1.25x", "load_1.50x", "nonbler_async_burst", "nonbler_periodic_tscai_drift")

    # 1. Run Suite P1-3 (5 scenarios x 81 instances = 405 jobs)
    if P13_CACHE.exists():
        p13_data = json.loads(P13_CACHE.read_text(encoding="utf-8"))
        print("[P1-3] Loaded cached PHY & PDCCH DEV64 evaluation.", flush=True)
    else:
        t1 = time.perf_counter()
        jobs = []
        for scen in p13_scenarios:
            for arm_name, sd, pol in _build_arm_policies(b1_bundle, p1_bundle):
                jobs.append((scen, arm_name, sd, pol, split, episodes, allow_cert))
        raw_d: Dict[str, Dict[str, Dict[str, dict]]] = {}
        ep_d: Dict[str, Dict[str, Dict[str, List[dict]]]] = {}
        print(f"[P1-3] Running Continuous SINR-BLER + Real OLLA + PDCCH 4/6/8 DCI on DEV64: {len(jobs)} jobs...", flush=True)
        done = 0
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            for scen, arm, sd, agg, rows in pool.map(_eval_single_scenario_worker, jobs):
                raw_d.setdefault(scen, {}).setdefault(arm, {})[str(sd)] = agg
                ep_d.setdefault(scen, {}).setdefault(arm, {})[str(sd)] = rows
                done += 1
                if done % 45 == 0 or done == len(jobs):
                    print(f"  [P1-3 DEV64] {done}/{len(jobs)} done ({time.perf_counter() - t1:.1f}s)", flush=True)
        p13_data = {"raw": raw_d, "ep": ep_d, "elapsed_seconds": round(time.perf_counter() - t1, 2)}
        write_json(P13_CACHE, p13_data)
        print(f"[P1-3] Cached in {p13_data['elapsed_seconds']:.1f}s.", flush=True)

    # 2. Run Suite P1-4 (6 scenarios x 81 instances + 5 AsyncOnly ceiling jobs = 491 jobs; `load_1.00x` == `pdcch_4dci` exact!)
    if P14_CACHE.exists():
        p14_data = json.loads(P14_CACHE.read_text(encoding="utf-8"))
        print("[P1-4] Loaded cached Load Sweep & Non-BLER DEV64 evaluation.", flush=True)
    else:
        t2 = time.perf_counter()
        jobs = []
        for scen in p14_scenarios:
            for arm_name, sd, pol in _build_arm_policies(b1_bundle, p1_bundle):
                jobs.append((scen, arm_name, sd, pol, split, episodes, allow_cert))
        for lm in (0.50, 0.75, 1.00, 1.25, 1.50):
            jobs.append((f"load_{lm:.2f}x", "AsyncOnly_EDF_Ceiling", -1, AsyncOnlyEDFCeilingPolicy(), split, episodes, allow_cert))

        raw_d = {}
        ep_d = {}
        print(f"[P1-4] Running 5-Level Load Sweep + Non-BLER Burst & TSCAI-Drift on DEV64: {len(jobs)} jobs...", flush=True)
        done = 0
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            for scen, arm, sd, agg, rows in pool.map(_eval_single_scenario_worker, jobs):
                raw_d.setdefault(scen, {}).setdefault(arm, {})[str(sd)] = agg
                ep_d.setdefault(scen, {}).setdefault(arm, {})[str(sd)] = rows
                done += 1
                if done % 50 == 0 or done == len(jobs):
                    print(f"  [P1-4 DEV64] {done}/{len(jobs)} done ({time.perf_counter() - t2:.1f}s)", flush=True)

        # Compute analytical exogenous grant-capacity upper bounds across all 5 load points
        cap_bounds = {
            f"load_{lm:.2f}x": compute_exogenous_grant_capacity_bound(split, episodes, make_load_scaled_cfg(lm))
            for lm in (0.50, 0.75, 1.00, 1.25, 1.50)
        }
        p14_data = {"raw": raw_d, "ep": ep_d, "cap_bounds": cap_bounds, "elapsed_seconds": round(time.perf_counter() - t2, 2)}
        write_json(P14_CACHE, p14_data)
        print(f"[P1-4] Cached in {p14_data['elapsed_seconds']:.1f}s.", flush=True)

    # 3. Merge unified scenario maps (`load_1.00x` shares exact `pdcch_4dci` arms + its `AsyncOnly_EDF_Ceiling`)
    all_raw = {**p13_data["raw"], **p14_data["raw"]}
    all_ep = {**p13_data["ep"], **p14_data["ep"]}
    all_raw["load_1.00x"] = {**p13_data["raw"]["pdcch_4dci"], **p14_data["raw"]["load_1.00x"]}
    all_ep["load_1.00x"] = {**p13_data["ep"]["pdcch_4dci"], **p14_data["ep"]["load_1.00x"]}

    agg_by_scen = {sc: _agg_scenario_dict(amap) for sc, amap in all_raw.items()}

    def _cl(scen: str, arm: str, key: str) -> List[List[float]]:
        sd_map = all_ep[scen][arm]
        if "-1" in sd_map:
            return [[float(r[key]) for r in sd_map["-1"]]]
        return [[float(r[key]) for r in sd_map[str(sd)]] for sd in E3_SEEDS_10]

    # Family P1-3A: Continuous SINR-BLER + Real OLLA
    tests_phy = {
        "P13_SINRNom_Asym_vs_LinearCEM_async": clustered_paired_bootstrap_es(_cl("phy_sinr_bler_nominal", "AsymCredit_r5", "async"), _cl("phy_sinr_bler_nominal", "LinearIdx_CEM_r5", "async"), 4000, 4101),
        "P13_SINRNom_Asym_vs_HybridSlack_async": clustered_paired_bootstrap_es(_cl("phy_sinr_bler_nominal", "AsymCredit_r5", "async"), _cl("phy_sinr_bler_nominal", "Hybrid_CG_Slack_EDF_r5", "async"), 4000, 4102),
        "P13_SINRNom_Asym_vs_CG_async": clustered_paired_bootstrap_es(_cl("phy_sinr_bler_nominal", "AsymCredit_r5", "async"), _cl("phy_sinr_bler_nominal", "CG_Type1_PF", "async"), 4000, 4103),
        "P13_SINROLLA_Asym_vs_Static_met": clustered_paired_bootstrap_es(_cl("phy_sinr_bler_olla_shock", "AsymCredit_r5", "met"), _cl("phy_sinr_bler_olla_shock", "AsymCredit_Static_r5", "met"), 4000, 4104),
        "P13_SINROLLA_Asym_vs_LinearCEM_met": clustered_paired_bootstrap_es(_cl("phy_sinr_bler_olla_shock", "AsymCredit_r5", "met"), _cl("phy_sinr_bler_olla_shock", "LinearIdx_CEM_r5", "met"), 4000, 4105),
        "P13_SINROLLA_Asym_vs_HybridSlack_met": clustered_paired_bootstrap_es(_cl("phy_sinr_bler_olla_shock", "AsymCredit_r5", "met"), _cl("phy_sinr_bler_olla_shock", "Hybrid_CG_Slack_EDF_r5", "met"), 4000, 4106),
        "P13_SINROLLA_Asym_vs_LinearCEM_async": clustered_paired_bootstrap_es(_cl("phy_sinr_bler_olla_shock", "AsymCredit_r5", "async"), _cl("phy_sinr_bler_olla_shock", "LinearIdx_CEM_r5", "async"), 4000, 4107),
        "P13_SINROLLA_Asym_vs_HybridSlack_async": clustered_paired_bootstrap_es(_cl("phy_sinr_bler_olla_shock", "AsymCredit_r5", "async"), _cl("phy_sinr_bler_olla_shock", "Hybrid_CG_Slack_EDF_r5", "async"), 4000, 4108),
    }
    _apply_holm_inplace(tests_phy)

    # Family P1-3B: PDCCH 4 / 6 / 8 DCI
    tests_pdcch = {}
    for idx, dci in enumerate((4, 6, 8)):
        sc = f"pdcch_{dci}dci"
        tests_pdcch[f"P13_DCI{dci}_Asym_vs_CG_async"] = clustered_paired_bootstrap_es(_cl(sc, "AsymCredit_r5", "async"), _cl(sc, "CG_Type1_PF", "async"), 4000, 4201 + idx * 10)
        tests_pdcch[f"P13_DCI{dci}_Asym_vs_HybridStrict_async"] = clustered_paired_bootstrap_es(_cl(sc, "AsymCredit_r5", "async"), _cl(sc, "Hybrid_CG_Strict_EDF", "async"), 4000, 4202 + idx * 10)
        tests_pdcch[f"P13_DCI{dci}_Asym_vs_HybridSlack_async"] = clustered_paired_bootstrap_es(_cl(sc, "AsymCredit_r5", "async"), _cl(sc, "Hybrid_CG_Slack_EDF_r5", "async"), 4000, 4203 + idx * 10)
        tests_pdcch[f"P13_DCI{dci}_Asym_vs_LinearCEM_async"] = clustered_paired_bootstrap_es(_cl(sc, "AsymCredit_r5", "async"), _cl(sc, "LinearIdx_CEM_r5", "async"), 4000, 4204 + idx * 10)
    _apply_holm_inplace(tests_pdcch)

    # Family P1-4A: Load Sweep 0.50x..1.50x
    tests_load = {}
    for idx, lm in enumerate((0.50, 0.75, 1.00, 1.25, 1.50)):
        sc = f"load_{lm:.2f}x"
        tests_load[f"P14_L{lm:.2f}_Asym_vs_LinearCEM_async"] = clustered_paired_bootstrap_es(_cl(sc, "AsymCredit_r5", "async"), _cl(sc, "LinearIdx_CEM_r5", "async"), 4000, 4301 + idx * 10)
        tests_load[f"P14_L{lm:.2f}_Asym_vs_HybridSlack_async"] = clustered_paired_bootstrap_es(_cl(sc, "AsymCredit_r5", "async"), _cl(sc, "Hybrid_CG_Slack_EDF_r5", "async"), 4000, 4302 + idx * 10)
        tests_load[f"P14_L{lm:.2f}_Asym_vs_CG_async"] = clustered_paired_bootstrap_es(_cl(sc, "AsymCredit_r5", "async"), _cl(sc, "CG_Type1_PF", "async"), 4000, 4303 + idx * 10)
    _apply_holm_inplace(tests_load)

    # Family P1-4B: Non-BLER Disturbances
    tests_nonbler = {
        "P14_Burst_Asym_vs_Static_met": clustered_paired_bootstrap_es(_cl("nonbler_async_burst", "AsymCredit_r5", "met"), _cl("nonbler_async_burst", "AsymCredit_Static_r5", "met"), 4000, 4401),
        "P14_Burst_Asym_vs_LinearCEM_async": clustered_paired_bootstrap_es(_cl("nonbler_async_burst", "AsymCredit_r5", "async"), _cl("nonbler_async_burst", "LinearIdx_CEM_r5", "async"), 4000, 4402),
        "P14_Burst_Asym_vs_HybridSlack_async": clustered_paired_bootstrap_es(_cl("nonbler_async_burst", "AsymCredit_r5", "async"), _cl("nonbler_async_burst", "Hybrid_CG_Slack_EDF_r5", "async"), 4000, 4403),
        "P14_Burst_Asym_vs_Shield_met": clustered_paired_bootstrap_es(_cl("nonbler_async_burst", "AsymCredit_r5", "met"), _cl("nonbler_async_burst", "ShieldInLoop_r5_r5", "met"), 4000, 4404),
        "P14_Drift_Asym_vs_Static_met": clustered_paired_bootstrap_es(_cl("nonbler_periodic_tscai_drift", "AsymCredit_r5", "met"), _cl("nonbler_periodic_tscai_drift", "AsymCredit_Static_r5", "met"), 4000, 4405),
        "P14_Drift_Asym_vs_LinearCEM_async": clustered_paired_bootstrap_es(_cl("nonbler_periodic_tscai_drift", "AsymCredit_r5", "async"), _cl("nonbler_periodic_tscai_drift", "LinearIdx_CEM_r5", "async"), 4000, 4406),
        "P14_Drift_Asym_vs_HybridSlack_async": clustered_paired_bootstrap_es(_cl("nonbler_periodic_tscai_drift", "AsymCredit_r5", "async"), _cl("nonbler_periodic_tscai_drift", "Hybrid_CG_Slack_EDF_r5", "async"), 4000, 4407),
        "P14_Drift_Asym_vs_Shield_met": clustered_paired_bootstrap_es(_cl("nonbler_periodic_tscai_drift", "AsymCredit_r5", "met"), _cl("nonbler_periodic_tscai_drift", "ShieldInLoop_r5_r5", "met"), 4000, 4408),
    }
    _apply_holm_inplace(tests_nonbler)

    # 4. Evaluate Pre-Registered Gates
    g_phy_nom_met = agg_by_scen["phy_sinr_bler_nominal"]["AsymCredit_r5"]["met"] >= 0.990
    g_phy_nom_asy = (
        tests_phy["P13_SINRNom_Asym_vs_LinearCEM_async"]["sig_holm_005"]
        and tests_phy["P13_SINRNom_Asym_vs_LinearCEM_async"]["mean_diff"] > 0.0
        and tests_phy["P13_SINRNom_Asym_vs_HybridSlack_async"]["sig_holm_005"]
        and tests_phy["P13_SINRNom_Asym_vs_HybridSlack_async"]["mean_diff"] > 0.0
    )
    g_phy_olla_dynv = tests_phy["P13_SINROLLA_Asym_vs_Static_met"]["mean_diff"] > 0.0
    g_phy_olla_dir = (
        (tests_phy["P13_SINROLLA_Asym_vs_LinearCEM_met"]["mean_diff"] > 0.0 or tests_phy["P13_SINROLLA_Asym_vs_LinearCEM_async"]["mean_diff"] > 0.0)
        and (tests_phy["P13_SINROLLA_Asym_vs_HybridSlack_met"]["mean_diff"] > 0.0 or tests_phy["P13_SINROLLA_Asym_vs_HybridSlack_async"]["mean_diff"] > 0.0)
    )
    gate_phy = {
        "sinr_nom_met_ge_990": g_phy_nom_met,
        "sinr_nom_beats_linear_hybrid_holm": g_phy_nom_asy,
        "sinr_olla_dynv_gt_static": g_phy_olla_dynv,
        "sinr_olla_no_reversal": g_phy_olla_dir,
        "PASS": bool(g_phy_nom_met and g_phy_nom_asy and g_phy_olla_dynv and g_phy_olla_dir),
    }

    g_pdcch_met = all(agg_by_scen[f"pdcch_{d}dci"]["AsymCredit_r5"]["met"] >= 0.995 for d in (4, 6, 8))
    g_pdcch_cg = all(
        tests_pdcch[f"P13_DCI{d}_Asym_vs_CG_async"]["sig_holm_005"]
        and tests_pdcch[f"P13_DCI{d}_Asym_vs_CG_async"]["mean_diff"] > 0.0
        and tests_pdcch[f"P13_DCI{d}_Asym_vs_HybridStrict_async"]["sig_holm_005"]
        and tests_pdcch[f"P13_DCI{d}_Asym_vs_HybridStrict_async"]["mean_diff"] > 0.0
        for d in (4, 6, 8)
    )
    gate_pdcch = {"all_3_dci_met_ge_995": g_pdcch_met, "all_3_dci_beats_cg_and_strict_holm": g_pdcch_cg, "PASS": bool(g_pdcch_met and g_pdcch_cg)}

    g_load_light = agg_by_scen["load_0.50x"]["AsymCredit_r5"]["async"] >= 0.850 and agg_by_scen["load_0.50x"]["AsymCredit_r5"]["met"] >= 0.995
    g_load_cong = all(
        agg_by_scen[f"load_{lm:.2f}x"]["AsymCredit_r5"]["met"] >= 0.995
        and tests_load[f"P14_L{lm:.2f}_Asym_vs_LinearCEM_async"]["sig_holm_005"]
        and tests_load[f"P14_L{lm:.2f}_Asym_vs_LinearCEM_async"]["mean_diff"] > 0.0
        and tests_load[f"P14_L{lm:.2f}_Asym_vs_HybridSlack_async"]["sig_holm_005"]
        and tests_load[f"P14_L{lm:.2f}_Asym_vs_HybridSlack_async"]["mean_diff"] > 0.0
        for lm in (0.75, 1.00, 1.25, 1.50)
    )
    gate_load = {"light_050x_ge_85pct_async_and_995_met": g_load_light, "congested_075_to_150_beats_linear_hybrid_holm": g_load_cong, "PASS": bool(g_load_light and g_load_cong)}

    g_nb_static = (
        tests_nonbler["P14_Burst_Asym_vs_Static_met"]["mean_diff"] >= -0.005
        and tests_nonbler["P14_Drift_Asym_vs_Static_met"]["mean_diff"] >= -0.005
    )
    g_nb_dir = all(
        tests_nonbler[k]["sig_holm_005"] and tests_nonbler[k]["mean_diff"] > 0.0
        for k in (
            "P14_Burst_Asym_vs_LinearCEM_async",
            "P14_Burst_Asym_vs_HybridSlack_async",
            "P14_Drift_Asym_vs_LinearCEM_async",
            "P14_Drift_Asym_vs_HybridSlack_async",
        )
    )
    gate_nonbler = {"dynv_noninf_to_static_both_nonbler": g_nb_static, "beats_linear_hybrid_both_nonbler_holm": g_nb_dir, "PASS": bool(g_nb_static and g_nb_dir)}

    summary = {
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "gates": {
            "Gate_P1_3_PHY": gate_phy,
            "Gate_P1_3_PDCCH": gate_pdcch,
            "Gate_P1_4_LoadSweep": gate_load,
            "Gate_P1_4_NonBLER": gate_nonbler,
            "ALL_4_GATES_PASS": bool(gate_phy["PASS"] and gate_pdcch["PASS"] and gate_load["PASS"] and gate_nonbler["PASS"]),
        },
        "cap_bounds": p14_data["cap_bounds"],
        "agg_by_scen": agg_by_scen,
        "tests_phy": tests_phy,
        "tests_pdcch": tests_pdcch,
        "tests_load": tests_load,
        "tests_nonbler": tests_nonbler,
    }
    write_json(P134_OUT_DIR / "summary_p1_3_4.json", summary)

    # 5. Markdown Report
    arms_order = (
        "AsymCredit_r5", "AsymCredit_Static_r5", "AsymCredit_r3", "Learned_RD_r5",
        "ShieldInLoop_r5_r5", "LinearIdx_CEM_r5", "Hybrid_CG_Slack_EDF_r5",
        "Hybrid_CG_Strict_EDF", "CG_Type1_PF",
    )
    md: List[str] = [
        "# P1-3 & P1-4 Report: Continuous SINR-BLER + Real OLLA, PDCCH Sensitivity, Load Sweep & Non-BLER Shocks — `DEV [1016..1079]` (`N = 64`)",
        "",
        "- **83/83 Prior Frozen Locks**: Intact | **`CERT [2000..2999]`**: Hard-Locked (`allow_cert=False`) | **Zero Retraining**",
        f"- **`Gate_P1_3_PHY`**: **`{gate_phy['PASS']}`** (`{gate_phy}`)",
        f"- **`Gate_P1_3_PDCCH`**: **`{gate_pdcch['PASS']}`** (`{gate_pdcch}`)",
        f"- **`Gate_P1_4_LoadSweep`**: **`{gate_load['PASS']}`** (`{gate_load}`)",
        f"- **`Gate_P1_4_NonBLER`**: **`{gate_nonbler['PASS']}`** (`{gate_nonbler}`)",
        f"- **ALL 4 GATES PASS**: **`{summary['gates']['ALL_4_GATES_PASS']}`**",
        "",
        "## 1. Suite P1-3A: Continuous SINR-Margin BLER + Physical Chase Combining + Real Closed-Loop OLLA",
        "",
        "| Arm | `SINR-Nom` Met% | `SINR-Nom` Async% | `SINR-Nom` W-UE% | `SINR-Nom` Emp BLER | `SINR-OLLA` Met% | `SINR-OLLA` Async% | `SINR-OLLA` W-UE% | `SINR-OLLA` Emp BLER |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in arms_order:
        a1 = agg_by_scen["phy_sinr_bler_nominal"][arm]
        a2 = agg_by_scen["phy_sinr_bler_olla_shock"][arm]
        md.append(
            f"| `{arm}` | {a1['met']*100:.1f}% | **{a1['async']*100:.2f}%** | {a1['wue']*100:.2f}% | {a1['emp_init_bler']*100:.2f}% | "
            f"**{a2['met']*100:.1f}%** | {a2['async']*100:.2f}% | {a2['wue']*100:.2f}% | {a2['emp_init_bler']*100:.2f}% |"
        )

    md.extend([
        "",
        "## 2. Suite P1-3B: PDCCH Control-Channel Capacity Sweep (`4 / 6 / 8` DCI per 5 ms batch)",
        "",
        "| Arm | `4 DCI` (Met / Async / W-UE) | `6 DCI` (Met / Async / W-UE) | `8 DCI` (Met / Async / W-UE) |",
        "|---|---|---|---|",
    ])
    for arm in arms_order:
        cells = []
        for d in (4, 6, 8):
            a = agg_by_scen[f"pdcch_{d}dci"][arm]
            cells.append(f"{a['met']*100:.1f}% / **{a['async']*100:.2f}%** / {a['wue']*100:.2f}%")
        md.append(f"| `{arm}` | " + " | ".join(cells) + " |")

    md.extend([
        "",
        "## 3. Suite P1-4A: 5-Level Async Traffic Load Sweep (`0.50x..1.50x`) + Capacity References",
        "",
        "| Arm / Reference | `0.50x` (Met / Async) | `0.75x` (Met / Async) | `1.00x` (Met / Async) | `1.25x` (Met / Async) | `1.50x` (Met / Async) |",
        "|---|---|---|---|---|---|",
    ])
    cb = p14_data["cap_bounds"]
    md.append(
        "| `Exogenous_GrantCap_Bound` | "
        + " | ".join(f"Load={cb[f'load_{lm:.2f}x']['total_grant_load_ratio_mean']:.2f} / **{cb[f'load_{lm:.2f}x']['grant_cap_async_bound_mean']*100:.1f}%**" for lm in (0.50, 0.75, 1.00, 1.25, 1.50))
        + " |"
    )
    md.append(
        "| `AsyncOnly_EDF_Ceiling` (No Prot) | "
        + " | ".join(f"N/A / **{agg_by_scen[f'load_{lm:.2f}x']['AsyncOnly_EDF_Ceiling']['async']*100:.2f}%**" for lm in (0.50, 0.75, 1.00, 1.25, 1.50))
        + " |"
    )
    for arm in arms_order:
        cells = []
        for lm in (0.50, 0.75, 1.00, 1.25, 1.50):
            a = agg_by_scen[f"load_{lm:.2f}x"][arm]
            cells.append(f"{a['met']*100:.1f}% / **{a['async']*100:.2f}%**")
        md.append(f"| `{arm}` | " + " | ".join(cells) + " |")

    md.extend([
        "",
        "## 4. Suite P1-4B: Two Held-Out Non-BLER Disturbances (Strictly `bler_init = 0.10`, Zero Radio Shock)",
        "",
        "| Arm | `NonBLER Async Burst` (Met / PLC / Vis / Async / W-UE) | `NonBLER TSCAI Drift` (Met / PLC / Vis / Async / W-UE) |",
        "|---|---|---|",
    ])
    for arm in arms_order:
        a1 = agg_by_scen["nonbler_async_burst"][arm]
        a2 = agg_by_scen["nonbler_periodic_tscai_drift"][arm]
        md.append(
            f"| `{arm}` | **{a1['met']*100:.1f}%** / {a1['plc']*100:.2f}% / {a1['vis']*100:.2f}% / **{a1['async']*100:.2f}%** / {a1['wue']*100:.2f}% | "
            f"**{a2['met']*100:.1f}%** / {a2['plc']*100:.2f}% / {a2['vis']*100:.2f}% / **{a2['async']*100:.2f}%** / {a2['wue']*100:.2f}% |"
        )

    def _add_tests(title: str, tdict: dict) -> None:
        md.extend([
            "",
            f"## {title}",
            "",
            "| Test | Mean Diff | 95% CI | Ep W/T/L | Raw p | Family Holm | Sig |",
            "|---|---:|---|---:|---:|---:|:---:|",
        ])
        for tn, tv in tdict.items():
            md.append(
                f"| `{tn}` | {tv['mean_diff']*100:+.2f} pp | [{tv['ci95_low']*100:+.2f}, {tv['ci95_high']*100:+.2f}] pp | "
                f"`{tv['ep_win_tie_loss']}` | `{tv['boot_p_raw_str']}` | **`{tv['p_holm_str']}`** | `{tv['sig_holm_005']}` |"
            )

    _add_tests("5. Statistical Tests — Family P1-3A (Continuous SINR-BLER + Real OLLA)", tests_phy)
    _add_tests("6. Statistical Tests — Family P1-3B (PDCCH 4/6/8 DCI)", tests_pdcch)
    _add_tests("7. Statistical Tests — Family P1-4A (Load Sweep 0.50x..1.50x)", tests_load)
    _add_tests("8. Statistical Tests — Family P1-4B (Non-BLER Disturbances)", tests_nonbler)

    (P134_OUT_DIR / "REPORT_P1_3_4.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[P1-3/4] DONE in {summary['elapsed_seconds']:.2f}s | ALL_4_GATES_PASS={summary['gates']['ALL_4_GATES_PASS']}", flush=True)
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    run_p1_3_4_study(max_workers=args.workers)
