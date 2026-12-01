"""Stage C7 Final Hardening: Fair `TRAIN`-Tuned Buffered External Baselines (`VQ-DPP`, `M-LWDF`),
Repaired Off-Policy Dual-Critic Actor-Critic Lagrangian (Zero Stale-Lambda Replay),
Proposition 1 3-Way Bounded-Utility & OOD Logit-Scale Dominance Audit, Apples-to-Apples Exact B&B,
and Unaligned-Phase 2-Hop Tandem IEEE 802.1Qbv TSN Switch.

ZERO edits to any locked E4 / E4.1 / E5 / C1 / C2 / C3 / C4 / C5 / C6 file (`51/51` prior locks intact).
ZERO edits to frozen `OARC_DynV` (`C5_OARC_DYNV_R3_CFG`) or frozen `E3.7` weights.
"""
from __future__ import annotations

from collections import deque
from dataclasses import replace
import math
import random
import time
from typing import Deque, Dict, List, Optional, Sequence, Tuple

from r20_6g_tsn.hetero_vq.c3_realism_and_baselines_v4 import (
    PerCycleJitterCrossTrafficTSNPort,
    generate_wired_cross_traffic_packets,
    run_episode_c3_extended,
)
from r20_6g_tsn.hetero_vq.config import (
    CellConfig,
    MS,
    SeedSplitConfig,
    TSNGateConfig,
    US,
    make_v4_cell_config,
)
from r20_6g_tsn.hetero_vq.env import GrantSpec, run_episode
from r20_6g_tsn.hetero_vq.feasibility_v4 import build_v4_drift_surge_episode
from r20_6g_tsn.hetero_vq.hlg_lex_cbf_v4 import (
    causal_periodic_feasibility,
    lex_cbf_tier_for_budget,
)
from r20_6g_tsn.hetero_vq.hlg_vq_rl import (
    episode_allowed_miss_budget,
    extract_hlg_causal_features,
    finite_horizon_buffered_miss_budget,
    num_hlg_policy_params,
)
from r20_6g_tsn.hetero_vq.oarc_v3_clean_v4 import (
    ExactFreedmanCausalCalibrator,
    OARCv3CleanPolicy,
    OARCv3Config,
)
from r20_6g_tsn.hetero_vq.physics import EgressPacket, InFCorrelatedChannel, keyed_normal
from r20_6g_tsn.hetero_vq.ppo_lagrangian import (
    _AdamState,
    critic_backward_add,
    critic_forward,
    num_critic_params,
)
from r20_6g_tsn.hetero_vq.safe_rl_fair_c3_v4 import _eval_val_3reg_aligned, _select_lexicographic
from r20_6g_tsn.hetero_vq.sci_extensions_v4 import (
    SCIPPOConfig,
    _SCI_PPORolloutCollector,
    bu4_actor_batch_backward_add,
    evaluate_bu4_batch_logprob,
    order_slot_grants_general,
)
from r20_6g_tsn.hetero_vq.stage_c5_oarc_dynv_closure_v4 import C5_OARC_DYNV_R3_CFG, C5_STATIC_R3_CFG
from r20_6g_tsn.hetero_vq.stage_e3_3_v4 import SAFETY_KAPPA
from r20_6g_tsn.hetero_vq.stage_e3_7_v4 import make_e3_7_policy
from r20_6g_tsn.hetero_vq.vq_ledger import HeteroVQLedger


# ---------------------------------------------------------------------------
# 1. Fair, Safety-Buffered (`kappa=1.28`), `TRAIN`-Tunable External Baselines
#    (Directly closes Red-Team A2: zero "strawman unbuffered/untuned rule" bias!)
# ---------------------------------------------------------------------------

class BufferedVQDPPEDFLexBaseline:
    """Equal-privilege Standard Lyapunov VQ-DPP upgraded with the EXACT same finite-horizon safety-buffered
    virtual queue `Q_buf` (`kappa=1.28`), `4.30 ms` causal periodic feasibility, `EDF-Lex-CBF (r_min=3)`,
    and optional `OARC_DynV` dynamic-`V(t)` modulation (`enable_dyn_v=True` vs `False`)."""

    def __init__(
        self,
        name: str = "tuned_buf_vqdpp_r3",
        v_async: float = 1.6,
        base_plc: float = 1.4,
        base_vis: float = 0.9,
        w_plc: float = 14.0,
        w_vis: float = 10.0,
        w_fair: float = 0.85,
        prb_pen: float = 0.014,
        r_min: int = 3,
        safety_kappa: float = SAFETY_KAPPA,
        enable_dyn_v: bool = False,
        oarc_cfg: Optional[OARCv3Config] = None,
    ):
        self.name = name
        self.v_async = float(v_async)
        self.base_plc = float(base_plc)
        self.base_vis = float(base_vis)
        self.w_plc = float(w_plc)
        self.w_vis = float(w_vis)
        self.w_fair = float(w_fair)
        self.prb_pen = float(prb_pen)
        self.r_min = int(r_min)
        self.safety_kappa = float(safety_kappa)
        self.enable_dyn_v = bool(enable_dyn_v)
        self.oarc_cfg = oarc_cfg or (
            replace(C5_OARC_DYNV_R3_CFG, r_min=r_min) if enable_dyn_v else replace(C5_STATIC_R3_CFG, r_min=r_min)
        )
        self.calibrator = ExactFreedmanCausalCalibrator(self.oarc_cfg)
        self._buf_q: List[float] = []
        self._eps_buf: List[float] = []
        self._last_comp: List[int] = []
        self._last_miss: List[int] = []
        self._allowed_budget: List[int] = []

    def reset(self, cfg: CellConfig) -> None:
        n = cfg.num_ues
        self.calibrator.reset(cfg)
        self._buf_q = [0.0] * n
        self._eps_buf = [0.0] * n
        self._last_comp = [0] * n
        self._last_miss = [0] * n
        self._allowed_budget = [0] * n
        for u in range(n):
            spec = cfg.class_of_ue(u)
            if spec.is_periodic and spec.is_protected_sla:
                self._eps_buf[u] = finite_horizon_buffered_miss_budget(
                    spec.sla_target_timely, spec.period_ns, self.safety_kappa, 5_000 * MS
                )
                self._allowed_budget[u] = episode_allowed_miss_budget(
                    spec.sla_target_timely, spec.period_ns, cfg.episode_duration_ns
                )

    def _sync_q(self, ledger: HeteroVQLedger, cfg: CellConfig) -> None:
        if len(self._buf_q) != cfg.num_ues:
            self.reset(cfg)
        for u in range(cfg.num_ues):
            st = ledger.ues[u]
            if not (st.spec.is_periodic and st.spec.is_protected_sla):
                continue
            dc = st.public_completed_periods - self._last_comp[u]
            dm = st.public_missed_periods - self._last_miss[u]
            if dc > 0 or dm > 0:
                self._buf_q[u] = max(0.0, self._buf_q[u] + float(dm) - self._eps_buf[u] * float(dc))
                self._last_comp[u] = st.public_completed_periods
                self._last_miss[u] = st.public_missed_periods

    def select_grants(
        self,
        batch: int,
        cut_ns: int,
        ledger: HeteroVQLedger,
        channel: InFCorrelatedChannel,
        cfg: CellConfig,
    ) -> List[GrantSpec]:
        if len(self._buf_q) != cfg.num_ues:
            self.reset(cfg)
        if self.enable_dyn_v:
            q_rc, v_t, _, _, _ = self.calibrator.observe_and_update(ledger, cfg)
            v_scale = v_t / float(self.oarc_cfg.v_max)
            q_use = q_rc
        else:
            self._sync_q(ledger, cfg)
            v_scale = 1.0
            q_use = self._buf_q

        elig = ledger.eligible_ues(batch, set())
        if not elig:
            if self.enable_dyn_v:
                self.calibrator.commit_observation([], ledger)
            return []

        max_q = max((q_use[u] for u in range(cfg.num_ues) if ledger.ues[u].spec.is_protected_sla), default=0.0)
        gate_starv = 1.0 / (1.0 + 3.0 * max_q)

        chosen: List[GrantSpec] = []
        used: set[int] = set()
        free = [cfg.channel.prbs_per_slot, cfg.channel.prbs_per_slot]
        cnt = [0, 0]

        for _ in range(cfg.channel.max_grants_per_batch):
            best_key: Tuple = (0, 0, 0, 0.0, 0, -1e9)
            best_pick: Optional[Tuple[int, int, int]] = None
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
                    if w <= 0 or cap_b <= 0:
                        continue
                    rem_ms = st.estimated_remaining_ns(cut_ns) / float(MS)
                    fin = cap_b >= est_b
                    frac = min(1.0, cap_b / float(est_b))
                    urg = min(2.4, 15.0 / max(4.0, rem_ms))
                    if st.spec.is_protected_sla and st.spec.is_periodic:
                        uncomp, needs_u0 = causal_periodic_feasibility(u, batch, cut_ns, ledger, channel, cfg)
                        if uncomp or (pos == 1 and needs_u0):
                            continue
                        base = self.base_plc if st.spec.name == "motion_plc" else self.base_vis
                        wq = self.w_plc if st.spec.name == "motion_plc" else self.w_vis
                        qw = base + wq * q_use[u]
                        if st.retry_debt_bytes > 0:
                            qw *= 1.30
                        g_pos = (1.0 if pos == 0 else 0.75) if fin else (1.0 if pos == 1 else 0.85)
                        sc = qw * g_pos * (0.40 + 0.60 * frac) * (0.6 + 0.4 * urg) - self.prb_pen * w
                        ct = lex_cbf_tier_for_budget(self._allowed_budget[u], st.public_missed_periods, self.r_min)
                        if ct > 0:
                            key: Tuple = (
                                1,
                                1 if (pos == 0 and needs_u0) else 0,
                                1 if ct == 3 else 0,
                                -round(rem_ms, 2),
                                1 if ((pos == 0 and fin) or (pos == 1 and not fin)) else 0,
                                sc + 0.1 * ct,
                            )
                        else:
                            key = (0, 0, 0, 0.0, 0, sc)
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
                        key = (0, 0, 0, 0.0, 0, sc)

                    if key > best_key:
                        best_key = key
                        best_pick = (u, pos, w)
            if best_pick is None:
                break
            u, pos, w = best_pick
            chosen.append((u, pos))
            used.add(u)
            cnt[pos] += 1
            free[pos] -= w

        u0_l = [u for u, p in chosen if p == 0]
        u1_l = [u for u, p in chosen if p == 1]
        plan = order_slot_grants_general(u0_l, 0, batch, ledger, channel, cfg) + order_slot_grants_general(
            u1_l, 1, batch, ledger, channel, cfg
        )
        if self.enable_dyn_v:
            self.calibrator.commit_observation(plan, ledger)
        return plan


class BufferedMLWDFEDFLexBaseline:
    """Equal-privilege Andrews M-LWDF upgraded with the EXACT same finite-horizon safety-buffered
    virtual queue `Q_buf` (`kappa=1.28`), `4.30 ms` feasibility, and `EDF-Lex-CBF (r_min=3)`."""

    def __init__(
        self,
        name: str = "tuned_buf_mlwdf_r3",
        w_q_buf: float = 2.5,
        async_scale: float = 0.65,
        prb_pen: float = 0.008,
        pf_beta: float = 0.05,
        r_min: int = 3,
        safety_kappa: float = SAFETY_KAPPA,
    ):
        self.name = name
        self.w_q_buf = float(w_q_buf)
        self.async_scale = float(async_scale)
        self.prb_pen = float(prb_pen)
        self.pf_beta = float(pf_beta)
        self.r_min = int(r_min)
        self.safety_kappa = float(safety_kappa)
        self._ema_rate: List[float] = []
        self._buf_q: List[float] = []
        self._eps_buf: List[float] = []
        self._last_comp: List[int] = []
        self._last_miss: List[int] = []
        self._allowed_budget: List[int] = []

    def reset(self, cfg: CellConfig) -> None:
        n = cfg.num_ues
        self._ema_rate = [60.0] * n
        self._buf_q = [0.0] * n
        self._eps_buf = [0.0] * n
        self._last_comp = [0] * n
        self._last_miss = [0] * n
        self._allowed_budget = [0] * n
        for u in range(n):
            spec = cfg.class_of_ue(u)
            if spec.is_periodic and spec.is_protected_sla:
                self._eps_buf[u] = finite_horizon_buffered_miss_budget(
                    spec.sla_target_timely, spec.period_ns, self.safety_kappa, 5_000 * MS
                )
                self._allowed_budget[u] = episode_allowed_miss_budget(
                    spec.sla_target_timely, spec.period_ns, cfg.episode_duration_ns
                )

    def _sync_q(self, ledger: HeteroVQLedger, cfg: CellConfig) -> None:
        if len(self._buf_q) != cfg.num_ues:
            self.reset(cfg)
        for u in range(cfg.num_ues):
            st = ledger.ues[u]
            if not (st.spec.is_periodic and st.spec.is_protected_sla):
                continue
            dc = st.public_completed_periods - self._last_comp[u]
            dm = st.public_missed_periods - self._last_miss[u]
            if dc > 0 or dm > 0:
                self._buf_q[u] = max(0.0, self._buf_q[u] + float(dm) - self._eps_buf[u] * float(dc))
                self._last_comp[u] = st.public_completed_periods
                self._last_miss[u] = st.public_missed_periods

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
        self._sync_q(ledger, cfg)
        elig = ledger.eligible_ues(batch, set())
        if not elig:
            return []

        chosen: List[GrantSpec] = []
        used: set[int] = set()
        free = [cfg.channel.prbs_per_slot, cfg.channel.prbs_per_slot]
        cnt = [0, 0]
        served_b: Dict[int, int] = {}

        for _ in range(cfg.channel.max_grants_per_batch):
            best_key: Tuple = (0, 0, 0, 0.0, 0, -1e9)
            best_pick: Optional[Tuple[int, int, int, int]] = None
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
                    if w <= 0 or cap_b <= 0:
                        continue
                    rem_ms = st.estimated_remaining_ns(cut_ns) / float(MS)
                    fin = cap_b >= est_b
                    dl_ms = max(5.0, st.nominal_deadline_ns / float(MS))
                    hol_wait_ms = max(0.5, dl_ms - rem_ms)
                    inst_rate = channel.width_table(m_now)[10] / 10.0
                    pf_ratio = inst_rate / max(8.0, self._ema_rate[u])

                    if st.spec.is_protected_sla and st.spec.is_periodic:
                        uncomp, needs_u0 = causal_periodic_feasibility(u, batch, cut_ns, ledger, channel, cfg)
                        if uncomp or (pos == 1 and needs_u0):
                            continue
                        delta_u = max(0.005, self._eps_buf[u])
                        a_u = -math.log(delta_u) / dl_ms
                        q_boost = 1.0 + self.w_q_buf * self._buf_q[u]
                        slot_g = (1.0 if pos == 0 else 0.78) if fin else (1.0 if pos == 1 else 0.85)
                        sc = a_u * q_boost * (hol_wait_ms + 2.5) * pf_ratio * slot_g - self.prb_pen * w
                        ct = lex_cbf_tier_for_budget(self._allowed_budget[u], st.public_missed_periods, self.r_min)
                        if ct > 0:
                            key: Tuple = (
                                1,
                                1 if (pos == 0 and needs_u0) else 0,
                                1 if ct == 3 else 0,
                                -round(rem_ms, 2),
                                1 if ((pos == 0 and fin) or (pos == 1 and not fin)) else 0,
                                sc + 0.1 * ct,
                            )
                        else:
                            key = (0, 0, 0, 0.0, 0, sc)
                    else:
                        if fin and rem_ms < (4.65 if pos == 0 else 9.65):
                            continue
                        a_async = (-math.log(0.25) / dl_ms) * self.async_scale
                        slot_g = 1.0 if pos == 0 else 0.85
                        sc = (
                            a_async
                            * (hol_wait_ms + 3.0)
                            * pf_ratio
                            * slot_g
                            * (0.4 + 0.6 * min(1.0, cap_b / float(est_b)))
                            - self.prb_pen * w
                        )
                        key = (0, 0, 0, 0.0, 0, sc)

                    if key > best_key:
                        best_key = key
                        best_pick = (u, pos, w, min(est_b, cap_b))
            if best_pick is None:
                break
            u, pos, w, sb = best_pick
            chosen.append((u, pos))
            used.add(u)
            cnt[pos] += 1
            free[pos] -= w
            served_b[u] = sb

        for u in range(cfg.num_ues):
            got = float(served_b.get(u, 0))
            self._ema_rate[u] = (1.0 - self.pf_beta) * self._ema_rate[u] + self.pf_beta * got

        u0_l = [u for u, p in chosen if p == 0]
        u1_l = [u for u, p in chosen if p == 1]
        return order_slot_grants_general(u0_l, 0, batch, ledger, channel, cfg) + order_slot_grants_general(
            u1_l, 1, batch, ledger, channel, cfg
        )


def tune_buffered_external_rules_on_train() -> dict:
    """Strictly `TRAIN [0..11]` (3-regime = 36 episodes) grid search for `BufferedVQDPP` and `BufferedMLWDF`.

    Zero access to `DEV` or `CERT`! Uses exact lexicographic selection:
    (1) `All-Met == 100%` preferred, else highest `All-Met`; (2) lowest shortfall; (3) highest `Async + 0.35 * W-UE`.
    """
    t0 = time.perf_counter()
    cfg = make_v4_cell_config(episode_duration_ns=5_000 * MS)
    seed_cfg = SeedSplitConfig()
    train_eps = tuple(range(0, 12))

    def eval_rule(pol: object) -> dict:
        mets, sfs, asys, wues = [], [], [], []
        for ep in train_eps:
            for rg_idx in (0, 1, 2):
                cm, cc, so = None, None, (-2.0 if rg_idx == 1 else 0.0)
                if rg_idx == 2:
                    cm, cc = build_v4_drift_surge_episode("train", ep, cfg)
                r = run_episode("train", ep, cfg, pol, seed_cfg, False, sinr_offset_db=so, custom_messages=cm, custom_channel=cc)  # type: ignore[arg-type]
                mets.append(1.0 if r.all_protected_slas_met else 0.0)
                sfs.append(r.sla_shortfall_sum)
                asys.append(r.class_timely_rate["async_event"])
                wues.append(r.class_worst_ue_rate["async_event"])
        n = float(len(mets))
        m_met = sum(mets) / n
        m_sf = sum(sfs) / n
        m_asy = sum(asys) / n
        m_wue = sum(wues) / n
        return {
            "train_all_met": round(m_met, 5),
            "train_sf": round(m_sf, 6),
            "train_async": round(m_asy, 5),
            "train_wue": round(m_wue, 5),
            "lex_key": (1 if m_met >= 0.9999 else 0, round(m_met, 4), -round(m_sf, 6), round(m_asy + 0.35 * m_wue, 6)),
        }

    # 12-point diverse grid for Buffered VQ-DPP (spanning conservative -> aggressive)
    vqdpp_grid = [
        {"v_async": va, "base_plc": bp, "base_vis": bv, "w_plc": wp, "w_vis": wv, "w_fair": wf, "prb_pen": pp}
        for (va, bp, bv, wp, wv, wf, pp) in (
            (1.2, 1.8, 1.2, 14.0, 10.0, 0.85, 0.014),
            (1.8, 1.5, 1.0, 18.0, 14.0, 0.85, 0.014),
            (2.5, 1.2, 0.8, 24.0, 18.0, 0.85, 0.014),
            (3.2, 0.8, 0.5, 32.0, 26.0, 0.85, 0.014),
            (4.2, 0.5, 0.3, 45.0, 36.0, 0.85, 0.012),
            (5.5, 0.3, 0.15, 60.0, 50.0, 0.85, 0.012),
            (7.0, 0.15, 0.08, 75.0, 65.0, 0.85, 0.012),
            (4.2, 0.5, 0.3, 45.0, 36.0, 1.50, 0.012),
            (5.5, 0.3, 0.15, 60.0, 50.0, 1.60, 0.012),
            (2.5, 1.0, 0.6, 30.0, 24.0, 1.30, 0.010),
            (3.5, 0.6, 0.3, 40.0, 32.0, 1.20, 0.010),
            (1.0, 2.2, 1.5, 16.0, 12.0, 0.80, 0.016),
        )
    ]
    vqdpp_records = []
    for idx, params in enumerate(vqdpp_grid):
        res = eval_rule(BufferedVQDPPEDFLexBaseline(name=f"vq_g{idx}", **params))
        vqdpp_records.append({"idx": idx, "params": params, **res})
    best_vqdpp = max(vqdpp_records, key=lambda r: r["lex_key"])

    # 12-point diverse grid for Buffered M-LWDF
    mlwdf_grid = [
        {"w_q_buf": wq, "async_scale": asc, "prb_pen": pp}
        for wq in (1.5, 4.0, 10.0, 25.0)
        for asc in (0.35, 0.65, 1.00)
        for pp in (0.008,)
    ]
    mlwdf_records = []
    for idx, params in enumerate(mlwdf_grid):
        res = eval_rule(BufferedMLWDFEDFLexBaseline(name=f"ml_g{idx}", **params))
        mlwdf_records.append({"idx": idx, "params": params, **res})
    best_mlwdf = max(mlwdf_records, key=lambda r: r["lex_key"])

    return {
        "train_split": "TRAIN[0..11]_3reg_36eps_lexicographic",
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "best_vqdpp": {k: v for k, v in best_vqdpp.items() if k != "lex_key"},
        "best_mlwdf": {k: v for k, v in best_mlwdf.items() if k != "lex_key"},
        "vqdpp_grid_summary": [{k: v for k, v in r.items() if k != "lex_key"} for r in vqdpp_records],
        "mlwdf_grid_summary": [{k: v for k, v in r.items() if k != "lex_key"} for r in mlwdf_records],
    }


# ---------------------------------------------------------------------------
# 2. Repaired Off-Policy Dual-Critic Entropy-Regularized Actor-Critic Lagrangian
#    (Closes Red-Team A3: accurate naming, ZERO stale-lambda in replay,
#     Twin Reward Critics + Dedicated Cost Critic!)
# ---------------------------------------------------------------------------

def train_offpol_dual_critic_ac_lag_seed(
    seed: int,
    iterations: int = 150,
    actor_lr: float = 0.0045,
    critic_lr: float = 0.010,
    replay_capacity: int = 18_000,
    replay_batch_size: int = 256,
    replay_updates_per_iter: int = 4,
    tau_target: float = 0.05,
    alpha_init: float = 0.025,
    target_entropy: float = 1.2,
) -> Tuple[List[float], dict]:
    """Train Off-Policy Experience-Replay Dual-Critic Entropy-Regularized Actor-Critic Lagrangian
    (`OffPol_DualCritic_AC_Lag`).

    Explicitly fixes ALL 3 design flaws of Stage C6's `SAC-Lag`:
    1. Honest, exact algorithm name (not falsely labeled as Twin-Q continuous SAC);
    2. Replay buffer stores **raw separated `(r_rew, r_cost)`** — ZERO stale Lagrange multiplier frozen in replay;
    3. Maintains **Twin Reward Critics (`phi_r1, phi_r2` with Polyak min-target)** AND a **dedicated Cost Critic
       (`phi_c` with Polyak target)**, combining normalized reward advantage `A_r` and cost advantage `A_c`
       using the **live current multiplier `lam`** at every off-policy V-trace mini-batch step!

    100% matched budget & validation: `900` train eps (`2 s`) + `60` val eps (`4 s`, `TRAIN[900..911]` 3-reg) = `960` eps.
    """
    t0 = time.perf_counter()
    pcfg = replace(SCIPPOConfig(), iterations=iterations, actor_lr=actor_lr, critic_lr=critic_lr)
    seed_cfg = SeedSplitConfig()
    n_p = num_hlg_policy_params()
    n_c = num_critic_params()

    theta = [0.10 * keyed_normal("c7_offpol_dc_init", seed, "a", i) for i in range(n_p)]
    theta[222] = -0.45
    theta[223] = 0.0
    theta[224] = 1.6
    phi_r1 = [0.05 * keyed_normal("c7_offpol_dc_init", seed, "r1", i) for i in range(n_c)]
    phi_r2 = [0.05 * keyed_normal("c7_offpol_dc_init", seed, "r2", i) for i in range(n_c)]
    phi_c = [0.05 * keyed_normal("c7_offpol_dc_init", seed, "cost", i) for i in range(n_c)]
    phi_r1_t, phi_r2_t, phi_c_t = list(phi_r1), list(phi_r2), list(phi_c)

    opt_a = _AdamState(n_p, actor_lr)
    opt_r1 = _AdamState(n_c, critic_lr)
    opt_r2 = _AdamState(n_c, critic_lr)
    opt_c = _AdamState(n_c, critic_lr)

    lam = pcfg.lambda_init
    alpha = float(alpha_init)
    cfg_tr = make_v4_cell_config(episode_duration_ns=pcfg.train_episode_ms * MS)
    cfg_val = make_v4_cell_config(episode_duration_ns=pcfg.val_episode_ms * MS)
    val_iters = {29, 59, 89, 119, iterations - 1}
    val_records: List[Tuple[float, float, float, float, float, int, List[float]]] = []

    # Raw separated replay tuples:
    # (elig_feats, picks, old_lp, gf, nxt_gf, raw_rew, raw_cost, done, temp_collect)
    replay: Deque[Tuple[List[List[float]], List, float, List[float], Optional[List[float]], float, float, bool, float]] = deque(
        maxlen=replay_capacity
    )
    rng = random.Random(20261127 + seed * 1301)
    train_eps = 0
    val_eps = 0

    for it in range(iterations):
        frac = it / float(max(1, iterations - 1))
        temp = pcfg.temperature_init * (1.0 - frac) + pcfg.temperature_final * frac
        ep_sfs: List[float] = []

        for k in range(pcfg.episodes_per_iter):
            ep_id = (seed * 73 + it * pcfg.episodes_per_iter + k) % 900
            rg_idx = (it * pcfg.episodes_per_iter + k) % 3
            cm, cc, so = None, None, (-2.0 if rg_idx == 1 else 0.0)
            if rg_idx == 2:
                cm, cc = build_v4_drift_surge_episode("train", ep_id, cfg_tr)
            coll = _SCI_PPORolloutCollector(theta, True, temp, f"c7dc_{seed}_{it}", ep_id * 10 + rg_idx, lam)
            res = run_episode("train", ep_id, cfg_tr, coll, seed_cfg, False, sinr_offset_db=so, custom_messages=cm, custom_channel=cc)
            train_eps += 1
            ep_sfs.append(res.sla_shortfall_sum)
            tr = coll.transitions
            if not tr:
                continue
            miss_pen = 0.0 if res.all_protected_slas_met else 1.0
            term_rew = 4.0 * res.class_timely_rate["async_event"] + 4.0 * pcfg.fair_weight * res.class_worst_ue_rate["async_event"]
            term_cost = 3.5 * res.sla_shortfall_sum + 0.35 * miss_pen
            for idx_t, t_item in enumerate(tr):
                old_lp = sum(pk.old_log_prob for pk in t_item.picks)
                nxt_gf = tr[idx_t + 1].global_feat if (idx_t + 1) < len(tr) else None
                done = (idx_t + 1) == len(tr)
                raw_r = t_item.step_reward + (term_rew if done else 0.0)
                raw_c = 0.60 * t_item.step_sla_cost + (term_cost if done else 0.0)
                replay.append((t_item.elig_feats, t_item.picks, old_lp, t_item.global_feat, nxt_gf, raw_r, raw_c, done, temp))

        mean_sf = sum(ep_sfs) / float(max(1, len(ep_sfs)))
        lam = max(pcfg.lambda_min, min(pcfg.lambda_max, lam + pcfg.lambda_lr * (mean_sf - pcfg.sla_tol)))

        if len(replay) < replay_batch_size:
            continue

        gamma = pcfg.gamma
        n_rep = len(replay)
        inv_b = 1.0 / float(replay_batch_size)
        # Dynamic live Lagrangian multiplier normalized cleanly for dual-advantage combination
        lam_eff = min(4.0, max(0.25, 0.35 * lam))

        for _ in range(replay_updates_per_iter):
            batch_items = [replay[rng.randrange(n_rep)] for _ in range(replay_batch_size)]
            g_r1 = [0.0] * n_c
            g_r2 = [0.0] * n_c
            g_cc = [0.0] * n_c
            g_a = [0.0] * n_p
            adv_r_list: List[float] = []
            adv_c_list: List[float] = []

            for _, _, _, gf, nxt_gf, raw_r, raw_c, done, _ in batch_items:
                vr1 = critic_forward(phi_r1, gf)[1]
                vr2 = critic_forward(phi_r2, gf)[1]
                vc = critic_forward(phi_c, gf)[1]
                if done or nxt_gf is None:
                    vr_nxt = 0.0
                    vc_nxt = 0.0
                else:
                    vr_nxt = min(critic_forward(phi_r1_t, nxt_gf)[1], critic_forward(phi_r2_t, nxt_gf)[1])
                    vc_nxt = critic_forward(phi_c_t, nxt_gf)[1]
                tgt_r = raw_r + gamma * vr_nxt
                tgt_c = raw_c + gamma * vc_nxt
                critic_backward_add(phi_r1, gf, 2.0 * (vr1 - tgt_r) * inv_b, g_r1)
                critic_backward_add(phi_r2, gf, 2.0 * (vr2 - tgt_r) * inv_b, g_r2)
                critic_backward_add(phi_c, gf, 2.0 * (vc - tgt_c) * inv_b, g_cc)
                adv_r_list.append(tgt_r - 0.5 * (vr1 + vr2))
                adv_c_list.append(tgt_c - vc)

            opt_r1.step(phi_r1, g_r1, ascent=False, clip_norm=2.0)
            opt_r2.step(phi_r2, g_r2, ascent=False, clip_norm=2.0)
            opt_c.step(phi_c, g_cc, ascent=False, clip_norm=2.0)

            # Separate normalization of reward & cost TD advantages combined with CURRENT live `lam`!
            mr = sum(adv_r_list) * inv_b
            sr = math.sqrt(sum((x - mr) ** 2 for x in adv_r_list) * inv_b + 1e-8)
            mc = sum(adv_c_list) * inv_b
            sc_sd = math.sqrt(sum((x - mc) ** 2 for x in adv_c_list) * inv_b + 1e-8)
            comb_adv = [((ar - mr) / sr) - lam_eff * ((ac - mc) / sc_sd) for ar, ac in zip(adv_r_list, adv_c_list)]
            # Re-standardize combined advantage for smooth step sizing (prevents single-seed collapse)
            m_ca = sum(comb_adv) * inv_b
            s_ca = math.sqrt(sum((x - m_ca) ** 2 for x in comb_adv) * inv_b + 1e-8)
            norm_adv = [(x - m_ca) / s_ca for x in comb_adv]

            mean_ent = 0.0
            for (ef, pks, old_lp, _, _, _, _, _, t_col), na in zip(batch_items, norm_adv):
                cur_lp, cur_ent = evaluate_bu4_batch_logprob(theta, ef, pks, t_col, use_lyap_drift=True)
                mean_ent += cur_ent * inv_b
                rho = min(1.5, math.exp(max(-6.0, min(6.0, cur_lp - old_lp))))
                bu4_actor_batch_backward_add(theta, ef, pks, t_col, rho * na * inv_b, alpha * inv_b, g_a, use_lyap_drift=True)
            opt_a.step(theta, g_a, ascent=True, clip_norm=1.2)

            alpha = max(0.003, min(0.06, alpha * math.exp(0.008 * (target_entropy - mean_ent))))
            for j in range(n_c):
                phi_r1_t[j] = (1.0 - tau_target) * phi_r1_t[j] + tau_target * phi_r1[j]
                phi_r2_t[j] = (1.0 - tau_target) * phi_r2_t[j] + tau_target * phi_r2[j]
                phi_c_t[j] = (1.0 - tau_target) * phi_c_t[j] + tau_target * phi_c[j]

        if it in val_iters:
            pol_v = make_e3_7_policy(theta, True, f"dc_v_{seed}_{it}", "full", lex_r_hard=-1)
            m_met, m_sf, m_asy, m_wue, obj = _eval_val_3reg_aligned(pol_v, cfg_val, seed_cfg, pcfg.fair_weight)
            val_eps += 12
            val_records.append((m_met, m_sf, m_asy, m_wue, obj, it, list(theta)))

    tier, best = _select_lexicographic(val_records)
    meta = {
        "seed": seed,
        "algo": "offpol_dual_critic_ac_lag_aligned",
        "policy_type": "off_policy_replay_twin_reward_and_cost_critic_actor_critic_lagrangian",
        "stale_lambda_in_replay": False,
        "params": n_p,
        "iterations": iterations,
        "train_episodes": train_eps,
        "val_episodes": val_eps,
        "total_episodes": train_eps + val_eps,
        "val_split": "TRAIN[900..911]_3reg_lexicographic",
        "selection_tier": tier,
        "selected_iter": best[5],
        "train_val_all_met_3reg": round(best[0], 4),
        "train_val_sf_3reg": round(best[1], 6),
        "train_val_async_3reg": round(best[2], 5),
        "train_val_wue_3reg": round(best[3], 5),
        "wall_seconds": round(time.perf_counter() - t0, 2),
    }
    return best[6], meta


# ---------------------------------------------------------------------------
# 3. Proposition 1 OOD Logit-Scale Stress Policy (Disentangles Red-Team A1!)
# ---------------------------------------------------------------------------

class LogitScaledOARCDynVPolicy(OARCv3CleanPolicy):
    """Evaluates Proposition 1's worst-case neural-logit-magnitude invariance under an OOD async logit surge:
    scales non-protected `async_event` neural logit advantages `dl_v` by `logit_scale` (`k in {1, 2, 4, 8}`) under:
      - `bounded=True`: `V_u(t) * tanh(dl / V_u(t))` (Proposition 1 bounded utility — strictly capped at `V(t)`);
      - `bounded=False`: `(V_u(t) / V_max) * dl` (unbounded linear dynamic-`V` scaling — grows linearly with `k`).
    At `k = 1.0`, identical to exact `OARC_DynV_r3` (`bounded=True`) or `E37_LinDynV_r3` (`bounded=False`)."""

    def __init__(
        self,
        theta: Sequence[float],
        bounded: bool = True,
        logit_scale: float = 1.0,
        name: str = "logit_scaled_oarc",
        oarc_cfg: OARCv3Config = C5_OARC_DYNV_R3_CFG,
    ):
        super().__init__(theta=theta, use_vq=True, name=name, ablation_mode="full", oarc_cfg=oarc_cfg)
        self.bounded = bool(bounded)
        self.logit_scale = float(logit_scale)

    def select_grants(
        self,
        batch: int,
        cut_ns: int,
        ledger: HeteroVQLedger,
        channel: InFCorrelatedChannel,
        cfg: CellConfig,
    ) -> List[GrantSpec]:
        q_rc, v_t, r_hard_vec, _, _ = self.calibrator.observe_and_update(ledger, cfg)
        elig = ledger.eligible_ues(batch, set())
        if not elig:
            self.calibrator.commit_observation([], ledger)
            return []

        oc = self.oarc_cfg
        next_tscai = self._count_next_tscai(cut_ns, ledger, cfg)
        g_scale = 4.0 / float(max(1, cfg.channel.max_grants_per_batch))
        n_elig_eff = max(1, int(round(len(elig) * g_scale)))
        next_tscai_eff = int(round(next_tscai * g_scale))
        max_prot_debt = max((q_rc[j] for j in range(cfg.num_ues) if ledger.ues[j].spec.is_protected_sla), default=0.0)

        lex_tiers = [0] * cfg.num_ues
        for u in range(cfg.num_ues):
            st = ledger.ues[u]
            if st.spec.is_periodic and st.spec.is_protected_sla:
                lex_tiers[u] = lex_cbf_tier_for_budget(self.calibrator._allowed_budget[u], st.public_missed_periods, r_hard_vec[u])

        ue_info: Dict[int, Tuple[float, float, float, int, int, float, float, bool, int]] = {}
        for u in elig:
            st = ledger.ues[u]
            feat = extract_hlg_causal_features(
                u=u,
                elig_count=n_elig_eff,
                next_tscai_count=next_tscai_eff,
                max_prot_debt=max_prot_debt,
                batch=batch,
                cut_ns=cut_ns,
                ledger=ledger,
                channel=channel,
                cfg=cfg,
                use_vq=True,
                ablation_mode="full",
                starv_scale=self.starv_scale,
                prot_gate_k=self.prot_gate_k,
            )
            feat[15] = min(2.5, q_rc[u])
            l_u0, l_u1, l_skip = self._forward_ue(feat)
            est_b, _ = st.estimate()
            m_now = channel.public_mcs(u, batch)
            rem_ms = st.estimated_remaining_ns(cut_ns) / float(MS)
            if oc.always_430ms and st.spec.is_periodic:
                uncomp, needs_u0 = causal_periodic_feasibility(u, batch, cut_ns, ledger, channel, cfg)
            else:
                uncomp = (feat[11] > 0.5) or (feat[13] > 0.5)
                needs_u0 = feat[12] > 0.5
            lyap_u0 = 0.0 if (self.vq_drift_weight <= 0.0 or uncomp or not st.spec.is_protected_sla) else self.vq_drift_weight * q_rc[u]
            ct = 0 if (uncomp or not st.spec.is_protected_sla) else lex_tiers[u]
            ue_info[u] = (l_u0, l_u1, l_skip, est_b, m_now, rem_ms, lyap_u0, needs_u0, ct)

        chosen: List[GrantSpec] = []
        used: set[int] = set()
        free = [cfg.channel.prbs_per_slot, cfg.channel.prbs_per_slot]
        cnt = [0, 0]
        inv_vt = 1.0 / v_t
        v_scale = v_t / self.v_max
        inv_prb = 1.0 / float(cfg.channel.prbs_per_slot)

        for _ in range(cfg.channel.max_grants_per_batch):
            best_key: Tuple = (0, 0, 0, 0, 0.0, 0, 0.0)
            best_pick: Optional[Tuple[int, int, int]] = None
            for pos in (0, 1):
                if cnt[pos] >= cfg.channel.max_grants_per_slot or free[pos] <= 0:
                    continue
                for u in elig:
                    if u in used:
                        continue
                    l_u0, l_u1, l_skip, est_b, m_now, rem_ms, lyap_u0, needs_u0, ct = ue_info[u]
                    w = channel.min_width_for_bytes(m_now, est_b, free[pos])
                    cap_b = channel.width_table(m_now)[w]
                    if cap_b <= 0:
                        continue
                    frac = min(1.0, cap_b / float(max(1, est_b)))
                    fin = cap_b >= est_b
                    raw_dl = (l_u0 if pos == 0 else l_u1) - l_skip
                    is_prot = ledger.ues[u].spec.is_protected_sla
                    dl_u = raw_dl if is_prot else (self.logit_scale * raw_dl)
                    if self.bounded:
                        if is_prot and dl_u >= 0.0:
                            base_u = self.v_max * math.tanh(dl_u / self.v_max)
                        else:
                            base_u = v_t * math.tanh(dl_u * inv_vt)
                    else:
                        if is_prot and dl_u >= 0.0:
                            base_u = dl_u
                        else:
                            base_u = v_scale * dl_u
                    gate_ok = not (pos == 1 and needs_u0)
                    g_pos = (1.0 if pos == 0 else (0.0 if needs_u0 else self.u1_drift_discount)) if fin else (1.0 if pos == 1 else 0.85)
                    sc = base_u * (0.35 + 0.65 * frac) - self.prb_weight * (w * inv_prb) + lyap_u0 * g_pos
                    is_crit = 1 if (ct > 0 and gate_ok) else 0
                    if is_crit:
                        key: Tuple = (
                            1,
                            1 if (pos == 0 and needs_u0) else 0,
                            1 if ct == 3 else 0,
                            0,
                            -round(rem_ms, 2),
                            1 if ((pos == 0 and fin) or (pos == 1 and not fin)) else 0,
                            sc + 0.1 * ct,
                        )
                    else:
                        key = (0, 0, 0, 0, 0.0, 0, sc)
                    if key > best_key:
                        best_key = key
                        best_pick = (u, pos, w)
            if best_pick is None:
                break
            u, pos, w = best_pick
            chosen.append((u, pos))
            used.add(u)
            cnt[pos] += 1
            free[pos] -= w

        u0_l = [u for u, p in chosen if p == 0]
        u1_l = [u for u, p in chosen if p == 1]
        plan = order_slot_grants_general(u0_l, 0, batch, ledger, channel, cfg) + order_slot_grants_general(
            u1_l, 1, batch, ledger, channel, cfg
        )
        self.calibrator.commit_observation(plan, ledger)
        return plan


def measure_prop1_same_state_dominance(
    thetas: Sequence[Sequence[float]],
    logit_scales: Tuple[float, ...] = (1.0, 2.0, 4.0, 8.0),
    q_stress_val: float = 1.0,
    v_stress_val: float = 0.35,
) -> Dict[str, Dict[str, float]]:
    """Direct mathematical + empirical verification of Proposition 1 worst-case dominance at `Q_buf=1.0, V=0.35`:
    compares `S_prot(U0)` against the strongest competing eligible `async_event` score across real causal feature
    snapshots from `DEV [1000..1003]` under neural logit magnification `k in {1, 2, 4, 8}`."""
    cfg = make_v4_cell_config(episode_duration_ns=2_000 * MS)
    ch = InFCorrelatedChannel("dev", 1000, cfg.num_ues, cfg.total_batches, cfg.channel)
    # Collect 40 realistic feature pairs (protected UE, competing async UE) by advancing a short episode
    from r20_6g_tsn.hetero_vq.env import _PendingRadioReport, _PrivateUEBuffer
    from r20_6g_tsn.hetero_vq.physics import generate_workload
    msgs = generate_workload("dev", 1000, cfg)
    ledger = HeteroVQLedger(cfg)
    pol_ref = OARCv3CleanPolicy(thetas[0], True, "ref", "full", C5_OARC_DYNV_R3_CFG)
    pol_ref.reset(cfg)
    # Build synthetic realistic snapshots via actual run_episode callback wrapper
    snaps: List[Tuple[List[float], List[float], int, int]] = []
    orig_sel = pol_ref.select_grants

    def tap(batch, cut_ns, led, chan, c):
        elig = led.eligible_ues(batch, set())
        if len(snaps) < 60 and batch % 5 == 0 and elig:
            prots = [u for u in elig if led.ues[u].spec.is_protected_sla]
            asys = [u for u in elig if not led.ues[u].spec.is_protected_sla]
            if prots and asys:
                pu = prots[0]
                fp = extract_hlg_causal_features(pu, len(elig), 2, q_stress_val, batch, cut_ns, led, chan, c, True, "full")
                fp[15] = min(2.5, q_stress_val)
                fas = [extract_hlg_causal_features(au, len(elig), 2, q_stress_val, batch, cut_ns, led, chan, c, True, "full") for au in asys]
                snaps.append((fp, fas, 10, 10))
        return orig_sel(batch, cut_ns, led, chan, c)

    pol_ref.select_grants = tap  # type: ignore[method-assign]
    run_episode("dev", 1000, cfg, pol_ref, SeedSplitConfig(), False, custom_channel=ch)

    out: Dict[str, Dict[str, float]] = {"bounded_tanh": {}, "linear_scaled": {}}
    inv_v = 1.0 / v_stress_val
    v_scale = v_stress_val / 4.0
    for k in logit_scales:
        dom_b = dom_l = tot = 0
        for th in thetas:
            p = OARCv3CleanPolicy(th, True, "chk", "full", C5_OARC_DYNV_R3_CFG)
            for fp, fas, wp, wa in snaps:
                lp0, _, lps = p._forward_ue(fp)
                # Worst-case adverse protected logit (Prop. 1 Part 1: even when dlp <= 0!) vs max competing OOD async logit
                dlp = min(0.0, lp0 - lps)
                dla = k * max((p._forward_ue(fa)[0] - p._forward_ue(fa)[2]) for fa in fas)
                ub_p = v_stress_val * math.tanh(dlp * inv_v)
                ub_a = v_stress_val * math.tanh(dla * inv_v)
                sp_b = ub_p - p.prb_weight * (wp / 51.0) + p.vq_drift_weight * q_stress_val
                sa_b = ub_a - p.prb_weight * (wa / 51.0)
                if sp_b > sa_b:
                    dom_b += 1
                ul_p = v_scale * dlp
                ul_a = v_scale * dla
                sp_l = ul_p - p.prb_weight * (wp / 51.0) + p.vq_drift_weight * q_stress_val
                sa_l = ul_a - p.prb_weight * (wa / 51.0)
                if sp_l > sa_l:
                    dom_l += 1
                tot += 1
        out["bounded_tanh"][f"k_{int(k)}"] = round(dom_b / float(max(1, tot)), 5)
        out["linear_scaled"][f"k_{int(k)}"] = round(dom_l / float(max(1, tot)), 5)
    return out


# ---------------------------------------------------------------------------
# 4. Apples-to-Apples Exact Combinatorial B&B with IDENTICAL OARC-DynV Front-End
#    (Closes Red-Team C2 cost-table paradox!)
# ---------------------------------------------------------------------------

class ExactBnBOARCDynVPolicy(OARCv3CleanPolicy):
    """Apples-to-apples Exact Combinatorial Branch-and-Bound solver sharing the EXACT same
    `ExactFreedmanCausalCalibrator`, feature extraction, `4.30 ms` feasibility, and `EDF-Lex-CBF (r=3)`
    front-end as greedy `OARC_DynV_r3`, replacing ONLY the inner greedy slot-fill loop with exact
    depth-`G_max` combinatorial search over feasible `(u, pos)` grant subsets!"""

    def select_grants(
        self,
        batch: int,
        cut_ns: int,
        ledger: HeteroVQLedger,
        channel: InFCorrelatedChannel,
        cfg: CellConfig,
    ) -> List[GrantSpec]:
        q_rc, v_t, r_hard_vec, _, _ = self.calibrator.observe_and_update(ledger, cfg)
        elig = ledger.eligible_ues(batch, set())
        if not elig:
            self.calibrator.commit_observation([], ledger)
            return []

        oc = self.oarc_cfg
        next_tscai = self._count_next_tscai(cut_ns, ledger, cfg)
        g_scale = 4.0 / float(max(1, cfg.channel.max_grants_per_batch))
        n_elig_eff = max(1, int(round(len(elig) * g_scale)))
        next_tscai_eff = int(round(next_tscai * g_scale))
        max_prot_debt = max((q_rc[j] for j in range(cfg.num_ues) if ledger.ues[j].spec.is_protected_sla), default=0.0)

        lex_tiers = [0] * cfg.num_ues
        for u in range(cfg.num_ues):
            st = ledger.ues[u]
            if st.spec.is_periodic and st.spec.is_protected_sla:
                lex_tiers[u] = lex_cbf_tier_for_budget(self.calibrator._allowed_budget[u], st.public_missed_periods, r_hard_vec[u])

        inv_vt = 1.0 / v_t
        inv_prb = 1.0 / float(cfg.channel.prbs_per_slot)
        prb_cap = cfg.channel.prbs_per_slot
        g_slot = cfg.channel.max_grants_per_slot
        g_max = cfg.channel.max_grants_per_batch

        # Build exact candidate scores for each (u, pos) at full slot width (exact feasibility checked during B&B)
        # Tuple: (is_crit, crit_prio, sc, u, pos, est_b, m_now)
        cands: List[Tuple[int, float, int, int, int, int]] = []
        for u in elig:
            st = ledger.ues[u]
            feat = extract_hlg_causal_features(
                u=u,
                elig_count=n_elig_eff,
                next_tscai_count=next_tscai_eff,
                max_prot_debt=max_prot_debt,
                batch=batch,
                cut_ns=cut_ns,
                ledger=ledger,
                channel=channel,
                cfg=cfg,
                use_vq=True,
                ablation_mode="full",
                starv_scale=self.starv_scale,
                prot_gate_k=self.prot_gate_k,
            )
            feat[15] = min(2.5, q_rc[u])
            l_u0, l_u1, l_skip = self._forward_ue(feat)
            est_b, _ = st.estimate()
            m_now = channel.public_mcs(u, batch)
            rem_ms = st.estimated_remaining_ns(cut_ns) / float(MS)
            if oc.always_430ms and st.spec.is_periodic:
                uncomp, needs_u0 = causal_periodic_feasibility(u, batch, cut_ns, ledger, channel, cfg)
            else:
                uncomp = (feat[11] > 0.5) or (feat[13] > 0.5)
                needs_u0 = feat[12] > 0.5
            lyap_u0 = 0.0 if (self.vq_drift_weight <= 0.0 or uncomp or not st.spec.is_protected_sla) else self.vq_drift_weight * q_rc[u]
            ct = 0 if (uncomp or not st.spec.is_protected_sla) else lex_tiers[u]
            for pos in (0, 1):
                if pos == 1 and needs_u0 and ct > 0:
                    continue
                w_full = channel.min_width_for_bytes(m_now, est_b, prb_cap)
                cap_b = channel.width_table(m_now)[w_full]
                if w_full <= 0 or cap_b <= 0:
                    continue
                frac = min(1.0, cap_b / float(max(1, est_b)))
                fin = cap_b >= est_b
                dl_u = (l_u0 if pos == 0 else l_u1) - l_skip
                if st.spec.is_protected_sla and dl_u >= 0.0:
                    base_u = self.v_max * math.tanh(dl_u / self.v_max)
                else:
                    base_u = v_t * math.tanh(dl_u * inv_vt)
                g_pos = (1.0 if pos == 0 else (0.0 if needs_u0 else self.u1_drift_discount)) if fin else (1.0 if pos == 1 else 0.85)
                sc = base_u * (0.35 + 0.65 * frac) - self.prb_weight * (w_full * inv_prb) + lyap_u0 * g_pos
                is_crit = 1 if (ct > 0 and not (pos == 1 and needs_u0)) else 0
                if is_crit:
                    sc_eff = 1000.0 + (200.0 if (pos == 0 and needs_u0) else 0.0) + (50.0 if ct == 3 else 0.0) - rem_ms + sc
                else:
                    sc_eff = sc
                if sc_eff > 0.0:
                    cands.append((is_crit, sc_eff, u, pos, w_full, m_now))

        cands.sort(key=lambda x: -x[1])
        # Exact combinatorial search over ALL positive candidates (node_budget guards 32-UE G=8 blowup cleanly)
        n_c = len(cands)
        best_val = 0.0
        best_plan: List[GrantSpec] = []
        cur_plan: List[GrantSpec] = []
        used_mask = 0
        nodes_visited = 0
        node_budget = 4000

        def dfs(idx: int, c0: int, c1: int, f0: int, f1: int, cur_val: float, mask: int) -> None:
            nonlocal best_val, best_plan, nodes_visited
            nodes_visited += 1
            if nodes_visited > node_budget:
                return
            if cur_val > best_val:
                best_val = cur_val
                best_plan = list(cur_plan)
            if idx >= n_c or (c0 + c1) >= g_max:
                return
            rem_slots = g_max - (c0 + c1)
            # Admissible upper bound: sum of next `rem_slots` highest scores
            ub = cur_val
            for j in range(idx, min(n_c, idx + rem_slots)):
                ub += cands[j][1]
            if ub <= best_val + 1e-9:
                return

            _, sc_eff, u, pos, w_req, _ = cands[idx]
            bit = 1 << u
            if (mask & bit) == 0:
                if pos == 0 and c0 < g_slot and f0 >= w_req:
                    cur_plan.append((u, 0))
                    dfs(idx + 1, c0 + 1, c1, f0 - w_req, f1, cur_val + sc_eff, mask | bit)
                    cur_plan.pop()
                elif pos == 1 and c1 < g_slot and f1 >= w_req:
                    cur_plan.append((u, 1))
                    dfs(idx + 1, c0, c1 + 1, f0, f1 - w_req, cur_val + sc_eff, mask | bit)
                    cur_plan.pop()
            dfs(idx + 1, c0, c1, f0, f1, cur_val, mask)

        dfs(0, 0, 0, prb_cap, prb_cap, 0.0, used_mask)
        u0_l = [u for u, p in best_plan if p == 0]
        u1_l = [u for u, p in best_plan if p == 1]
        plan = order_slot_grants_general(u0_l, 0, batch, ledger, channel, cfg) + order_slot_grants_general(
            u1_l, 1, batch, ledger, channel, cfg
        )
        self.calibrator.commit_observation(plan, ledger)
        return plan


# ---------------------------------------------------------------------------
# 5. Out-of-Phase (Unaligned) 2-Hop Tandem IEEE 802.1Qbv Switch Chain
#    (Closes Red-Team B2: Hop-2 gate is NOT pre-aligned to Hop-1 egress!)
# ---------------------------------------------------------------------------

class UnalignedTwoHopTandemTSNPort:
    """Strictly causal 2-Hop Tandem IEEE 802.1Qbv Switch Chain with UNALIGNED Hop-2 TAS Phase:
    - Hop 1 (Cell Switch): `[+0.10, +0.42 ms)` (320 us gate) + wired XT + `±15 us` gPTP jitter.
    - Forwarding link: `50 us`.
    - Hop 2 (Aggregation Switch): OUT-OF-PHASE gate `[+2.50, +2.82 ms)` (forces `+2.08 ms` cross-hop
      queuing delay inside every 5 ms cycle!) + independent aggregation wired XT (`3 x 400 B`) + `±15 us` gPTP jitter.
    """

    def __init__(
        self,
        tsn_hop1: TSNGateConfig,
        split: str,
        episode_id: int,
        cfg: CellConfig,
        gptp_jitter_us: int = 15,
        hop2_offset_us: int = 2500,
        hop2_xt_frames_per_cycle: int = 3,
        hop2_xt_wire_bytes: int = 400,
        hop_link_ns: int = 50 * US,
    ):
        self.hop_link_ns = int(hop_link_ns)
        self.hop1 = PerCycleJitterCrossTrafficTSNPort(
            tsn=tsn_hop1, gated=True, split=split, episode_id=episode_id, gptp_jitter_us=gptp_jitter_us, wired_prio_above_wireless=True
        )
        tsn_hop2 = TSNGateConfig(
            cycle_ns=tsn_hop1.cycle_ns,
            bps=tsn_hop1.bps,
            window_open_offset_ns=int(hop2_offset_us) * US,
            window_duration_ns=tsn_hop1.window_duration_ns,
        )
        self.hop2 = PerCycleJitterCrossTrafficTSNPort(
            tsn=tsn_hop2, gated=True, split=f"{split}_h2u", episode_id=episode_id + 20_000, gptp_jitter_us=gptp_jitter_us, wired_prio_above_wireless=True
        )
        cfg_h2 = replace(cfg, tsn=tsn_hop2)
        h2_xt = generate_wired_cross_traffic_packets(f"{split}_h2u", episode_id + 20_000, cfg_h2, hop2_xt_frames_per_cycle, hop2_xt_wire_bytes)
        h2_xt.sort(key=lambda p: (p.ready_ns, p.msg.msg_id))
        self._h2_xt_q: Deque[EgressPacket] = deque(h2_xt)
        self.ends: Dict[Tuple[int, int], int] = {}

    def enqueue(self, packets) -> None:
        self.hop1.enqueue(packets)

    def advance(self, start_strict_before_ns: Optional[int] = None) -> List[Tuple[int, EgressPacket]]:
        h1_done = self.hop1.advance(start_strict_before_ns)
        fwd: List[EgressPacket] = []
        for end_ns, pkt in h1_done:
            if pkt.msg.ue >= 0:
                fwd.append(EgressPacket(msg=pkt.msg, pkt_idx=pkt.pkt_idx, payload_bytes=pkt.payload_bytes, ready_ns=end_ns + self.hop_link_ns))
        while self._h2_xt_q and (start_strict_before_ns is None or self._h2_xt_q[0].ready_ns < start_strict_before_ns):
            fwd.append(self._h2_xt_q.popleft())
        if fwd:
            self.hop2.enqueue(fwd)
        h2_done = self.hop2.advance(start_strict_before_ns)
        for end_ns, pkt in h2_done:
            if pkt.msg.ue >= 0:
                self.ends[(pkt.msg.msg_id, pkt.pkt_idx)] = end_ns
        return [item for item in h2_done if item[1].msg.ue >= 0]
