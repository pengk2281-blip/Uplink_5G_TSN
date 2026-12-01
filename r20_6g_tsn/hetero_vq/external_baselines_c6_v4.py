"""Stage C6 External Strong Baselines, Off-Policy Safe-RL (`SAC-Lag`), Wide-PPO Wrapper & Counterfactual Mechanism Audit.

Zero edits to any locked E4 / E4.1 / E5 / C1 / C2 / C3 / C4 / C5 file. Implements:
1. Standard / Classic External Wireless-TSN Baselines (100% Equal Causal Observation & Action Space):
   - `CGType1PFBaseline`: 3GPP Rel-16/18 Configured-Grant Type-1 static periodic reservation + dynamic Proportional Fairness (PF).
   - `MLWDFEDFLexBaseline`: Classic Andrews et al. Modified-Largest-Weighted-Delay-First (M-LWDF) + equal-privilege 4.30 ms feasibility & `EDF-Lex-CBF (r=3)`.
   - `StandardVQDPPEDFLexBaseline`: Standard 1-step Lyapunov VQ-DPP + equal-privilege 4.30 ms feasibility & `EDF-Lex-CBF (r=3)`.
2. Architecture Ablation & Safe-RL Wrappers:
   - `UnboundedUtilityOARCDynVPolicy`: Replaces `V * tanh(dl / V)` with unbounded linear logits (`-BoundedUtility` ablation testing Prop. 1).
   - `WideOARCDynVPolicy`: Wraps frozen 533-param `Wide-PPO H=24` checkpoints from Stage C3 under `Static_r3` and `OARC_DynV_r3`.
3. Off-Policy Experience-Replay Safe-RL Baseline (`train_sac_lag_aligned_seed`):
   - Soft Actor-Critic Lagrangian (`SAC-Lag-BU4`) with experience replay buffer (20k transitions), Polyak target critic,
     entropy-regularized soft policy gradient (adaptive entropy temperature `alpha`), and primal-dual SLA multiplier `lambda`.
   - 100% Matched Budget & Validation: `900` train eps (`2 s`) + `60` val eps (`4 s`, exact `TRAIN [900..911]` 3-regime lexicographic selection) = `960` total eps.
4. Counterfactual Mechanism Activation & Override Audit (`run_c6_mechanism_audit`):
   - Directly answers Reviewer Q4 (*"Are safety filtering and online calibration truly active under stress, or dormant?"*)
     by comparing `OARC_DynV_r3` at every non-empty batch against exact same-state counterfactuals:
     (a) `NoCBF` (`r_min=-1`) -> exact `Crit-Active%`, `CBF True Batch Override%`, `UE-Set Override%`, `Slot-Move%`, `RL-Unchanged Grant%`;
     (b) `Static_r3` (`enable_dyn_v=False`) -> exact `DynV Active% (V<3.95)`, `DynV Deep% (V<2.0)`, `DynV Counterfactual Action-Change%`, `mean/min V(t)`.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace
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
    DECISION_OFFSET_NS,
    DECODE_FORWARD_NS,
    MS,
    PERIOD_NS,
    SLOT_NS,
    SLOT_OFFSETS_NS,
    SeedSplitConfig,
    make_v4_cell_config,
)
from r20_6g_tsn.hetero_vq.env import GrantSpec, _PendingRadioReport, _PrivateUEBuffer, run_episode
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
from r20_6g_tsn.hetero_vq.physics import (
    AppMessage,
    EgressPacket,
    InFCorrelatedChannel,
    TSNEgressPort,
    generate_workload,
    keyed_normal,
)
from r20_6g_tsn.hetero_vq.ppo_lagrangian import (
    _AdamState,
    _sigmoid,
    _softmax,
    _softplus,
    critic_backward_add,
    critic_forward,
    num_critic_params,
)
from r20_6g_tsn.hetero_vq.safe_rl_capacity_c2_v4 import (
    WIDE_HIDDEN_DIM,
    num_wide_bu4_params,
    wide_actor_forward_ue,
)
from r20_6g_tsn.hetero_vq.safe_rl_fair_c3_v4 import _eval_val_3reg_aligned, _select_lexicographic
from r20_6g_tsn.hetero_vq.sci_extensions_v4 import (
    SCIPPOConfig,
    _BU4Transition,
    _SCI_PPORolloutCollector,
    bu4_actor_batch_backward_add,
    evaluate_bu4_batch_logprob,
    order_slot_grants_general,
)
from r20_6g_tsn.hetero_vq.stage_c5_oarc_dynv_closure_v4 import C5_OARC_DYNV_R3_CFG, C5_STATIC_R3_CFG
from r20_6g_tsn.hetero_vq.stage_e3_7_v4 import E3_7_U1_DISCOUNT, E3_7_V_MAX, make_e3_7_policy
from r20_6g_tsn.hetero_vq.vq_ledger import HeteroVQLedger
from r20_6g_tsn.hetero_vq.vq_rl import INPUT_DIM, num_policy_params


# ---------------------------------------------------------------------------
# 1. External Strong Wireless-TSN Baselines (Equal Causal Observation & Action)
# ---------------------------------------------------------------------------

class CGType1PFBaseline:
    """3GPP Rel-16/18 Configured-Grant (CG Type-1) Periodic Reservation + Dynamic PF Baseline.

    - Periodic protected UEs (`motion_plc`, `vision_sensor`) receive deterministic Configured-Grant
      type periodic reservations aligned with their release phase + immediate HARQ retransmission
      protection on `U0` (or `U0`/`U1` for multi-TB vision) whenever they have pending data.
    - Residual unreserved grants/PRBs are dynamically allocated to `async_event` UEs via classic
      Proportional Fairness (`inst_bytes_per_prb / ema_served_rate`, scaled by urgency).
    """

    def __init__(self, name: str = "cg_type1_pf", pf_beta: float = 0.05):
        self.name = name
        self.pf_beta = float(pf_beta)
        self._ema_rate: List[float] = []

    def reset(self, cfg: CellConfig) -> None:
        self._ema_rate = [40.0] * cfg.num_ues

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
        elig = ledger.eligible_ues(batch, set())
        if not elig:
            return []

        cg_prot: List[Tuple[int, int, float, int, bool, bool]] = []
        async_pf: List[Tuple[float, int]] = []

        for u in elig:
            st = ledger.ues[u]
            est_b, _ = st.estimate()
            if est_b <= 0:
                continue
            m_now = channel.public_mcs(u, batch)
            rem_ms = st.estimated_remaining_ns(cut_ns) / float(MS)
            if st.spec.is_periodic and st.spec.is_protected_sla:
                uncomp, needs_u0 = causal_periodic_feasibility(u, batch, cut_ns, ledger, channel, cfg)
                if uncomp:
                    continue
                cap_full = channel.width_table(m_now)[cfg.channel.prbs_per_slot]
                fin_full = cap_full >= est_b
                is_plc = st.spec.name == "motion_plc"
                is_retx = st.retry_debt_bytes > 0
                # CG Type-1 reserves periodic transmission opportunity immediately upon arrival/retry
                prio = 0 if (needs_u0 or (is_plc and is_retx)) else (1 if is_plc else 2)
                cg_prot.append((prio, 0 if is_retx else 1, rem_ms, u, needs_u0, fin_full))
            else:
                b_per_prb = channel.width_table(m_now)[10] / 10.0
                pf_sc = b_per_prb / max(5.0, self._ema_rate[u])
                urg = 15.0 / max(4.5, rem_ms)
                async_pf.append((-pf_sc * urg, u))

        cg_prot.sort()
        async_pf.sort()

        chosen: List[GrantSpec] = []
        used: set[int] = set()
        free = [cfg.channel.prbs_per_slot, cfg.channel.prbs_per_slot]
        cnt = [0, 0]

        def try_place(u: int, pref_slots: Tuple[int, ...]) -> int:
            if u in used or len(chosen) >= cfg.channel.max_grants_per_batch:
                return 0
            est_b, _ = ledger.ues[u].estimate()
            m_now = channel.public_mcs(u, batch)
            for pos in pref_slots:
                if cnt[pos] >= cfg.channel.max_grants_per_slot or free[pos] <= 0:
                    continue
                w = channel.min_width_for_bytes(m_now, est_b, free[pos])
                cap_b = channel.width_table(m_now)[w]
                if w <= 0 or cap_b <= 0:
                    continue
                chosen.append((u, pos))
                used.add(u)
                cnt[pos] += 1
                free[pos] -= w
                return min(est_b, cap_b)
            return 0

        served_b: Dict[int, int] = {}
        for _, _, _, u, needs_u0, fin_full in cg_prot:
            served_b[u] = try_place(u, (0,) if needs_u0 else ((0, 1) if fin_full else (1, 0)))
        for _, u in async_pf:
            served_b[u] = try_place(u, (0, 1))

        for u in range(cfg.num_ues):
            if not ledger.ues[u].spec.is_protected_sla:
                got_b = float(served_b.get(u, 0))
                self._ema_rate[u] = (1.0 - self.pf_beta) * self._ema_rate[u] + self.pf_beta * got_b

        u0_l = [u for u, p in chosen if p == 0]
        u1_l = [u for u, p in chosen if p == 1]
        return order_slot_grants_general(u0_l, 0, batch, ledger, channel, cfg) + order_slot_grants_general(
            u1_l, 1, batch, ledger, channel, cfg
        )


class MLWDFEDFLexBaseline:
    """Classic Andrews et al. Modified-Largest-Weighted-Delay-First (M-LWDF) + Equal-Privilege `4.30 ms` & `EDF-Lex-CBF (r=3)`.

    Metric: `score_u = a_u * W_u(t) * r_u(t) / R_bar_u(t)` where `a_u = -ln(delta_u) / D_u`
    (`delta_plc=0.02`, `delta_vis=0.10`, `delta_async=0.25`), upgraded with the EXACT same
    `4.30 ms` causal periodic feasibility and `EDF-Lex-CBF (r=3)` safety barrier as `OARC-DynV`.
    """

    def __init__(self, name: str = "mlwdf_edflex_r3", r_min: int = 3, pf_beta: float = 0.05):
        self.name = name
        self.r_min = int(r_min)
        self.pf_beta = float(pf_beta)
        self._ema_rate: List[float] = []
        self._allowed_budget: List[int] = []

    def reset(self, cfg: CellConfig) -> None:
        self._ema_rate = [60.0] * cfg.num_ues
        self._allowed_budget = [0] * cfg.num_ues
        for u in range(cfg.num_ues):
            spec = cfg.class_of_ue(u)
            if spec.is_periodic and spec.is_protected_sla:
                self._allowed_budget[u] = episode_allowed_miss_budget(
                    spec.sla_target_timely, spec.period_ns, cfg.episode_duration_ns
                )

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
                        delta_u = max(0.01, 1.0 - st.spec.sla_target_timely)
                        a_u = -math.log(delta_u) / dl_ms
                        slot_g = (1.0 if pos == 0 else 0.78) if fin else (1.0 if pos == 1 else 0.85)
                        sc = a_u * (hol_wait_ms + 2.0) * pf_ratio * slot_g - 0.005 * w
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
                        a_async = -math.log(0.25) / dl_ms
                        slot_g = 1.0 if pos == 0 else 0.85
                        sc = a_async * (hol_wait_ms + 3.0) * pf_ratio * slot_g * (0.4 + 0.6 * min(1.0, cap_b / float(est_b))) - 0.005 * w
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


class StandardVQDPPEDFLexBaseline:
    """Standard 1-Step Lyapunov Drift-Plus-Penalty (`MyopicVQDPP`) Upgraded with Equal-Privilege `4.30 ms` & `EDF-Lex-CBF (r=3)`.

    Provides a completely fair non-learning Lyapunov DPP baseline sharing identical causal feasibility
    and identical `EDF-Lex-CBF (r=3)` safety barrier as `OARC-DynV`.
    """

    def __init__(
        self,
        name: str = "vqdpp_edflex_r3",
        r_min: int = 3,
        v_async: float = 1.35,
        w_sla_plc: float = 8.0,
        w_sla_vision: float = 6.0,
        w_fair: float = 0.85,
        prb_penalty: float = 0.018,
    ):
        self.name = name
        self.r_min = int(r_min)
        self.v_async = float(v_async)
        self.w_sla_plc = float(w_sla_plc)
        self.w_sla_vision = float(w_sla_vision)
        self.w_fair = float(w_fair)
        self.prb_penalty = float(prb_penalty)
        self._allowed_budget: List[int] = []

    def reset(self, cfg: CellConfig) -> None:
        self._allowed_budget = [0] * cfg.num_ues
        for u in range(cfg.num_ues):
            spec = cfg.class_of_ue(u)
            if spec.is_periodic and spec.is_protected_sla:
                self._allowed_budget[u] = episode_allowed_miss_budget(
                    spec.sla_target_timely, spec.period_ns, cfg.episode_duration_ns
                )

    def select_grants(
        self,
        batch: int,
        cut_ns: int,
        ledger: HeteroVQLedger,
        channel: InFCorrelatedChannel,
        cfg: CellConfig,
    ) -> List[GrantSpec]:
        if len(self._allowed_budget) != cfg.num_ues:
            self.reset(cfg)
        elig = ledger.eligible_ues(batch, set())
        if not elig:
            return []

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
                    served_frac = min(1.0, cap_b / float(est_b))
                    urgency = min(2.6, 14.0 / max(3.5, rem_ms))

                    if st.spec.is_protected_sla and st.spec.is_periodic:
                        uncomp, needs_u0 = causal_periodic_feasibility(u, batch, cut_ns, ledger, channel, cfg)
                        if uncomp or (pos == 1 and needs_u0):
                            continue
                        if st.spec.name == "motion_plc":
                            qw = 1.30 + self.w_sla_plc * st.vq_sla_debt
                        else:
                            qw = 0.85 + self.w_sla_vision * st.vq_sla_debt + 0.40 * st.completion_ratio()
                        if st.retry_debt_bytes > 0:
                            qw *= 1.35
                        slot_g = (1.0 if pos == 0 else 0.78) if fin else (1.0 if pos == 1 else 0.85)
                        sc = qw * served_frac * urgency * slot_g - self.prb_penalty * w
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
                        qw = self.v_async + self.w_fair * st.vq_starvation
                        sc = qw * served_frac * urgency * (1.0 if pos == 0 else 0.85) - self.prb_penalty * w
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
        return order_slot_grants_general(u0_l, 0, batch, ledger, channel, cfg) + order_slot_grants_general(
            u1_l, 1, batch, ledger, channel, cfg
        )


# ---------------------------------------------------------------------------
# 2. `-BoundedUtility` Ablation & Wide-PPO (`H=24`, 533 params) OARC-DynV Wrapper
# ---------------------------------------------------------------------------

class UnboundedUtilityOARCDynVPolicy(OARCv3CleanPolicy):
    """Exact `-BoundedUtility` ablation (tests Proposition 1 on identical `E3.7` weights, zero checkpoint confounding):
    replaces `V_u(t) * tanh(dl / V_u(t))` with linear unbounded utility `(V_u(t) / V_max) * dl_u`, removing the
    universal `(-V(t), +V(t))` neural utility bound of Proposition 1."""

    def select_grants(
        self,
        batch: int,
        cut_ns: int,
        ledger: HeteroVQLedger,
        channel: InFCorrelatedChannel,
        cfg: CellConfig,
    ) -> List[GrantSpec]:
        q_rc, v_t, r_hard_vec, _, link_stress = self.calibrator.observe_and_update(ledger, cfg)
        elig = ledger.eligible_ues(batch, set())
        if not elig:
            self.calibrator.commit_observation([], ledger)
            return []

        oc = self.oarc_cfg
        next_tscai = self._count_next_tscai(cut_ns, ledger, cfg)
        g_scale = 4.0 / float(max(1, cfg.channel.max_grants_per_batch))
        n_elig_eff = max(1, int(round(len(elig) * g_scale)))
        next_tscai_eff = int(round(next_tscai * g_scale))
        max_prot_debt = max(
            (q_rc[j] for j in range(cfg.num_ues) if ledger.ues[j].spec.is_protected_sla),
            default=0.0,
        )

        lex_tiers = [0] * cfg.num_ues
        for u in range(cfg.num_ues):
            st = ledger.ues[u]
            if st.spec.is_periodic and st.spec.is_protected_sla:
                lex_tiers[u] = lex_cbf_tier_for_budget(
                    self.calibrator._allowed_budget[u], st.public_missed_periods, r_hard_vec[u]
                )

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
                uncompletable, needs_u0 = causal_periodic_feasibility(u, batch, cut_ns, ledger, channel, cfg)
            else:
                uncompletable = (feat[11] > 0.5) or (feat[13] > 0.5)
                needs_u0 = feat[12] > 0.5
            lyap_u0 = 0.0 if (self.vq_drift_weight <= 0.0 or uncompletable or not st.spec.is_protected_sla) else self.vq_drift_weight * q_rc[u]
            ct = 0 if (uncompletable or not st.spec.is_protected_sla) else lex_tiers[u]
            ue_info[u] = (l_u0, l_u1, l_skip, est_b, m_now, rem_ms, lyap_u0, needs_u0, ct)

        chosen: List[GrantSpec] = []
        used: set[int] = set()
        free = [cfg.channel.prbs_per_slot, cfg.channel.prbs_per_slot]
        cnt = [0, 0]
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
                    finishes_now = cap_b >= est_b
                    dl_u = (l_u0 if pos == 0 else l_u1) - l_skip
                    # UNBOUNDED LINEAR UTILITY (NO tanh bounding -> breaks Proposition 1!)
                    if ledger.ues[u].spec.is_protected_sla and dl_u >= 0.0:
                        base_u = dl_u
                    else:
                        base_u = v_scale * dl_u
                    gate_ok = not (pos == 1 and needs_u0)
                    g_pos = (1.0 if pos == 0 else (0.0 if needs_u0 else self.u1_drift_discount)) if finishes_now else (1.0 if pos == 1 else 0.85)
                    sc = base_u * (0.35 + 0.65 * frac) - self.prb_weight * (w * inv_prb) + lyap_u0 * g_pos
                    is_crit = 1 if (ct > 0 and gate_ok) else 0
                    if is_crit:
                        key: Tuple = (
                            1,
                            1 if (pos == 0 and needs_u0) else 0,
                            1 if ct == 3 else 0,
                            0,
                            -round(rem_ms, 2),
                            1 if ((pos == 0 and finishes_now) or (pos == 1 and not finishes_now)) else 0,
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


class WideOARCDynVPolicy(OARCv3CleanPolicy):
    """Wraps frozen 533-param `Wide-PPO H=24` checkpoints cleanly inside exact `OARCv3CleanPolicy` (`Static_r3` or `OARC_DynV_r3`)."""

    def __init__(
        self,
        theta: Sequence[float],
        name: str = "wide_ppo_oarc_dynv",
        oarc_cfg: OARCv3Config = C5_OARC_DYNV_R3_CFG,
        h_dim: int = WIDE_HIDDEN_DIM,
    ):
        n_p = num_wide_bu4_params(h_dim)
        if len(theta) != n_p:
            raise ValueError(f"Expected {n_p} wide params, got {len(theta)}")
        # Pass dummy 225-len vector to super(), then override forward/weights cleanly
        dummy = [0.0] * num_hlg_policy_params()
        super().__init__(theta=dummy, use_vq=True, name=name, ablation_mode="full", oarc_cfg=oarc_cfg)
        self._wide_theta = [float(x) for x in theta]
        self._h_dim = int(h_dim)
        self.prb_weight = 0.08 * _softplus(self._wide_theta[n_p - 2])
        self.vq_drift_weight = _softplus(self._wide_theta[n_p - 1])

    def _forward_ue(self, feat: Sequence[float]) -> Tuple[float, float, float]:
        _, out = wide_actor_forward_ue(self._wide_theta, feat, self._h_dim)
        return out[0], out[1], out[2]


# ---------------------------------------------------------------------------
# 3. Off-Policy Experience-Replay Safe-RL (`SAC-Lag-BU4`, Matched 960 Eps)
# ---------------------------------------------------------------------------

def train_sac_lag_aligned_seed(
    seed: int,
    iterations: int = 150,
    actor_lr: float = 0.006,
    critic_lr: float = 0.012,
    replay_capacity: int = 20_000,
    replay_batch_size: int = 256,
    replay_updates_per_iter: int = 6,
    tau_target: float = 0.05,
    alpha_init: float = 0.03,
    target_entropy: float = 1.2,
) -> Tuple[List[float], dict]:
    """Train Off-Policy Experience-Replay Entropy-Regularized Actor-Critic Lagrangian (`SAC-Lag-BU4`).

    Strictly aligned to the EXACT same budget and validation protocol as `CEM-BU4`, `PPO-3x`,
    `Wide-PPO H=24`, and `RCPO-Aligned`:
    - `150` iterations x `6` train eps (`2 s`) = `900` train episodes;
    - `5` validation checkpoints x `12` eps (`4 s`, `TRAIN [900..911]` 3-regime lexicographic) = `60` val episodes;
    - Total budget = `960` episodes (vs CEM `968` eps); ZERO access to `DEV` or `CERT`!
    - Off-policy learning: ring replay buffer + Polyak target critic (TD(0) bootstrap) + importance-capped
      off-policy soft actor-critic updates + adaptive entropy temperature `alpha` + primal-dual SLA multiplier.
    """
    t0 = time.perf_counter()
    pcfg = replace(SCIPPOConfig(), iterations=iterations, actor_lr=actor_lr, critic_lr=critic_lr)
    seed_cfg = SeedSplitConfig()
    n_p = num_hlg_policy_params()
    theta = [0.10 * keyed_normal("c6_sac_lag_init", seed, "a", i) for i in range(n_p)]
    theta[222] = -0.45
    theta[223] = 0.0
    theta[224] = 1.6
    phi = [0.05 * keyed_normal("c6_sac_lag_init", seed, "c", i) for i in range(num_critic_params())]
    phi_target = list(phi)
    opt_a = _AdamState(n_p, actor_lr)
    opt_c = _AdamState(num_critic_params(), critic_lr)
    lam = pcfg.lambda_init
    alpha = float(alpha_init)
    cfg_tr = make_v4_cell_config(episode_duration_ns=pcfg.train_episode_ms * MS)
    cfg_val = make_v4_cell_config(episode_duration_ns=pcfg.val_episode_ms * MS)
    val_iters = {29, 59, 89, 119, iterations - 1}
    val_records: List[Tuple[float, float, float, float, float, int, List[float]]] = []

    # Ring replay buffer storing off-policy tuples:
    # (elig_feats, picks, old_lp, global_feat, next_global_feat, step_reward, done, temp_collect)
    replay: Deque[Tuple[List[List[float]], List, float, List[float], Optional[List[float]], float, bool, float]] = deque(maxlen=replay_capacity)
    rng = random.Random(20261127 + seed * 997)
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
            coll = _SCI_PPORolloutCollector(theta, True, temp, f"c6sac_{seed}_{it}", ep_id * 10 + rg_idx, lam)
            res = run_episode("train", ep_id, cfg_tr, coll, seed_cfg, False, sinr_offset_db=so, custom_messages=cm, custom_channel=cc)
            train_eps += 1
            ep_sfs.append(res.sla_shortfall_sum)
            tr = coll.transitions
            if not tr:
                continue
            miss_pen = 0.0 if res.all_protected_slas_met else 1.0
            tr[-1].step_reward += (
                4.0 * res.class_timely_rate["async_event"]
                + 4.0 * pcfg.fair_weight * res.class_worst_ue_rate["async_event"]
                - 3.5 * lam * res.sla_shortfall_sum
                - 0.35 * lam * miss_pen
            )
            for idx_t, t_item in enumerate(tr):
                old_lp = sum(pk.old_log_prob for pk in t_item.picks)
                nxt_gf = tr[idx_t + 1].global_feat if (idx_t + 1) < len(tr) else None
                done = (idx_t + 1) == len(tr)
                r_t = t_item.step_reward - 0.60 * lam * t_item.step_sla_cost
                replay.append(
                    (t_item.elig_feats, t_item.picks, old_lp, t_item.global_feat, nxt_gf, r_t, done, temp)
                )

        # Dual ascent on protected SLA violation
        mean_sf = sum(ep_sfs) / float(max(1, len(ep_sfs)))
        lam = max(pcfg.lambda_min, min(pcfg.lambda_max, lam + pcfg.lambda_lr * (mean_sf - pcfg.sla_tol)))

        if len(replay) < replay_batch_size:
            continue

        # Off-policy mini-batch updates from replay buffer (target critic TD + soft entropy actor)
        gamma = pcfg.gamma
        n_rep = len(replay)
        for _ in range(replay_updates_per_iter):
            idxs = [rng.randrange(n_rep) for _ in range(replay_batch_size)]
            g_c = [0.0] * len(phi)
            g_a = [0.0] * n_p
            advs: List[float] = []
            batch_items = [replay[i] for i in idxs]
            td_targets: List[float] = []
            v_preds: List[float] = []
            for ef, pks, old_lp, gf, nxt_gf, rew, done, _ in batch_items:
                v_cur = critic_forward(phi, gf)[1]
                v_nxt = 0.0 if (done or nxt_gf is None) else critic_forward(phi_target, nxt_gf)[1]
                tgt = rew + gamma * v_nxt
                v_preds.append(v_cur)
                td_targets.append(tgt)
                advs.append(tgt - v_cur)

            # Critic TD loss update
            inv_b = 1.0 / float(replay_batch_size)
            for (_, _, _, gf, _, _, _, _), vp, tgt in zip(batch_items, v_preds, td_targets):
                critic_backward_add(phi, gf, 2.0 * (vp - tgt) * inv_b, g_c)
            opt_c.step(phi, g_c, ascent=False, clip_norm=2.0)

            # Normalize off-policy TD advantages
            m_a = sum(advs) * inv_b
            s_a = math.sqrt(sum((a - m_a) ** 2 for a in advs) * inv_b + 1e-8)
            norm_adv = [(a - m_a) / s_a for a in advs]

            # Importance-capped off-policy soft actor ascent + adaptive entropy temperature
            mean_ent = 0.0
            for (ef, pks, old_lp, _, _, _, _, t_col), na in zip(batch_items, norm_adv):
                cur_lp, cur_ent = evaluate_bu4_batch_logprob(theta, ef, pks, t_col, use_lyap_drift=True)
                mean_ent += cur_ent * inv_b
                rho = min(1.5, math.exp(max(-8.0, min(8.0, cur_lp - old_lp))))
                bu4_actor_batch_backward_add(theta, ef, pks, t_col, rho * na * inv_b, alpha * inv_b, g_a, use_lyap_drift=True)
            opt_a.step(theta, g_a, ascent=True, clip_norm=1.5)

            alpha = max(0.002, min(0.08, alpha * math.exp(0.01 * (target_entropy - mean_ent))))
            for j in range(len(phi)):
                phi_target[j] = (1.0 - tau_target) * phi_target[j] + tau_target * phi[j]

        if it in val_iters:
            pol_v = make_e3_7_policy(theta, True, f"sac_v_{seed}_{it}", "full", lex_r_hard=-1)
            m_met, m_sf, m_asy, m_wue, obj = _eval_val_3reg_aligned(pol_v, cfg_val, seed_cfg, pcfg.fair_weight)
            val_eps += 12
            val_records.append((m_met, m_sf, m_asy, m_wue, obj, it, list(theta)))

    tier, best = _select_lexicographic(val_records)
    meta = {
        "seed": seed,
        "algo": "sac_lag_bu4_aligned",
        "policy_type": "off_policy_replay_soft_actor_critic_lagrangian",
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
# 4. Exact Counterfactual Mechanism Activation & Override Audit (Answers Q4!)
# ---------------------------------------------------------------------------

def _pure_select_without_side_effects(
    pol: OARCv3CleanPolicy,
    q_rc: Sequence[float],
    v_t: float,
    r_hard_val: int,
    use_cbf: bool,
    batch: int,
    cut_ns: int,
    ledger: HeteroVQLedger,
    channel: InFCorrelatedChannel,
    cfg: CellConfig,
) -> Tuple[List[GrantSpec], bool]:
    """Side-effect-free pure grant selection identical to `OARCv3CleanPolicy.select_grants` for counterfactual comparison.

    Returns `(plan, any_crit_active)` at the exact same causal ledger & channel state without mutating `pol.calibrator`.
    """
    elig = ledger.eligible_ues(batch, set())
    if not elig:
        return [], False
    oc = pol.oarc_cfg
    next_tscai = pol._count_next_tscai(cut_ns, ledger, cfg)
    g_scale = 4.0 / float(max(1, cfg.channel.max_grants_per_batch))
    n_elig_eff = max(1, int(round(len(elig) * g_scale)))
    next_tscai_eff = int(round(next_tscai * g_scale))
    max_prot_debt = max((q_rc[j] for j in range(cfg.num_ues) if ledger.ues[j].spec.is_protected_sla), default=0.0)

    lex_tiers = [0] * cfg.num_ues
    if use_cbf and r_hard_val >= 0:
        for u in range(cfg.num_ues):
            st = ledger.ues[u]
            if st.spec.is_periodic and st.spec.is_protected_sla:
                lex_tiers[u] = lex_cbf_tier_for_budget(pol.calibrator._allowed_budget[u], st.public_missed_periods, r_hard_val)

    any_crit = False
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
            starv_scale=pol.starv_scale,
            prot_gate_k=pol.prot_gate_k,
        )
        feat[15] = min(2.5, q_rc[u])
        l_u0, l_u1, l_skip = pol._forward_ue(feat)
        est_b, _ = st.estimate()
        m_now = channel.public_mcs(u, batch)
        rem_ms = st.estimated_remaining_ns(cut_ns) / float(MS)
        if oc.always_430ms and st.spec.is_periodic:
            uncompletable, needs_u0 = causal_periodic_feasibility(u, batch, cut_ns, ledger, channel, cfg)
        else:
            uncompletable = (feat[11] > 0.5) or (feat[13] > 0.5)
            needs_u0 = feat[12] > 0.5
        lyap_u0 = 0.0 if (pol.vq_drift_weight <= 0.0 or uncompletable or not st.spec.is_protected_sla) else pol.vq_drift_weight * q_rc[u]
        ct = 0 if (uncompletable or not st.spec.is_protected_sla) else lex_tiers[u]
        if ct > 0:
            any_crit = True
        ue_info[u] = (l_u0, l_u1, l_skip, est_b, m_now, rem_ms, lyap_u0, needs_u0, ct)

    chosen: List[GrantSpec] = []
    used: set[int] = set()
    free = [cfg.channel.prbs_per_slot, cfg.channel.prbs_per_slot]
    cnt = [0, 0]
    inv_vt = 1.0 / v_t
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
                finishes_now = cap_b >= est_b
                dl_u = (l_u0 if pos == 0 else l_u1) - l_skip
                if ledger.ues[u].spec.is_protected_sla and dl_u >= 0.0:
                    base_u = pol.v_max * math.tanh(dl_u / pol.v_max)
                else:
                    base_u = v_t * math.tanh(dl_u * inv_vt)
                gate_ok = not (pos == 1 and needs_u0)
                g_pos = (1.0 if pos == 0 else (0.0 if needs_u0 else pol.u1_drift_discount)) if finishes_now else (1.0 if pos == 1 else 0.85)
                sc = base_u * (0.35 + 0.65 * frac) - pol.prb_weight * (w * inv_prb) + lyap_u0 * g_pos
                is_crit = 1 if (ct > 0 and gate_ok) else 0
                if is_crit:
                    key: Tuple = (
                        1,
                        1 if (pos == 0 and needs_u0) else 0,
                        1 if ct == 3 else 0,
                        0,
                        -round(rem_ms, 2),
                        1 if ((pos == 0 and finishes_now) or (pos == 1 and not finishes_now)) else 0,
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
    return plan, any_crit


class CounterfactualAuditPolicy(OARCv3CleanPolicy):
    """Bit-exact wrapper around `OARC_DynV_r3` that executes the EXACT same actions while recording
    same-state counterfactual comparisons against `-CBF` (`r=-1`) and `-dyn_v` (`V=4.0`) at every batch!"""

    def __init__(self, theta: Sequence[float], name: str = "oarc_dynv_r3_audit", oarc_cfg: OARCv3Config = C5_OARC_DYNV_R3_CFG):
        super().__init__(theta=theta, use_vq=True, name=name, ablation_mode="full", oarc_cfg=oarc_cfg)
        self.stats: Dict[str, float] = {}

    def reset(self, cfg: CellConfig) -> None:
        super().reset(cfg)
        self.stats = {
            "non_empty_batches": 0.0,
            "total_grants": 0.0,
            "cbf_crit_active_batches": 0.0,
            "cbf_true_override_batches": 0.0,
            "cbf_ue_set_override_batches": 0.0,
            "cbf_slot_only_override_batches": 0.0,
            "cbf_unchanged_grants": 0.0,
            "dynv_active_batches": 0.0,
            "dynv_deep_batches": 0.0,
            "dynv_action_change_batches": 0.0,
            "dynv_ue_set_change_batches": 0.0,
            "v_t_sum": 0.0,
            "v_t_min": self.oarc_cfg.v_max,
        }

    def select_grants(
        self,
        batch: int,
        cut_ns: int,
        ledger: HeteroVQLedger,
        channel: InFCorrelatedChannel,
        cfg: CellConfig,
    ) -> List[GrantSpec]:
        # Run exact actual policy step
        plan = super().select_grants(batch, cut_ns, ledger, channel, cfg)
        elig = ledger.eligible_ues(batch, set())
        if not elig:
            return plan
        q_rc = self.calibrator.q_rc
        v_t = self.calibrator.last_v_t
        r_min = self.oarc_cfg.r_min

        # Verify bit-exact parity of helper with actual plan
        plan_check, any_crit = _pure_select_without_side_effects(self, q_rc, v_t, r_min, True, batch, cut_ns, ledger, channel, cfg)
        assert plan_check == plan, f"Counterfactual audit diverged from live OARC-DynV at batch {batch}!"

        plan_nocbf, _ = _pure_select_without_side_effects(self, q_rc, v_t, -1, False, batch, cut_ns, ledger, channel, cfg)
        plan_nodynv, _ = _pure_select_without_side_effects(self, q_rc, self.oarc_cfg.v_max, r_min, True, batch, cut_ns, ledger, channel, cfg)

        st = self.stats
        st["non_empty_batches"] += 1.0
        st["total_grants"] += float(len(plan))
        st["v_t_sum"] += v_t
        if v_t < st["v_t_min"]:
            st["v_t_min"] = v_t
        if v_t < self.oarc_cfg.v_max - 0.05:
            st["dynv_active_batches"] += 1.0
        if v_t < 2.0:
            st["dynv_deep_batches"] += 1.0

        set_act = set(plan)
        ues_act = {u for u, _ in plan}

        if any_crit:
            st["cbf_crit_active_batches"] += 1.0
        set_nc = set(plan_nocbf)
        ues_nc = {u for u, _ in plan_nocbf}
        if set_act != set_nc:
            st["cbf_true_override_batches"] += 1.0
            if ues_act != ues_nc:
                st["cbf_ue_set_override_batches"] += 1.0
            else:
                st["cbf_slot_only_override_batches"] += 1.0
        st["cbf_unchanged_grants"] += float(len(set_act & set_nc))

        set_nd = set(plan_nodynv)
        ues_nd = {u for u, _ in plan_nodynv}
        if set_act != set_nd:
            st["dynv_action_change_batches"] += 1.0
            if ues_act != ues_nd:
                st["dynv_ue_set_change_batches"] += 1.0

        return plan

    def summary_rates(self) -> dict:
        st = self.stats
        nb = max(1.0, st["non_empty_batches"])
        ng = max(1.0, st["total_grants"])
        return {
            "cbf_crit_active_frac": st["cbf_crit_active_batches"] / nb,
            "cbf_true_override_frac": st["cbf_true_override_batches"] / nb,
            "cbf_ue_set_override_frac": st["cbf_ue_set_override_batches"] / nb,
            "cbf_slot_only_override_frac": st["cbf_slot_only_override_batches"] / nb,
            "rl_unchanged_grant_frac": st["cbf_unchanged_grants"] / ng,
            "dynv_active_frac": st["dynv_active_batches"] / nb,
            "dynv_deep_frac": st["dynv_deep_batches"] / nb,
            "dynv_action_change_frac": st["dynv_action_change_batches"] / nb,
            "dynv_ue_set_change_frac": st["dynv_ue_set_change_batches"] / nb,
            "mean_v_t": st["v_t_sum"] / nb,
            "min_v_t": st["v_t_min"],
        }
