"""Stage E3.6 Method Successor: Bounded-Utility Lyapunov-DPP + Causal Lexicographic CBF (BU-HLG-LexCBF).

Independent, self-contained successor module that leaves ALL 11 frozen Stage E4 (`CERT [2000..2031]`)
locked files completely untouched (bit-for-bit invariant SHA-256).

Addresses the EXACT two root causes diagnosed in frozen Stage E4 (`CERT [2000..2031]`):
1. Bounded-Utility Lyapunov Drift-Plus-Penalty (`Neely 2010` bounded-penalty condition):
     u_base(u, pos) = V_max * tanh((l_pos(x_u) - l_skip(x_u)) / V_max)  in (-V_max, +V_max)
   with TSN-gate-phase-aware unclipped Lyapunov drift residual:
     lb(u, pos) = w_vq * Q_buf_u(t) * max(1.0, min(2.0, 15.0 / max(5.0, rem_ms))) * g_pos
   where g_pos = 1.0 for U0 (catches current 5 ms TSN gate), 0.70 for U1 when not needs_u0
   (misses current gate by +4.6 ms), and 0.0 for U1 when strictly needs_u0.
   Because base RL utility is strictly bounded in (-V_max, +V_max) while Q_buf grows unclipped,
   no random seed can drift MLP output norms to drown out the Lyapunov virtual queue (eliminating
   the cross-seed single-step VQ sensitivity weakness observed on 3/10 seeds in frozen E3.3/E4).
2. Two-Stage Decoupled Causal Lexicographic Control Barrier Filter (`Lex-CBF`, `lex_r_hard = 2`):
   - Disabled during training (`lex_r_hard = -1`) -> ZERO Peltzman risk compensation.
   - Enabled at deployment (`lex_r_hard = 2`, zero tuned continuous gains) using strictly causal
     public remaining episode miss budget R_u(t) = B_u - M_u^pub(t) (pub_ns < cut_ns):
       tier(u, pos) = 3 if R_u == 0 else (2 if R_u == 1 else (1 if R_u <= lex_r_hard else 0))
     restricted to causally completable, gate-feasible protected UE-slot pairs.
   - Lexicographically compares (tier, score) against skip threshold (0, 0.0): safety-critical
     protected UEs cannot be skipped or preempted by non-critical traffic, while RL/VQ still
     orders UEs within each tier and freely optimizes all non-critical grants.
   - Shared 100% symmetrically with non-learning VQ rules (`LexCBFBufferedRuleWrapper`) and with
     matched open-loop `no_vq + Lex-CBF` control (`allow_lex_cbf_when_novq=True`).
"""
from __future__ import annotations

import math
from typing import Dict, List, Sequence, Tuple

from r20_6g_tsn.hetero_vq.baselines import _order_slot_pair
from r20_6g_tsn.hetero_vq.config import CellConfig, MS, PERIOD_NS
from r20_6g_tsn.hetero_vq.env import GrantSpec
from r20_6g_tsn.hetero_vq.hlg_vq_rl import (
    HierarchicalLyapunovVQPolicy,
    episode_allowed_miss_budget,
    extract_hlg_causal_features,
    finite_horizon_buffered_miss_budget,
    num_hlg_policy_params,
)
from r20_6g_tsn.hetero_vq.pareto_v4 import TunableVQDPPPolicy
from r20_6g_tsn.hetero_vq.physics import InFCorrelatedChannel
from r20_6g_tsn.hetero_vq.vq_ledger import HeteroVQLedger


DEFAULT_V_MAX: float = 2.0
DEFAULT_LEX_R_HARD: int = 2
DEFAULT_U1_DRIFT_DISCOUNT: float = 0.70
DEFAULT_CRIT_U0_TIE_BONUS: float = 0.35


def lex_cbf_tier_for_budget(
    allowed_budget: int,
    public_missed_periods: int,
    lex_r_hard: int,
) -> int:
    """Strictly causal discrete-time Control Barrier priority tier from public miss budget.

    Returns:
      0: outside critical barrier zone (R_u > lex_r_hard) or filter disabled (lex_r_hard < 0)
      1: proactive critical guard (2 <= R_u <= lex_r_hard) or already violated (R_u < 0, cap shortfall)
      2: last-chance guard (R_u == 1)
      3: cliff-edge guard (R_u == 0, next miss breaks episode SLA)
    """
    if lex_r_hard < 0:
        return 0
    rem_b = allowed_budget - public_missed_periods
    if rem_b > lex_r_hard:
        return 0
    if rem_b == 0:
        return 3
    if rem_b == 1:
        return 2
    return 1


def causal_periodic_feasibility(
    u: int,
    batch: int,
    cut_ns: int,
    ledger: HeteroVQLedger,
    channel: InFCorrelatedChannel,
    cfg: CellConfig,
) -> Tuple[bool, bool]:
    """Return `(uncompletable, needs_u0)` using exact causal feature definitions (pub_ns < cut_ns)."""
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
    # Multi-grant fragment: check if remaining bytes can finish before deadline
    rho = cfg.channel.temporal_rho
    m_bar = channel.public_mean_mcs(u)
    m_next = max(cfg.channel.min_mcs, min(cfg.channel.max_mcs, int(round(rho * m_now + (1.0 - rho) * m_bar))))
    cap_next = channel.width_table(m_next)[cfg.channel.prbs_per_slot]
    rem_after = est_b - cap_full
    if not st.spec.is_periodic:
        return False, False
    if rem_after <= cap_next:
        uncomp_multi = rem_ms < 9.30
    else:
        uncomp_multi = rem_ms < 14.30 or rem_after > 2 * cap_next
    return uncomp_multi, False


class BoundedUtilityHLGLexCBFPolicy(HierarchicalLyapunovVQPolicy):
    """Bounded-Utility Lyapunov-DPP HLG-VQ-RL with optional deployment-time Causal Lex-CBF Filter.

    Inherits the exact 225-parameter equivariant MLP + PRB + Lyapunov-drift parameterization of
    `HierarchicalLyapunovVQPolicy` without modifying `hlg_vq_rl.py`.
    """

    def __init__(
        self,
        theta: Sequence[float],
        use_vq: bool = True,
        name: str | None = None,
        ablation_mode: str = "full",
        starv_scale: float = 2.0,
        prot_gate_k: float = 3.0,
        safety_kappa: float = 1.28,
        ref_horizon_ns: int = 5_000 * MS,
        v_max: float = DEFAULT_V_MAX,
        lex_r_hard: int = -1,
        u1_drift_discount: float = DEFAULT_U1_DRIFT_DISCOUNT,
        crit_u0_tie_bonus: float = DEFAULT_CRIT_U0_TIE_BONUS,
        allow_lex_cbf_when_novq: bool = False,
        use_edf_lex: bool = False,
        use_vq_urg: bool = True,
    ):
        super().__init__(
            theta=theta,
            use_vq=use_vq,
            name=name or ("bu_hlg_lex_cbf_vq_rl" if use_vq else "bu_hlg_rl_no_vq"),
            ablation_mode=ablation_mode,
            starv_scale=starv_scale,
            prot_gate_k=prot_gate_k,
            safety_kappa=safety_kappa,
            ref_horizon_ns=ref_horizon_ns,
            cbf_gain=0.0,
            cbf_guard_r=3,
            cbf_use_ref_horizon=False,
        )
        self.v_max = float(v_max)
        self.allow_lex_cbf_when_novq = bool(allow_lex_cbf_when_novq)
        if self.ablation_mode == "no_vq" and not self.allow_lex_cbf_when_novq:
            self.lex_r_hard = -1
        else:
            self.lex_r_hard = int(lex_r_hard)
        self.u1_drift_discount = float(u1_drift_discount)
        self.crit_u0_tie_bonus = float(crit_u0_tie_bonus)
        self.use_edf_lex = bool(use_edf_lex)
        self.use_vq_urg = bool(use_vq_urg)

    def _lex_tier_vec(self, ledger: HeteroVQLedger, cfg: CellConfig) -> List[int]:
        n = cfg.num_ues
        if self.lex_r_hard < 0:
            return [0] * n
        if len(self._allowed_budget) != n:
            self.reset(cfg)
        out = [0] * n
        for u in range(n):
            st = ledger.ues[u]
            if not (st.spec.is_periodic and st.spec.is_protected_sla):
                continue
            out[u] = lex_cbf_tier_for_budget(
                self._allowed_budget[u],
                st.public_missed_periods,
                self.lex_r_hard,
            )
        return out

    def select_grants(
        self,
        batch: int,
        cut_ns: int,
        ledger: HeteroVQLedger,
        channel: InFCorrelatedChannel,
        cfg: CellConfig,
    ) -> List[GrantSpec]:
        elig = ledger.eligible_ues(batch, set())
        if not elig:
            return []

        next_tscai = self._count_next_tscai(cut_ns, ledger, cfg)
        n_elig = len(elig)
        q_buf = self._sync_buffered_vq(ledger, cfg)
        lex_tiers = self._lex_tier_vec(ledger, cfg)

        max_prot_debt = 0.0 if self.ablation_mode == "no_vq" else max(
            (q_buf[j] for j in range(cfg.num_ues) if ledger.ues[j].spec.is_protected_sla),
            default=0.0,
        )

        # (l_u0, l_u1, l_skip, est_b, m_now, rem_ms, lyap_u0, needs_u0, crit_tier)
        ue_info: Dict[int, Tuple[float, float, float, int, int, float, float, bool, int]] = {}
        for u in elig:
            st = ledger.ues[u]
            feat = extract_hlg_causal_features(
                u=u,
                elig_count=n_elig,
                next_tscai_count=next_tscai,
                max_prot_debt=max_prot_debt,
                batch=batch,
                cut_ns=cut_ns,
                ledger=ledger,
                channel=channel,
                cfg=cfg,
                use_vq=self.use_vq,
                ablation_mode=self.ablation_mode,
                starv_scale=self.starv_scale,
                prot_gate_k=self.prot_gate_k,
            )
            if self.ablation_mode != "no_vq" and self.safety_kappa > 0.0:
                feat[15] = min(2.5, q_buf[u])
            l_u0, l_u1, l_skip = self._forward_ue(feat)
            est_b, _ = st.estimate()
            m_now = channel.public_mcs(u, batch)
            rem_ms = st.estimated_remaining_ns(cut_ns) / float(MS)
            uncompletable = (feat[11] > 0.5) or (feat[13] > 0.5)
            needs_u0 = feat[12] > 0.5
            if self.vq_drift_weight <= 0.0 or uncompletable or not st.spec.is_protected_sla:
                lyap_u0 = 0.0
            elif self.use_vq_urg:
                urg = max(1.0, min(2.0, 15.0 / max(5.0, rem_ms)))
                lyap_u0 = self.vq_drift_weight * q_buf[u] * urg
            else:
                lyap_u0 = self.vq_drift_weight * q_buf[u]
            ct = 0 if (uncompletable or not st.spec.is_protected_sla) else lex_tiers[u]
            ue_info[u] = (l_u0, l_u1, l_skip, est_b, m_now, rem_ms, lyap_u0, needs_u0, ct)

        chosen: List[GrantSpec] = []
        used: set[int] = set()
        free = [cfg.channel.prbs_per_slot, cfg.channel.prbs_per_slot]
        cnt = [0, 0]
        inv_vmax = 1.0 / self.v_max

        for _ in range(cfg.channel.max_grants_per_batch):
            best_key: Tuple = (0, 0, 0, 0.0, 0, 0.0) if self.use_edf_lex else (0, 0, 0.0)
            best_pick: Tuple[int, int, int] | None = None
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
                    raw_l = l_u0 if pos == 0 else l_u1
                    # Bounded RL utility in (-V_max, +V_max): Lyapunov DPP bounded-penalty condition
                    base_u = self.v_max * math.tanh((raw_l - l_skip) * inv_vmax)
                    gate_ok = not (pos == 1 and needs_u0)
                    if self.use_edf_lex:
                        if finishes_now:
                            g_pos = 1.0 if pos == 0 else (0.0 if needs_u0 else self.u1_drift_discount)
                        else:
                            # Multi-grant partial fragment cannot catch current TSN gate anyway -> prefer U1
                            g_pos = 1.0 if pos == 1 else 0.85
                        lb = lyap_u0 * g_pos
                        sc = base_u * (0.35 + 0.65 * frac) - self.prb_weight * (w / 51.0) + lb
                        is_crit = 1 if (ct > 0 and gate_ok) else 0
                        if is_crit:
                            crit_u0_emerg = 1 if (pos == 0 and needs_u0) else 0
                            cliff_emerg = 1 if ct == 3 else 0
                            edf_urg = -round(rem_ms, 2)
                            slot_pref = 1 if ((pos == 0 and finishes_now) or (pos == 1 and not finishes_now)) else 0
                            key: Tuple = (1, crit_u0_emerg, cliff_emerg, edf_urg, slot_pref, sc + 0.1 * ct)
                        else:
                            key = (0, 0, 0, 0.0, 0, sc)
                    else:
                        if pos == 0:
                            lb = lyap_u0
                        elif needs_u0:
                            lb = 0.0
                        else:
                            lb = lyap_u0 * self.u1_drift_discount
                        eff_tier = ct if gate_ok else 0
                        crit_u0_pref = 1 if (eff_tier > 0 and pos == 0) else 0
                        sc = (
                            base_u * (0.35 + 0.65 * frac)
                            - self.prb_weight * (w / 51.0)
                            + lb
                        )
                        key = (eff_tier, crit_u0_pref, sc)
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
        return _order_slot_pair(u0_l, 0, batch, ledger, channel, cfg) + _order_slot_pair(
            u1_l, 1, batch, ledger, channel, cfg
        )


class LexCBFBufferedRuleWrapper:
    """100% Symmetric Causal Safety-Buffered + Lex-CBF Wrapper for Non-Learning VQ Rules.

    Equips `TunableVQDPPPolicy` and `TwoStepCausalLookaheadPolicy` with the EXACT SAME
    `safety_kappa=1.28` Q_buf(t), hierarchical starvation gating, and `lex_r_hard=2`
    3-level causal Lexicographic Control Barrier Filter as `BoundedUtilityHLGLexCBFPolicy`.
    """

    def __init__(
        self,
        inner_policy: object,
        name: str,
        safety_kappa: float = 1.28,
        gate_starvation: bool = True,
        starv_scale: float = 2.0,
        prot_gate_k: float = 3.0,
        ref_horizon_ns: int = 5_000 * MS,
        lex_r_hard: int = DEFAULT_LEX_R_HARD,
        use_edf_lex: bool = False,
    ):
        self.inner = inner_policy
        self.name = name
        self.safety_kappa = float(safety_kappa)
        self.gate_starvation = bool(gate_starvation)
        self.starv_scale = float(starv_scale)
        self.prot_gate_k = float(prot_gate_k)
        self.ref_horizon_ns = int(ref_horizon_ns)
        self.lex_r_hard = int(lex_r_hard)
        self.use_edf_lex = bool(use_edf_lex)
        self._buf_q: List[float] = []
        self._last_comp: List[int] = []
        self._last_miss: List[int] = []
        self._eps_buf: List[float] = []
        self._allowed_budget: List[int] = []

    def reset(self, cfg: CellConfig) -> None:
        self.inner.reset(cfg)  # type: ignore[attr-defined]
        n = cfg.num_ues
        self._buf_q = [0.0] * n
        self._last_comp = [0] * n
        self._last_miss = [0] * n
        self._eps_buf = [0.0] * n
        self._allowed_budget = [0] * n
        for u in range(n):
            spec = cfg.class_of_ue(u)
            if spec.is_periodic and spec.is_protected_sla:
                self._eps_buf[u] = finite_horizon_buffered_miss_budget(
                    spec.sla_target_timely,
                    spec.period_ns,
                    self.safety_kappa,
                    self.ref_horizon_ns,
                )
                self._allowed_budget[u] = episode_allowed_miss_budget(
                    spec.sla_target_timely,
                    spec.period_ns,
                    cfg.episode_duration_ns,
                )

    def select_grants(
        self,
        batch: int,
        cut_ns: int,
        ledger: HeteroVQLedger,
        channel: InFCorrelatedChannel,
        cfg: CellConfig,
    ) -> List[GrantSpec]:
        n = cfg.num_ues
        if len(self._buf_q) != n:
            self.reset(cfg)

        orig_sla = [ledger.ues[u].vq_sla_debt for u in range(n)]
        orig_starv = [ledger.ues[u].vq_starvation for u in range(n)]

        max_prot_debt = 0.0
        lex_tiers = [0] * n
        for u in range(n):
            st = ledger.ues[u]
            if not (st.spec.is_periodic and st.spec.is_protected_sla):
                continue
            comp = st.public_completed_periods
            miss = st.public_missed_periods
            if comp < self._last_comp[u]:
                self._buf_q[u] = 0.0
                self._last_comp[u] = 0
                self._last_miss[u] = 0
            d_comp = comp - self._last_comp[u]
            d_miss = miss - self._last_miss[u]
            if d_comp > 0:
                eps_u = self._eps_buf[u]
                q_u = self._buf_q[u]
                for i in range(d_comp):
                    m_i = 1.0 if i < d_miss else 0.0
                    q_u = max(0.0, q_u + m_i - eps_u)
                self._buf_q[u] = q_u
                self._last_comp[u] = comp
                self._last_miss[u] = miss
            q_eff = max(self._buf_q[u], orig_sla[u])
            st.vq_sla_debt = q_eff
            if q_eff > max_prot_debt:
                max_prot_debt = q_eff
            if self.lex_r_hard >= 0:
                lex_tiers[u] = lex_cbf_tier_for_budget(self._allowed_budget[u], miss, self.lex_r_hard)

        if self.gate_starvation:
            gate = 1.0 / (1.0 + self.prot_gate_k * max_prot_debt)
            for u in range(n):
                st = ledger.ues[u]
                if not st.spec.is_periodic:
                    st.vq_starvation = self.starv_scale * math.tanh(max(0.0, orig_starv[u]) / self.starv_scale) * gate

        try:
            if isinstance(self.inner, TunableVQDPPPolicy) and self.lex_r_hard >= 0:
                return self._select_lex_dpp(batch, cut_ns, ledger, channel, cfg, lex_tiers)
            if self.lex_r_hard >= 0:
                # Two-step lookahead already checks exact U0/U1 feasibility in `_is_action_feasible`;
                # boost completable critical protected UEs lexicographically without affecting uncompletable UEs.
                for u in range(n):
                    if lex_tiers[u] > 0:
                        uncomp, _ = causal_periodic_feasibility(u, batch, cut_ns, ledger, channel, cfg)
                        if not uncomp:
                            ledger.ues[u].vq_sla_debt += 150.0 * float(lex_tiers[u])
            return self.inner.select_grants(batch, cut_ns, ledger, channel, cfg)  # type: ignore[attr-defined]
        finally:
            for u in range(n):
                ledger.ues[u].vq_sla_debt = orig_sla[u]
                ledger.ues[u].vq_starvation = orig_starv[u]

    def _select_lex_dpp(
        self,
        batch: int,
        cut_ns: int,
        ledger: HeteroVQLedger,
        channel: InFCorrelatedChannel,
        cfg: CellConfig,
        lex_tiers: List[int],
    ) -> List[GrantSpec]:
        """Exact symmetric lexicographic 4-grant selection for `TunableVQDPPPolicy`."""
        inner: TunableVQDPPPolicy = self.inner  # type: ignore[assignment]
        elig = ledger.eligible_ues(batch, set())
        if not elig:
            return []

        feas_map: Dict[int, Tuple[int, bool]] = {}
        for u in elig:
            if lex_tiers[u] > 0:
                uncomp, needs_u0 = causal_periodic_feasibility(u, batch, cut_ns, ledger, channel, cfg)
                feas_map[u] = (0 if uncomp else lex_tiers[u], needs_u0)
            else:
                feas_map[u] = (0, False)

        chosen: List[GrantSpec] = []
        used_ues: set[int] = set()
        free_prbs = [cfg.channel.prbs_per_slot, cfg.channel.prbs_per_slot]
        counts = [0, 0]

        for _ in range(cfg.channel.max_grants_per_batch):
            best_key: Tuple = (0, 0, 0, 0.0, 0, 0.0) if self.use_edf_lex else (0, 0, 0.0)
            best_choice: Tuple[int, int, int] | None = None
            for pos in (0, 1):
                if counts[pos] >= cfg.channel.max_grants_per_slot or free_prbs[pos] <= 0:
                    continue
                for u in elig:
                    if u in used_ues:
                        continue
                    sc, w = inner._slot_utility(u, pos, free_prbs[pos], batch, cut_ns, ledger, channel, cfg)
                    if w <= 0:
                        continue
                    ct, needs_u0 = feas_map[u]
                    gate_ok = not (pos == 1 and needs_u0)
                    if self.use_edf_lex:
                        is_crit = 1 if (ct > 0 and gate_ok) else 0
                        if is_crit:
                            st = ledger.ues[u]
                            est_b, _ = st.estimate()
                            m_now = channel.public_mcs(u, batch)
                            finishes_now = channel.width_table(m_now)[w] >= est_b
                            rem_ms = st.estimated_remaining_ns(cut_ns) / float(MS)
                            crit_u0_emerg = 1 if (pos == 0 and needs_u0) else 0
                            cliff_emerg = 1 if ct == 3 else 0
                            edf_urg = -round(rem_ms, 2)
                            slot_pref = 1 if ((pos == 0 and finishes_now) or (pos == 1 and not finishes_now)) else 0
                            key: Tuple = (1, crit_u0_emerg, cliff_emerg, edf_urg, slot_pref, sc + 0.1 * ct)
                        else:
                            key = (0, 0, 0, 0.0, 0, sc)
                    else:
                        eff_tier = ct if gate_ok else 0
                        crit_u0_pref = 1 if (eff_tier > 0 and pos == 0) else 0
                        key = (eff_tier, crit_u0_pref, sc)
                    if key > best_key:
                        best_key = key
                        best_choice = (u, pos, w)
            if best_choice is None:
                break
            u, pos, w = best_choice
            chosen.append((u, pos))
            used_ues.add(u)
            counts[pos] += 1
            free_prbs[pos] -= w

        if inner.use_gate:
            u0_l = [u for u, p in chosen if p == 0]
            u1_l = [u for u, p in chosen if p == 1]
            return _order_slot_pair(u0_l, 0, batch, ledger, channel, cfg) + _order_slot_pair(
                u1_l, 1, batch, ledger, channel, cfg
            )
        return chosen
