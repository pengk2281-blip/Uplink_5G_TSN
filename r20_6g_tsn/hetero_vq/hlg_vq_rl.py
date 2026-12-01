"""Hierarchical Lyapunov-Gated Virtual-Queue Residual RL Policy (HLG-VQ-RL).

Addresses the two Lyapunov stability violations diagnosed in flat feature-concatenated VQ-RL (E3/E3.1):
1. Hierarchical Protected-Pressure Gating on Async Starvation:
     vq_fair_gated(u, t) = tanh(vq_starvation_u / 2.0) / (1.0 + 3.0 * max_{j in P} vq_sla_debt_j)
   Strictly bounds async starvation inside [0, 1) (preventing 9x OOD feature explosion under unseen
   2x async arrival storms) and hierarchically yields to distressed protected flows when any protected
   UE carries positive SLA debt.
2. Unclipped Linear Lyapunov Drift Residual Head:
     score(u, pos) = (l_pos(x_u) - l_skip(x_u)) * (0.35 + 0.65 * frac)
                     - w_prb * (w / 51.0)
                     + w_vq_drift * I[completable(u)] * vq_sla_debt_u(t)
   where w_vq_drift = softplus(theta[-1]) >= 0 is learned end-to-end jointly with the 224-param
   equivariant MLP strictly on TRAIN. Because the neural utility is bounded (tanh hidden layer)
   while w_vq_drift * vq_sla_debt_u is linearly unclipped and immune to the multi-grant fragment
   discount (0.35 + 0.65 * frac), Lyapunov mean-rate stability is restored under unseen OOD shocks
   (2x async storm, -3.5 dB severe fade, online SLA tightening) without sacrificing U0/U1 TSN gate
   timing or zero-retraining slack release (ood_sla_relax).

All inputs are 100% causal (pub_ns < cut_ns) from the identical public HeteroVQLedger.
When `use_vq=False` (`ablation_mode="no_vq"`), vq_sla, vq_fair_gated, and w_vq_drift are all identically 0.0.
"""
from __future__ import annotations

import math
from typing import Dict, List, Sequence, Tuple

from r20_6g_tsn.hetero_vq.baselines import _order_slot_pair
from r20_6g_tsn.hetero_vq.config import CellConfig, MS, PERIOD_NS
from r20_6g_tsn.hetero_vq.env import GrantSpec
from r20_6g_tsn.hetero_vq.physics import InFCorrelatedChannel
from r20_6g_tsn.hetero_vq.vq_ledger import HeteroVQLedger
from r20_6g_tsn.hetero_vq.vq_rl import (
    HIDDEN_DIM,
    INPUT_DIM,
    OUTPUT_DIM,
    VALID_ABLATION_MODES,
    extract_causal_features,
    num_policy_params,
)


def num_hlg_policy_params() -> int:
    """224 base equivariant MLP + PRB params + 1 learnable non-negative Lyapunov drift weight = 225."""
    return num_policy_params() + 1


def cell_max_protected_sla_debt(ledger: HeteroVQLedger) -> float:
    """Strictly causal maximum SLA virtual-queue debt across all protected UEs at cut_ns."""
    mx = 0.0
    for st in ledger.ues:
        if st.spec.is_protected_sla and st.vq_sla_debt > mx:
            mx = st.vq_sla_debt
    return mx


def extract_hlg_causal_features(
    u: int,
    elig_count: int,
    next_tscai_count: int,
    max_prot_debt: float,
    batch: int,
    cut_ns: int,
    ledger: HeteroVQLedger,
    channel: InFCorrelatedChannel,
    cfg: CellConfig,
    use_vq: bool = True,
    ablation_mode: str = "full",
    starv_scale: float = 2.0,
    prot_gate_k: float = 3.0,
) -> List[float]:
    """Extract 18 strictly causal features with bounded, protected-debt-gated async starvation."""
    eff_mode = "no_vq" if (not use_vq and ablation_mode == "full") else ablation_mode
    feat = extract_causal_features(
        u=u,
        elig_count=elig_count,
        next_tscai_count=next_tscai_count,
        batch=batch,
        cut_ns=cut_ns,
        ledger=ledger,
        channel=channel,
        cfg=cfg,
        use_vq=use_vq,
        ablation_mode=eff_mode,
    )
    st = ledger.ues[u]
    if eff_mode in ("no_vq", "vq_sla_only"):
        feat[16] = 0.0
    elif not st.spec.is_periodic:
        gate = 1.0 / (1.0 + prot_gate_k * max(0.0, max_prot_debt))
        feat[16] = math.tanh(max(0.0, st.vq_starvation) / starv_scale) * gate
    else:
        feat[16] = 0.0
    return feat


def finite_horizon_buffered_miss_budget(
    sla_target: float,
    period_ns: int,
    safety_kappa: float,
    ref_horizon_ns: int = 5_000 * MS,
) -> float:
    """One-sided Gaussian finite-horizon chance-constraint miss budget eps_buf = 1 - tau_buf.

    For a periodic flow with nominal target tau and N_ref = floor(T_ref / period) cycles per job,
    tau_buf = min(0.998, tau + kappa * sqrt(tau * (1 - tau) / N_ref)).
    When safety_kappa == 0.0, reduces identically to standard allow_miss = 1 - tau.
    """
    raw_eps = max(0.0, 1.0 - sla_target)
    if safety_kappa <= 0.0 or sla_target <= 0.0 or sla_target >= 1.0 or period_ns <= 0:
        return raw_eps
    n_ref = max(1, ref_horizon_ns // period_ns)
    std_rate = math.sqrt(sla_target * (1.0 - sla_target) / float(n_ref))
    tau_buf = min(0.998, sla_target + safety_kappa * std_rate)
    return max(0.002, 1.0 - tau_buf)


def episode_allowed_miss_budget(
    sla_target: float,
    period_ns: int,
    episode_duration_ns: int,
) -> int:
    """Exact episode-level allowed miss count B_u = floor(N_ep * (1 - tau_u)) from public job contract."""
    if sla_target <= 0.0 or sla_target >= 1.0 or period_ns <= 0 or episode_duration_ns <= 0:
        return 0
    n_ep = max(1, episode_duration_ns // period_ns)
    return int(math.floor(n_ep * max(0.0, 1.0 - sla_target) + 1e-9))


def remaining_miss_budget_barrier(
    allowed_budget: int,
    public_missed_periods: int,
    cbf_gain: float,
    cbf_guard_r: int = 3,
) -> float:
    """Strictly causal discrete-time Control Barrier on remaining episode miss budget R_u(t) = B_u - M_u(t).

    Activates when R_u(t) <= cbf_guard_r (providing proactive protection for ultra-reliable targets such as
    B_u = 2 under 99% PLC SLA, and hard escalation as R_u -> 1 or 0), while staying 0.0 when R_u > cbf_guard_r.
    Uses solely the static job contract (T_ep, P_u, tau_u) and settled public_missed_periods (pub_ns < cut_ns).
    """
    if cbf_gain <= 0.0:
        return 0.0
    rem_b = allowed_budget - public_missed_periods
    if rem_b > cbf_guard_r:
        return 0.0
    return cbf_gain * float(cbf_guard_r + 1 - rem_b) / max(0.25, float(rem_b))


class HierarchicalLyapunovVQPolicy:
    """Equivariant O(N) single-pass MLP + Hierarchical Gated VQ + Unclipped Lyapunov Drift Residual.

    When `safety_kappa > 0.0` (e.g. 1.28 = z_0.90), causally maintains a finite-horizon safety-buffered
    Lyapunov virtual queue Q_buf(t) solely from UEPublicLedger's public settled period counters
    (`public_completed_periods`, `public_missed_periods`, strictly pub_ns < cut_ns).
    When `cbf_gain > 0.0` (Stage E3.4), adds a causal gate-feasible, urgency-modulated remaining-miss-budget
    Control Barrier B_u - M_u(t) so ultra-reliable targets with tiny episode miss budgets (e.g. B_u = 2 under
    99% PLC SLA) receive proactive protection before burning their budget without degrading relaxed/nominal regimes.
    """

    def __init__(
        self,
        theta: Sequence[float],
        use_vq: bool = True,
        name: str | None = None,
        ablation_mode: str = "full",
        starv_scale: float = 2.0,
        prot_gate_k: float = 3.0,
        safety_kappa: float = 0.0,
        ref_horizon_ns: int = 5_000 * MS,
        cbf_gain: float = 0.0,
        cbf_guard_r: int = 3,
        cbf_use_ref_horizon: bool = False,
    ):
        expected = num_hlg_policy_params()
        if len(theta) != expected:
            raise ValueError(f"expected {expected} parameters, got {len(theta)}")
        if ablation_mode not in VALID_ABLATION_MODES:
            raise ValueError(f"unknown ablation_mode={ablation_mode!r}")
        self.theta: Tuple[float, ...] = tuple(float(x) for x in theta)
        self.use_vq = use_vq
        self.ablation_mode = "no_vq" if (not use_vq and ablation_mode == "full") else ablation_mode
        self.name = name or ("hlg_vq_rl" if self.ablation_mode == "full" else f"hlg_rl_{self.ablation_mode}")
        self.starv_scale = float(starv_scale)
        self.prot_gate_k = float(prot_gate_k)
        self.safety_kappa = float(safety_kappa)
        self.ref_horizon_ns = int(ref_horizon_ns)
        self.cbf_gain = 0.0 if self.ablation_mode == "no_vq" else float(cbf_gain)
        self.cbf_guard_r = int(cbf_guard_r)
        self.cbf_use_ref_horizon = bool(cbf_use_ref_horizon)
        self._buf_q: List[float] = []
        self._last_comp: List[int] = []
        self._last_miss: List[int] = []
        self._eps_buf: List[float] = []
        self._allowed_budget: List[int] = []
        self._unpack()

    def _unpack(self) -> None:
        idx = 0
        self.w1: List[Tuple[float, ...]] = []
        for _ in range(HIDDEN_DIM):
            self.w1.append(self.theta[idx : idx + INPUT_DIM])
            idx += INPUT_DIM
        self.b1 = self.theta[idx : idx + HIDDEN_DIM]
        idx += HIDDEN_DIM
        self.w2: List[Tuple[float, ...]] = []
        for _ in range(OUTPUT_DIM):
            self.w2.append(self.theta[idx : idx + HIDDEN_DIM])
            idx += HIDDEN_DIM
        self.b2 = self.theta[idx : idx + OUTPUT_DIM]
        idx += OUTPUT_DIM
        # Non-negative PRB cost weight via softplus
        raw_prb = max(-10.0, min(10.0, self.theta[idx]))
        self.prb_weight = 0.08 * math.log1p(math.exp(raw_prb))
        idx += 1
        # Non-negative unclipped Lyapunov drift residual gain via softplus (0.0 when no_vq)
        raw_vq = max(-10.0, min(10.0, self.theta[idx]))
        self.vq_drift_weight = 0.0 if self.ablation_mode == "no_vq" else math.log1p(math.exp(raw_vq))

    def reset(self, cfg: CellConfig) -> None:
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
                eff_h = max(cfg.episode_duration_ns, self.ref_horizon_ns) if self.cbf_use_ref_horizon else cfg.episode_duration_ns
                self._allowed_budget[u] = episode_allowed_miss_budget(
                    spec.sla_target_timely,
                    spec.period_ns,
                    eff_h,
                )

    def _barrier_vec(self, ledger: HeteroVQLedger, cfg: CellConfig) -> List[float]:
        """Strictly causal per-UE remaining-miss-budget Control Barrier vector."""
        n = cfg.num_ues
        if self.ablation_mode == "no_vq" or self.cbf_gain <= 0.0:
            return [0.0] * n
        if len(self._allowed_budget) != n:
            self.reset(cfg)
        out = [0.0] * n
        for u in range(n):
            st = ledger.ues[u]
            if not (st.spec.is_periodic and st.spec.is_protected_sla):
                continue
            out[u] = remaining_miss_budget_barrier(
                self._allowed_budget[u],
                st.public_missed_periods,
                self.cbf_gain,
                self.cbf_guard_r,
            )
        return out

    def _sync_buffered_vq(self, ledger: HeteroVQLedger, cfg: CellConfig) -> List[float]:
        """Causally update per-UE effective SLA virtual queue Q_eff(u, t)."""
        n = cfg.num_ues
        if self.ablation_mode == "no_vq":
            return [0.0] * n
        if self.safety_kappa <= 0.0:
            return [ledger.ues[u].vq_sla_debt for u in range(n)]
        if len(self._buf_q) != n:
            self.reset(cfg)
        q_eff = [0.0] * n
        for u in range(n):
            st = ledger.ues[u]
            if not (st.spec.is_periodic and st.spec.is_protected_sla):
                continue
            comp = st.public_completed_periods
            miss = st.public_missed_periods
            if comp < self._last_comp[u]:
                # Fresh ledger instance (e.g. counterfactual same-state snapshot without explicit reset)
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
            # By induction Q_buf >= Q_raw on any episode; max() also preserves static counterfactual injections
            q_eff[u] = max(self._buf_q[u], st.vq_sla_debt)
        return q_eff

    def _forward_ue(self, feat: List[float]) -> Tuple[float, float, float]:
        hid = [0.0] * HIDDEN_DIM
        for h in range(HIDDEN_DIM):
            row = self.w1[h]
            s = self.b1[h]
            for i in range(INPUT_DIM):
                s += row[i] * feat[i]
            hid[h] = math.tanh(s)

        out = [0.0] * OUTPUT_DIM
        for o in range(OUTPUT_DIM):
            row2 = self.w2[o]
            s2 = self.b2[o]
            for h in range(HIDDEN_DIM):
                s2 += row2[h] * hid[h]
            out[o] = s2
        return out[0], out[1], out[2]

    def _count_next_tscai(self, cut_ns: int, ledger: HeteroVQLedger, cfg: CellConfig) -> int:
        cut_next = cut_ns + PERIOD_NS
        cnt = 0
        for u in range(cfg.num_ues):
            st = ledger.ues[u]
            if not st.spec.is_periodic or st.phase_anchor_ns is None:
                continue
            if cut_next < st.phase_anchor_ns + 400_000:
                continue
            k = (cut_next - 400_000 - st.phase_anchor_ns) // st.spec.period_ns
            rel_k = st.phase_anchor_ns + k * st.spec.period_ns
            if 0 <= rel_k < cfg.episode_duration_ns and cut_ns < rel_k + 400_000 <= cut_next:
                cnt += 1
        return cnt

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
        bar = self._barrier_vec(ledger, cfg)
        q_eff = [q_buf[u] + bar[u] for u in range(cfg.num_ues)]
        max_prot_debt = 0.0 if self.ablation_mode == "no_vq" else max(
            (q_eff[j] for j in range(cfg.num_ues) if ledger.ues[j].spec.is_protected_sla),
            default=0.0,
        )

        ue_logits: Dict[int, Tuple[float, float, float, int, int, float, bool]] = {}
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
            if self.ablation_mode != "no_vq" and (self.safety_kappa > 0.0 or self.cbf_gain > 0.0):
                feat[15] = min(2.5, q_eff[u])
            l_u0, l_u1, l_skip = self._forward_ue(feat)
            est_b, _ = st.estimate()
            m_now = channel.public_mcs(u, batch)
            # Apply unclipped Lyapunov drift (+ optional urgency-modulated CBF) only when causally completable
            uncompletable = (feat[11] > 0.5) or (feat[13] > 0.5)
            needs_u0 = feat[12] > 0.5
            if self.vq_drift_weight <= 0.0 or uncompletable or not st.spec.is_protected_sla:
                lyap_bonus = 0.0
            elif self.cbf_gain > 0.0:
                rem_ms = st.estimated_remaining_ns(cut_ns) / float(MS)
                urg = min(2.4, 15.0 / max(4.5, rem_ms))
                lyap_bonus = self.vq_drift_weight * (q_buf[u] + bar[u] * urg)
            else:
                lyap_bonus = self.vq_drift_weight * q_buf[u]
            ue_logits[u] = (l_u0, l_u1, l_skip, est_b, m_now, lyap_bonus, needs_u0)

        chosen: List[GrantSpec] = []
        used: set[int] = set()
        free = [cfg.channel.prbs_per_slot, cfg.channel.prbs_per_slot]
        cnt = [0, 0]

        for _ in range(cfg.channel.max_grants_per_batch):
            best_sc = 0.0
            best_pick: Tuple[int, int, int] | None = None
            for pos in (0, 1):
                if cnt[pos] >= cfg.channel.max_grants_per_slot or free[pos] <= 0:
                    continue
                for u in elig:
                    if u in used:
                        continue
                    l_u0, l_u1, l_skip, est_b, m_now, lyap_bonus, needs_u0 = ue_logits[u]
                    w = channel.min_width_for_bytes(m_now, est_b, free[pos])
                    cap_b = channel.width_table(m_now)[w]
                    if cap_b <= 0:
                        continue
                    frac = min(1.0, cap_b / float(max(1, est_b)))
                    raw_l = l_u0 if pos == 0 else l_u1
                    # Gate-feasible CBF: do not award drift/barrier bonus to U1 when packet strictly requires U0
                    lb = 0.0 if (self.cbf_gain > 0.0 and pos == 1 and needs_u0) else lyap_bonus
                    sc = (
                        (raw_l - l_skip) * (0.35 + 0.65 * frac)
                        - self.prb_weight * (w / 51.0)
                        + lb
                    )
                    if sc > best_sc:
                        best_sc = sc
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
