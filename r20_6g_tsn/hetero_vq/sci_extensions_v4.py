"""Stage E5 SCI Q1/Q2 Journal Extensions (Standalone Module — ZERO Edits to Locked E4/E4.1 Files).

Implements publication-grade extensions for IEEE IoTJ / TVT / TCOM / TWC submission:
1. Scale-invariant multi-slot adapters (`order_slot_grants_general`, `ScalableBUHLGPolicy`,
   `ScalableEDFLexRuleAdapter`) enabling ZERO-RETRAINING deployment of frozen 16-UE checkpoints
   across 12..32 UEs and 20/30/40 MHz bandwidths (`51 / 78 / 106` PRB, `2 / 3 / 4` grants/slot).
2. Modern On-Policy Safe RL Baselines (exact analytical gradients, pure stdlib):
   - Vanilla `PPO-Lagrangian` (`train_ppo_lag_raw_seed`) with optional symmetric deployment `EDF-Lex-CBF`;
   - Optimizer-agnostic **`PPO-BU4-HLG`** (`train_ppo_bu4_hlg_seed`): our exact `V_max=4.0` Bounded-Utility
     Lyapunov-DPP + `kappa=1.28` buffered VQ trained via analytical-gradient Clipped PPO-Lagrangian.
3. Optimality-Gap References:
   - `ExactCombinatorialBUHLGPolicy`: exact Branch-and-Bound per-batch combinatorial maximizer of the
     same score/EDF-Lex objective (measures exact greedy suboptimality `C_greedy` in Proposition 2);
   - `NonCausalOracleProtectedPolicy`: non-causal 1-batch physical upper reference (zero CQI lag,
     known CRC outcome, exact private queue) strictly labeled non-deployable.
4. Multi-scale, TSN-geometry, and non-ideal physical/control impairment builders (`cqi_noise`,
   `cqi_lag_2batch`, `harq_fb_delay_5ms`, `high_bler_20pct`).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Sequence, Tuple

from r20_6g_tsn.hetero_vq.baselines import _order_slot_pair
from r20_6g_tsn.hetero_vq.config import (
    CellConfig,
    DECODE_FORWARD_NS,
    InFChannelConfig,
    MS,
    PERIOD_NS,
    SeedSplitConfig,
    TSNGateConfig,
    TrafficClassSpec,
    US,
    make_v4_cell_config,
)
from r20_6g_tsn.hetero_vq.env import EpisodeResult, GrantSpec, run_episode
from r20_6g_tsn.hetero_vq.feasibility_v4 import build_v4_drift_surge_episode
from r20_6g_tsn.hetero_vq.hlg_lex_cbf_v4 import (
    BoundedUtilityHLGLexCBFPolicy,
    DEFAULT_LEX_R_HARD,
    LexCBFBufferedRuleWrapper,
    causal_periodic_feasibility,
    lex_cbf_tier_for_budget,
)
from r20_6g_tsn.hetero_vq.hlg_vq_rl import (
    episode_allowed_miss_budget,
    extract_hlg_causal_features,
    finite_horizon_buffered_miss_budget,
    num_hlg_policy_params,
)
from r20_6g_tsn.hetero_vq.physics import InFCorrelatedChannel, keyed_normal, keyed_u01
from r20_6g_tsn.hetero_vq.ppo_lagrangian import (
    _AdamState,
    _sigmoid,
    _softmax,
    _softplus,
    actor_forward_ue,
    critic_backward_add,
    critic_forward,
    num_critic_params,
)
from r20_6g_tsn.hetero_vq.stage_e3_1_v4 import StrictPrimalDualConfig
from r20_6g_tsn.hetero_vq.stage_e3_3_v4 import SAFETY_KAPPA
from r20_6g_tsn.hetero_vq.stage_e3_7_v4 import E3_7_U1_DISCOUNT, E3_7_V_MAX
from r20_6g_tsn.hetero_vq.vq_ledger import HeteroVQLedger
from r20_6g_tsn.hetero_vq.vq_rl import (
    HIDDEN_DIM,
    INPUT_DIM,
    OUTPUT_DIM,
    VQGuidedNeuralPolicy,
    num_policy_params,
)


# ---------------------------------------------------------------------------
# 1. Generalized Multi-Slot Ordering & Scale-Invariant Adapters (12..32 UEs)
# ---------------------------------------------------------------------------

def order_slot_grants_general(
    ues: List[int],
    pos: int,
    batch: int,
    ledger: HeteroVQLedger,
    channel: InFCorrelatedChannel,
    cfg: CellConfig,
) -> List[GrantSpec]:
    """Order up to `max_grants_per_slot` UEs within a single slot.

    Bit-for-bit identical to `_order_slot_pair` when `len(ues) <= 2`.
    When `len(ues) > 2` (30/40 MHz multi-FDMA slots) and desired PRBs exceed `prbs_per_slot`,
    orders smaller-PRB completable packets first so compact PLC/async grants are not starved
    by a large multi-grant vision fragment.
    """
    if len(ues) <= 2:
        return _order_slot_pair(ues, pos, batch, ledger, channel, cfg)
    widths = [
        channel.min_width_for_bytes(
            channel.public_mcs(u, batch), ledger.ues[u].estimate()[0], cfg.channel.prbs_per_slot
        )
        for u in ues
    ]
    if sum(widths) <= cfg.channel.prbs_per_slot:
        return [(u, pos) for u in ues]
    paired = sorted(
        [(w, idx, u) for idx, (u, w) in enumerate(zip(ues, widths))],
        key=lambda t: (0 if t[0] <= 22 else 1, t[0], t[1]),
    )
    return [(u, pos) for _, _, u in paired]


class ScalableBUHLGPolicy(BoundedUtilityHLGLexCBFPolicy):
    """Zero-retraining scale-invariant subclass of `BoundedUtilityHLGLexCBFPolicy`.

    Bit-for-bit identical to `BoundedUtilityHLGLexCBFPolicy` on nominal 16-UE / 51-PRB / 4-grant `v4`.
    For scaled cells (24/32 UEs, 78/106 PRBs, 6/8 grants), normalizes congestion feature by cell grant
    capacity and uses `order_slot_grants_general` so `>2` FDMA grants/slot are never truncated.
    """

    def select_grants(
        self,
        batch: int,
        cut_ns: int,
        ledger: HeteroVQLedger,
        channel: InFCorrelatedChannel,
        cfg: CellConfig,
    ) -> List[GrantSpec]:
        if cfg.channel.max_grants_per_slot <= 2 and cfg.channel.prbs_per_slot == 51 and cfg.channel.max_grants_per_batch == 4:
            return super().select_grants(batch, cut_ns, ledger, channel, cfg)

        elig = ledger.eligible_ues(batch, set())
        if not elig:
            return []

        next_tscai = self._count_next_tscai(cut_ns, ledger, cfg)
        n_elig = len(elig)
        # Scale-invariant congestion density equivalent to nominal 4-grant cell
        g_scale = 4.0 / float(max(1, cfg.channel.max_grants_per_batch))
        n_elig_eff = max(1, int(round(n_elig * g_scale)))
        next_tscai_eff = int(round(next_tscai * g_scale))

        q_buf = self._sync_buffered_vq(ledger, cfg)
        lex_tiers = self._lex_tier_vec(ledger, cfg)
        max_prot_debt = 0.0 if self.ablation_mode == "no_vq" else max(
            (q_buf[j] for j in range(cfg.num_ues) if ledger.ues[j].spec.is_protected_sla),
            default=0.0,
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
            else:
                lyap_u0 = self.vq_drift_weight * q_buf[u]
            ct = 0 if (uncompletable or not st.spec.is_protected_sla) else lex_tiers[u]
            ue_info[u] = (l_u0, l_u1, l_skip, est_b, m_now, rem_ms, lyap_u0, needs_u0, ct)

        chosen: List[GrantSpec] = []
        used: set[int] = set()
        free = [cfg.channel.prbs_per_slot, cfg.channel.prbs_per_slot]
        cnt = [0, 0]
        inv_vmax = 1.0 / self.v_max
        inv_prb = 1.0 / float(cfg.channel.prbs_per_slot)

        for _ in range(cfg.channel.max_grants_per_batch):
            best_key: Tuple = (0, 0, 0, 0.0, 0, 0.0)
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
                    raw_l = l_u0 if pos == 0 else l_u1
                    base_u = self.v_max * math.tanh((raw_l - l_skip) * inv_vmax)
                    gate_ok = not (pos == 1 and needs_u0)
                    if finishes_now:
                        g_pos = 1.0 if pos == 0 else (0.0 if needs_u0 else self.u1_drift_discount)
                    else:
                        g_pos = 1.0 if pos == 1 else 0.85
                    lb = lyap_u0 * g_pos
                    sc = base_u * (0.35 + 0.65 * frac) - self.prb_weight * (w * inv_prb) + lb
                    is_crit = 1 if (ct > 0 and gate_ok) else 0
                    if is_crit:
                        crit_u0_emerg = 1 if (pos == 0 and needs_u0) else 0
                        cliff_emerg = 1 if ct == 3 else 0
                        edf_urg = -round(rem_ms, 2)
                        slot_pref = 1 if ((pos == 0 and finishes_now) or (pos == 1 and not finishes_now)) else 0
                        key: Tuple = (1, crit_u0_emerg, cliff_emerg, edf_urg, slot_pref, sc + 0.1 * ct)
                    else:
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


class ScalableEDFLexRuleAdapter:
    """Scale-invariant symmetric EDF-Lex-CBF + Buffered VQ-DPP rule for 12..32 UEs / 20..40 MHz.

    Reproduces `edflex_gvq_g1_h` on 16-UE / 51-PRB / 4-grant `v4` and scales cleanly to `3–4` grants/slot.
    """

    def __init__(
        self,
        name: str = "edflex_gvq_g1_h_scale",
        v_async: float = 2.6,
        base_plc: float = 1.6,
        base_vis: float = 1.0,
        w_plc: float = 12.0,
        w_vis: float = 10.0,
        w_fair: float = 0.80,
        prb_pen: float = 0.014,
        safety_kappa: float = SAFETY_KAPPA,
        lex_r_hard: int = DEFAULT_LEX_R_HARD,
    ):
        self.name = name
        self.v_async = v_async
        self.base_plc = base_plc
        self.base_vis = base_vis
        self.w_plc = w_plc
        self.w_vis = w_vis
        self.w_fair = w_fair
        self.prb_pen = prb_pen
        self.safety_kappa = safety_kappa
        self.lex_r_hard = lex_r_hard
        self._buf_q: List[float] = []
        self._last_comp: List[int] = []
        self._last_miss: List[int] = []
        self._eps_buf: List[float] = []
        self._allowed_budget: List[int] = []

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
        elig = ledger.eligible_ues(batch, set())
        if not elig:
            return []
        self._sync_q(ledger, cfg)
        max_q = max((self._buf_q[u] for u in range(cfg.num_ues) if ledger.ues[u].spec.is_protected_sla), default=0.0)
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
                    if cap_b <= 0:
                        continue
                    rem_ms = st.estimated_remaining_ns(cut_ns) / float(MS)
                    finishes_now = cap_b >= est_b
                    frac = min(1.0, cap_b / float(max(1, est_b)))
                    uncomp, needs_u0 = causal_periodic_feasibility(u, batch, cut_ns, ledger, channel, cfg)
                    if st.spec.is_protected_sla:
                        if uncomp or (pos == 1 and needs_u0):
                            continue
                        base = self.base_plc if st.spec.name == "motion_plc" else self.base_vis
                        wq = self.w_plc if st.spec.name == "motion_plc" else self.w_vis
                        g_pos = (1.0 if pos == 0 else 0.75) if finishes_now else (1.0 if pos == 1 else 0.85)
                        sc = (base + wq * self._buf_q[u]) * g_pos * (0.45 + 0.55 * frac) - self.prb_pen * w
                        ct = lex_cbf_tier_for_budget(self._allowed_budget[u], st.public_missed_periods, self.lex_r_hard)
                        if ct > 0:
                            key: Tuple = (
                                1,
                                1 if (pos == 0 and needs_u0) else 0,
                                1 if ct == 3 else 0,
                                -round(rem_ms, 2),
                                1 if ((pos == 0 and finishes_now) or (pos == 1 and not finishes_now)) else 0,
                                sc + 0.1 * ct,
                            )
                        else:
                            key = (0, 0, 0, 0.0, 0, sc)
                    else:
                        if rem_ms < (4.65 if pos == 0 else 9.65) and finishes_now:
                            continue
                        starv = 2.0 * math.tanh(st.vq_starvation / 2.0) * gate_starv
                        urg = max(0.5, min(2.0, 15.0 / max(5.0, rem_ms)))
                        sc = self.v_async * (1.0 + self.w_fair * starv) * urg * (0.35 + 0.65 * frac) - self.prb_pen * w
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


class ScalableProtectedFirstWitness:
    """Scale-invariant protected-first witness supporting >2 grants/slot cleanly."""

    def __init__(self, name: str = "protected_first_witness_scale"):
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
        elig = ledger.eligible_ues(batch, set())
        if not elig:
            return []
        chosen: List[GrantSpec] = []
        used: set[int] = set()
        free = [cfg.channel.prbs_per_slot, cfg.channel.prbs_per_slot]
        cnt = [0, 0]
        for _ in range(cfg.channel.max_grants_per_batch):
            best_key: Tuple = (-1, -1, -1, -1e9, -1e9)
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
                    if cap_b <= 0:
                        continue
                    rem_ms = st.estimated_remaining_ns(cut_ns) / float(MS)
                    fin = cap_b >= est_b
                    uncomp, needs_u0 = causal_periodic_feasibility(u, batch, cut_ns, ledger, channel, cfg)
                    if st.spec.is_protected_sla and (uncomp or (pos == 1 and needs_u0)):
                        continue
                    is_prot = 1 if st.spec.is_protected_sla else 0
                    u0_em = 1 if (is_prot and pos == 0 and needs_u0) else 0
                    slot_p = 1 if ((pos == 0 and fin) or (pos == 1 and not fin)) else 0
                    key = (is_prot, u0_em, slot_p, -rem_ms, float(m_now) - 0.05 * w)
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
# 2. Exact Analytical-Gradient On-Policy PPO-Lagrangian (Raw & BU4-HLG)
# ---------------------------------------------------------------------------

@dataclass
class _BU4PickStep:
    # (u_idx, pos, scale, w_norm, q_g_pos)
    options: List[Tuple[int, int, float, float, float]]
    chosen_idx: int
    old_log_prob: float


@dataclass
class _BU4Transition:
    batch: int
    elig_feats: List[List[float]]
    global_feat: List[float]
    picks: List[_BU4PickStep]
    step_reward: float = 0.0
    step_sla_cost: float = 0.0


def evaluate_bu4_batch_logprob(
    theta: Sequence[float],
    elig_feats: Sequence[Sequence[float]],
    picks: Sequence[_BU4PickStep],
    temperature: float,
    v_max: float = E3_7_V_MAX,
    use_lyap_drift: bool = True,
) -> Tuple[float, float]:
    """Exact log pi_theta(a_b | s_b) & entropy for Bounded-Utility HLG (225 params) or Vanilla (224 params)."""
    prb_raw = theta[223]
    prb_w = 0.08 * _softplus(prb_raw)
    w_vq = _softplus(theta[224]) if (use_lyap_drift and len(theta) >= 225) else 0.0
    ue_outs = [actor_forward_ue(theta, f)[1] for f in elig_feats]

    total_lp = 0.0
    total_ent = 0.0
    inv_t = 1.0 / temperature
    inv_vmax = 1.0 / v_max
    for pk in picks:
        logits = []
        for u_idx, pos, scale, w_norm, q_g_pos in pk.options:
            l0, l1, lskip = ue_outs[u_idx]
            diff = (l0 if pos == 0 else l1) - lskip
            base_u = v_max * math.tanh(diff * inv_vmax) if use_lyap_drift else diff
            sc = base_u * scale - prb_w * w_norm + w_vq * q_g_pos
            logits.append(sc * inv_t)
        logits.append(0.0)
        probs = _softmax(logits)
        total_lp += math.log(max(1e-12, probs[pk.chosen_idx]))
        for p in probs:
            if p > 1e-12:
                total_ent -= p * math.log(p)
    return total_lp, total_ent


def bu4_actor_batch_backward_add(
    theta: Sequence[float],
    elig_feats: Sequence[Sequence[float]],
    picks: Sequence[_BU4PickStep],
    temperature: float,
    weight_lp: float,
    weight_ent: float,
    grads: List[float],
    v_max: float = E3_7_V_MAX,
    use_lyap_drift: bool = True,
) -> None:
    """Exact analytical backprop through V_max*tanh((l_pos - l_skip)/V_max) + softplus(theta[224])*Q*g_pos."""
    prb_raw = theta[223]
    prb_w = 0.08 * _softplus(prb_raw)
    d_prb_w_d_raw = 0.08 * _sigmoid(prb_raw)
    has_vq = use_lyap_drift and len(theta) >= 225
    w_vq = _softplus(theta[224]) if has_vq else 0.0
    d_wvq_d_raw = _sigmoid(theta[224]) if has_vq else 0.0

    n_elig = len(elig_feats)
    ue_hids: List[List[float]] = []
    ue_outs: List[List[float]] = []
    for f in elig_feats:
        h, o = actor_forward_ue(theta, f)
        ue_hids.append(h)
        ue_outs.append(o)

    d_ue_out = [[0.0, 0.0, 0.0] for _ in range(n_elig)]
    d_prb_w = 0.0
    d_w_vq = 0.0
    inv_t = 1.0 / temperature
    inv_vmax = 1.0 / v_max

    for pk in picks:
        logits = []
        t_vals = []
        for u_idx, pos, scale, w_norm, q_g_pos in pk.options:
            l0, l1, lskip = ue_outs[u_idx]
            diff = (l0 if pos == 0 else l1) - lskip
            if use_lyap_drift:
                tv = math.tanh(diff * inv_vmax)
                base_u = v_max * tv
            else:
                tv = 0.0
                base_u = diff
            t_vals.append(tv)
            sc = base_u * scale - prb_w * w_norm + w_vq * q_g_pos
            logits.append(sc * inv_t)
        logits.append(0.0)
        probs = _softmax(logits)
        ent_step = -sum(p * math.log(max(1e-12, p)) for p in probs)

        for j, (u_idx, pos, scale, w_norm, q_g_pos) in enumerate(pk.options):
            pj = probs[j]
            dlp_dz = (1.0 if j == pk.chosen_idx else 0.0) - pj
            dent_dz = -pj * (math.log(max(1e-12, pj)) + ent_step)
            d_obj_dsc = (weight_lp * dlp_dz + weight_ent * dent_dz) * inv_t
            d_base_ddiff = (1.0 - t_vals[j] * t_vals[j]) if use_lyap_drift else 1.0

            d_ue_out[u_idx][pos] += d_obj_dsc * scale * d_base_ddiff
            d_ue_out[u_idx][2] -= d_obj_dsc * scale * d_base_ddiff
            d_prb_w -= d_obj_dsc * w_norm
            if has_vq and q_g_pos != 0.0:
                d_w_vq += d_obj_dsc * q_g_pos

    grads[223] += d_prb_w * d_prb_w_d_raw
    if has_vq:
        grads[224] += d_w_vq * d_wvq_d_raw

    b1_off = HIDDEN_DIM * INPUT_DIM
    w2_off = b1_off + HIDDEN_DIM
    b2_off = w2_off + OUTPUT_DIM * HIDDEN_DIM

    for u_idx in range(n_elig):
        do = d_ue_out[u_idx]
        if do[0] == 0.0 and do[1] == 0.0 and do[2] == 0.0:
            continue
        hid = ue_hids[u_idx]
        feat = elig_feats[u_idx]
        d_hid = [0.0] * HIDDEN_DIM
        for o in range(OUTPUT_DIM):
            g_o = do[o]
            if g_o == 0.0:
                continue
            grads[b2_off + o] += g_o
            row2_off = w2_off + o * HIDDEN_DIM
            for h in range(HIDDEN_DIM):
                grads[row2_off + h] += g_o * hid[h]
                d_hid[h] += g_o * theta[row2_off + h]
        for h in range(HIDDEN_DIM):
            dh = d_hid[h] * (1.0 - hid[h] * hid[h])
            grads[b1_off + h] += dh
            row_off = h * INPUT_DIM
            for i in range(INPUT_DIM):
                grads[row_off + i] += dh * feat[i]


class _SCI_PPORolloutCollector:
    """Strictly causal stochastic rollout collector supporting BOTH vanilla PPO-Lag and PPO-BU4-HLG."""

    name = "sci_ppo_collector"

    def __init__(
        self,
        theta: Sequence[float],
        use_bu4_hlg: bool,
        temperature: float,
        rng_ns: str,
        rng_ep_tag: int,
        lam_sla: float,
        v_max: float = E3_7_V_MAX,
        safety_kappa: float = SAFETY_KAPPA,
    ):
        self.theta = list(theta)
        self.use_bu4_hlg = bool(use_bu4_hlg)
        self.temperature = float(temperature)
        self.rng_ns = rng_ns
        self.rng_ep_tag = rng_ep_tag
        self.lam_sla = float(lam_sla)
        self.v_max = float(v_max)
        self.safety_kappa = float(safety_kappa) if use_bu4_hlg else 0.0
        self.prb_w = 0.08 * _softplus(self.theta[223])
        self.w_vq = _softplus(self.theta[224]) if (use_bu4_hlg and len(self.theta) >= 225) else 0.0
        self.transitions: List[_BU4Transition] = []
        self._prev_misses: int = 0
        self._buf_q: List[float] = []
        self._last_comp: List[int] = []
        self._last_miss: List[int] = []
        self._eps_buf: List[float] = []

    def reset(self, cfg: CellConfig) -> None:
        self.transitions = []
        self._prev_misses = 0
        n = cfg.num_ues
        self._buf_q = [0.0] * n
        self._last_comp = [0] * n
        self._last_miss = [0] * n
        self._eps_buf = [0.0] * n
        for u in range(n):
            spec = cfg.class_of_ue(u)
            if spec.is_periodic and spec.is_protected_sla:
                self._eps_buf[u] = finite_horizon_buffered_miss_budget(
                    spec.sla_target_timely, spec.period_ns, self.safety_kappa, 5_000 * MS
                )

    def _sync_buf_q(self, ledger: HeteroVQLedger, cfg: CellConfig) -> List[float]:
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
        return self._buf_q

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
        q_vec = self._sync_buf_q(ledger, cfg) if self.use_bu4_hlg else [st.vq_sla_debt for st in ledger.ues]
        cur_misses = sum(st.public_missed_periods for st in ledger.ues if st.spec.is_protected_sla)
        cur_q_sum = sum(q_vec[u] for u in range(cfg.num_ues) if ledger.ues[u].spec.is_protected_sla)
        delta_misses = cur_misses - self._prev_misses
        self._prev_misses = cur_misses
        if self.transitions:
            self.transitions[-1].step_sla_cost += float(delta_misses) + 0.05 * cur_q_sum

        elig = ledger.eligible_ues(batch, set())
        if not elig:
            return []

        next_tscai = self._count_next_tscai(cut_ns, ledger, cfg)
        n_elig = len(elig)
        max_q = max((q_vec[u] for u in range(cfg.num_ues) if ledger.ues[u].spec.is_protected_sla), default=0.0)

        elig_feats: List[List[float]] = []
        ue_outs: List[List[float]] = []
        ue_meta: List[Tuple[int, int, int, bool, bool]] = []
        for u in elig:
            f = extract_hlg_causal_features(
                u=u,
                elig_count=n_elig,
                next_tscai_count=next_tscai,
                max_prot_debt=max_q if self.use_bu4_hlg else 0.0,
                batch=batch,
                cut_ns=cut_ns,
                ledger=ledger,
                channel=channel,
                cfg=cfg,
                use_vq=True,
                ablation_mode="full",
                starv_scale=2.0,
                prot_gate_k=3.0 if self.use_bu4_hlg else 0.0,
            )
            if self.use_bu4_hlg:
                f[15] = min(2.5, q_vec[u])
            elig_feats.append(f)
            ue_outs.append(actor_forward_ue(self.theta, f)[1])
            est_b, _ = ledger.ues[u].estimate()
            uncomp = (f[11] > 0.5) or (f[13] > 0.5)
            needs_u0 = f[12] > 0.5
            ue_meta.append((u, est_b, channel.public_mcs(u, batch), uncomp, needs_u0))

        n_plc_e = sum(1 for u in elig if ledger.ues[u].spec.name == "motion_plc")
        n_vis_e = sum(1 for u in elig if ledger.ues[u].spec.name == "vision_sensor")
        n_asy_e = sum(1 for u in elig if ledger.ues[u].spec.name == "async_event")
        mean_mcs = sum(m for _, _, m, _, _ in ue_meta) / float(n_elig)
        global_feat = [
            n_elig / 10.0,
            n_plc_e / 4.0,
            n_vis_e / 4.0,
            n_asy_e / 8.0,
            (mean_mcs - 5.0) / 11.0,
            min(3.0, cur_q_sum) / 3.0,
            next_tscai / 4.0,
            1.0,
        ]

        chosen: List[GrantSpec] = []
        used_idx: set[int] = set()
        free = [cfg.channel.prbs_per_slot, cfg.channel.prbs_per_slot]
        cnt = [0, 0]
        picks: List[_BU4PickStep] = []
        inv_t = 1.0 / self.temperature
        inv_vmax = 1.0 / self.v_max
        step_rew = 0.0

        for step_k in range(cfg.channel.max_grants_per_batch):
            opts: List[Tuple[int, int, float, float, float]] = []
            logits: List[float] = []
            w_list: List[int] = []
            for pos in (0, 1):
                if cnt[pos] >= cfg.channel.max_grants_per_slot or free[pos] <= 0:
                    continue
                for u_idx in range(n_elig):
                    if u_idx in used_idx:
                        continue
                    u, est_b, m_now, uncomp, needs_u0 = ue_meta[u_idx]
                    w = channel.min_width_for_bytes(m_now, est_b, free[pos])
                    cap_b = channel.width_table(m_now)[w]
                    if cap_b <= 0:
                        continue
                    frac = min(1.0, cap_b / float(max(1, est_b)))
                    scale = 0.35 + 0.65 * frac
                    w_norm = w / 51.0
                    finishes_now = cap_b >= est_b
                    if self.use_bu4_hlg and ledger.ues[u].spec.is_protected_sla and not uncomp:
                        if finishes_now:
                            g_pos = 1.0 if pos == 0 else (0.0 if needs_u0 else E3_7_U1_DISCOUNT)
                        else:
                            g_pos = 1.0 if pos == 1 else 0.85
                        q_g_pos = q_vec[u] * g_pos
                    else:
                        q_g_pos = 0.0
                    l0, l1, lskip = ue_outs[u_idx]
                    diff = (l0 if pos == 0 else l1) - lskip
                    base_u = self.v_max * math.tanh(diff * inv_vmax) if self.use_bu4_hlg else diff
                    sc = base_u * scale - self.prb_w * w_norm + self.w_vq * q_g_pos
                    opts.append((u_idx, pos, scale, w_norm, q_g_pos))
                    logits.append(sc * inv_t)
                    w_list.append(w)
            if not opts:
                break
            logits.append(0.0)
            probs = _softmax(logits)
            u_rand = keyed_u01(self.rng_ns, self.rng_ep_tag, batch, step_k)
            cdf = 0.0
            chosen_idx = len(opts)
            for j, pj in enumerate(probs):
                cdf += pj
                if u_rand <= cdf:
                    chosen_idx = j
                    break
            lp = math.log(max(1e-12, probs[chosen_idx]))
            picks.append(_BU4PickStep(options=opts, chosen_idx=chosen_idx, old_log_prob=lp))
            if chosen_idx == len(opts):
                break
            u_idx, pos, scale, w_norm, _ = opts[chosen_idx]
            u, est_b, m_now, uncomp, needs_u0 = ue_meta[u_idx]
            w = w_list[chosen_idx]
            chosen.append((u, pos))
            used_idx.add(u_idx)
            cnt[pos] += 1
            free[pos] -= w

            st = ledger.ues[u]
            cap_b = channel.width_table(m_now)[w]
            rem_ms = st.estimated_remaining_ns(cut_ns) / float(MS)
            req_ms = 4.65 if pos == 0 else 9.65
            if st.spec.is_periodic:
                q_boost = 0.70 + 1.60 * min(3.0, q_vec[u])
                if cap_b >= est_b and rem_ms >= req_ms:
                    step_rew += 0.35 + 0.18 * self.lam_sla * q_boost
                elif cap_b < est_b and rem_ms >= 9.65:
                    step_rew += (0.28 + 0.16 * self.lam_sla * q_boost) * (0.45 + 0.55 * (cap_b / float(max(1, est_b))))
                else:
                    step_rew -= 0.28
            else:
                if cap_b >= est_b and rem_ms + 5.0 >= req_ms:
                    step_rew += 0.48 * (1.0 + 0.25 * min(3.0, st.vq_starvation))
            step_rew -= 0.015 * w_norm

        if picks:
            self.transitions.append(
                _BU4Transition(
                    batch=batch,
                    elig_feats=elig_feats,
                    global_feat=global_feat,
                    picks=picks,
                    step_reward=step_rew,
                    step_sla_cost=0.0,
                )
            )

        u0_l = [u for u, p in chosen if p == 0]
        u1_l = [u for u, p in chosen if p == 1]
        return _order_slot_pair(u0_l, 0, batch, ledger, channel, cfg) + _order_slot_pair(
            u1_l, 1, batch, ledger, channel, cfg
        )


@dataclass(frozen=True)
class SCIPPOConfig:
    iterations: int = 50
    episodes_per_iter: int = 6  # 2 nominal + 2 harsh + 2 drift per PPO update
    train_episode_ms: int = 2_000
    val_episode_ms: int = 4_000
    gamma: float = 0.96
    gae_lambda: float = 0.92
    clip_eps: float = 0.20
    ppo_epochs: int = 3
    actor_lr: float = 0.014
    critic_lr: float = 0.020
    entropy_coef: float = 0.010
    temperature_init: float = 0.45
    temperature_final: float = 0.14
    sla_tol: float = 0.0008
    lambda_init: float = 2.5
    lambda_lr: float = 4.5
    lambda_min: float = 0.5
    lambda_max: float = 22.0
    fair_weight: float = 0.20


class VanillaPPOWithEDFLexWrapper:
    """Symmetric deployment-time `EDF-Lex-CBF` wrapper for vanilla `VQGuidedNeuralPolicy` (PPO-Lag raw).

    Gives vanilla PPO-Lagrangian the EXACT same `lex_r_hard=2` deployment safety filter as `BU4-HLG`
    without modifying `vq_rl.py`.
    """

    def __init__(self, theta: Sequence[float], name: str = "ppo_lag_raw_edf_lex", lex_r_hard: int = DEFAULT_LEX_R_HARD):
        self.base = VQGuidedNeuralPolicy(theta, use_vq=True, name=name, ablation_mode="full")
        self.name = name
        self.lex_r_hard = int(lex_r_hard)
        self._allowed_budget: List[int] = []

    def reset(self, cfg: CellConfig) -> None:
        self.base.reset(cfg)
        self._allowed_budget = [
            episode_allowed_miss_budget(cfg.class_of_ue(u).sla_target_timely, cfg.class_of_ue(u).period_ns, cfg.episode_duration_ns)
            if (cfg.class_of_ue(u).is_periodic and cfg.class_of_ue(u).is_protected_sla)
            else 0
            for u in range(cfg.num_ues)
        ]

    def select_grants(
        self,
        batch: int,
        cut_ns: int,
        ledger: HeteroVQLedger,
        channel: InFCorrelatedChannel,
        cfg: CellConfig,
    ) -> List[GrantSpec]:
        if self.lex_r_hard < 0:
            return self.base.select_grants(batch, cut_ns, ledger, channel, cfg)
        elig = ledger.eligible_ues(batch, set())
        if not elig:
            return []
        if len(self._allowed_budget) != cfg.num_ues:
            self.reset(cfg)
        # Compute next_tscai identical to VQGuidedNeuralPolicy
        cut_next = cut_ns + PERIOD_NS
        next_tscai = 0
        for u in range(cfg.num_ues):
            st = ledger.ues[u]
            if not st.spec.is_periodic or st.phase_anchor_ns is None or cut_next < st.phase_anchor_ns + 400_000:
                continue
            k = (cut_next - 400_000 - st.phase_anchor_ns) // st.spec.period_ns
            rel_k = st.phase_anchor_ns + k * st.spec.period_ns
            if 0 <= rel_k < cfg.episode_duration_ns and cut_ns < rel_k + 400_000 <= cut_next:
                next_tscai += 1

        ue_info = {}
        for u in elig:
            f = extract_hlg_causal_features(
                u, len(elig), next_tscai, 0.0, batch, cut_ns, ledger, channel, cfg,
                use_vq=True, ablation_mode="full", starv_scale=2.0, prot_gate_k=0.0,
            )
            l0, l1, lskip = self.base._forward_ue(f)
            st = ledger.ues[u]
            est_b, _ = st.estimate()
            m_now = channel.public_mcs(u, batch)
            rem_ms = st.estimated_remaining_ns(cut_ns) / float(MS)
            uncomp = (f[11] > 0.5) or (f[13] > 0.5)
            needs_u0 = f[12] > 0.5
            ct = 0 if (uncomp or not st.spec.is_protected_sla) else lex_cbf_tier_for_budget(
                self._allowed_budget[u], st.public_missed_periods, self.lex_r_hard
            )
            ue_info[u] = (l0, l1, lskip, est_b, m_now, rem_ms, needs_u0, ct)

        chosen: List[GrantSpec] = []
        used: set[int] = set()
        free = [cfg.channel.prbs_per_slot, cfg.channel.prbs_per_slot]
        cnt = [0, 0]
        inv_prb = 1.0 / float(cfg.channel.prbs_per_slot)
        for _ in range(cfg.channel.max_grants_per_batch):
            best_key: Tuple = (0, 0, 0, 0.0, 0, 0.0)
            best_pick: Optional[Tuple[int, int, int]] = None
            for pos in (0, 1):
                if cnt[pos] >= cfg.channel.max_grants_per_slot or free[pos] <= 0:
                    continue
                for u in elig:
                    if u in used:
                        continue
                    l0, l1, lskip, est_b, m_now, rem_ms, needs_u0, ct = ue_info[u]
                    w = channel.min_width_for_bytes(m_now, est_b, free[pos])
                    cap_b = channel.width_table(m_now)[w]
                    if cap_b <= 0:
                        continue
                    frac = min(1.0, cap_b / float(max(1, est_b)))
                    fin = cap_b >= est_b
                    sc = ((l0 if pos == 0 else l1) - lskip) * (0.35 + 0.65 * frac) - self.base.prb_weight * (w * inv_prb)
                    gate_ok = not (pos == 1 and needs_u0)
                    if ct > 0 and gate_ok:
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


def train_sci_ppo_seed(
    seed: int,
    use_bu4_hlg: bool,
    pcfg: SCIPPOConfig = SCIPPOConfig(),
    seed_cfg: SeedSplitConfig = SeedSplitConfig(),
) -> Tuple[List[float], List[dict], dict]:
    """Train 1 seed of either Vanilla PPO-Lag (`use_bu4_hlg=False`) or PPO-BU4-HLG (`use_bu4_hlg=True`)
    strictly on `TRAIN [0..911]` with identical lexicographic TRAIN-val selection as E3.7.
    """
    tag = "ppo_bu4_hlg" if use_bu4_hlg else "ppo_lag_raw"
    ns = f"sci_{tag}_s{seed}"
    train_cfg = make_v4_cell_config(episode_duration_ns=pcfg.train_episode_ms * MS)
    val_cfg = make_v4_cell_config(episode_duration_ns=pcfg.val_episode_ms * MS)

    dim_a = num_hlg_policy_params() if use_bu4_hlg else num_policy_params()
    dim_c = num_critic_params()
    theta = [0.10 * keyed_normal(ns, 0, "a_init", d) for d in range(dim_a)]
    theta[222] = -0.45
    if use_bu4_hlg:
        theta[224] = 1.6  # initial softplus(1.6) ~ 1.78 Lyapunov drift weight (same as E3.7!)
    phi = [0.05 * keyed_normal(ns, 0, "c_init", d) for d in range(dim_c)]

    opt_a = _AdamState(dim_a, lr=pcfg.actor_lr)
    opt_c = _AdamState(dim_c, lr=pcfg.critic_lr)
    lam_sla = pcfg.lambda_init

    # Same 12-episode TRAIN [900..911] validation grid as E3.7
    val_pairs = (
        (900, "nominal_inf"), (901, "nominal_inf"), (902, "nominal_inf"), (903, "nominal_inf"),
        (904, "harsh_clutter_inf"), (905, "harsh_clutter_inf"), (906, "harsh_clutter_inf"), (907, "harsh_clutter_inf"),
        (908, "drift_surge_inf"), (909, "drift_surge_inf"), (910, "drift_surge_inf"), (911, "drift_surge_inf"),
    )
    regimes = ("nominal_inf", "harsh_clutter_inf", "drift_surge_inf")
    val_iters = {14, 24, 34, 42, pcfg.iterations - 1}
    val_records: List[Tuple[float, float, float, float, float, int, List[float]]] = []
    history: List[dict] = []
    t0 = 0.0

    for it in range(pcfg.iterations):
        frac_it = it / float(max(1, pcfg.iterations - 1))
        temp = pcfg.temperature_init * (1.0 - frac_it) + pcfg.temperature_final * frac_it
        batch_transitions: List[Tuple[_BU4Transition, float, float]] = []
        ep_sfs, ep_asys, ep_mets = [], [], []

        for k in range(pcfg.episodes_per_iter):
            ep_id = (it * pcfg.episodes_per_iter + k) % 900
            rg = regimes[k % 3]
            collector = _SCI_PPORolloutCollector(
                theta=theta,
                use_bu4_hlg=use_bu4_hlg,
                temperature=temp,
                rng_ns=ns,
                rng_ep_tag=it * 100 + k + 1,
                lam_sla=lam_sla,
            )
            cm = None
            cc = None
            so = -2.0 if rg == "harsh_clutter_inf" else 0.0
            if rg == "drift_surge_inf":
                cm, cc = build_v4_drift_surge_episode("train", ep_id, train_cfg)
            res = run_episode(
                "train", ep_id, train_cfg, collector, seed_cfg=seed_cfg, allow_cert=False,
                sinr_offset_db=so, custom_messages=cm, custom_channel=cc,
            )
            ep_sfs.append(res.sla_shortfall_sum)
            ep_asys.append(res.class_timely_rate["async_event"])
            ep_mets.append(1.0 if res.all_protected_slas_met else 0.0)

            trs = collector.transitions
            if not trs:
                continue
            miss_pen = 0.0 if res.all_protected_slas_met else 1.0
            ep_term = (
                4.0 * res.class_timely_rate["async_event"]
                + 4.0 * pcfg.fair_weight * res.class_worst_ue_rate["async_event"]
                - 3.5 * lam_sla * res.sla_shortfall_sum
                - 0.35 * lam_sla * miss_pen
            )
            trs[-1].step_reward += ep_term

            T = len(trs)
            vals = [critic_forward(phi, tr.global_feat)[1] for tr in trs]
            advs = [0.0] * T
            rets = [0.0] * T
            gae = 0.0
            for t in range(T - 1, -1, -1):
                r_t = trs[t].step_reward - 0.60 * lam_sla * trs[t].step_sla_cost
                v_next = 0.0 if t == T - 1 else vals[t + 1]
                delta = r_t + pcfg.gamma * v_next - vals[t]
                gae = delta + pcfg.gamma * pcfg.gae_lambda * gae
                advs[t] = gae
                rets[t] = gae + vals[t]
            for t in range(T):
                batch_transitions.append((trs[t], advs[t], rets[t]))

        if batch_transitions:
            all_adv = [a for _, a, _ in batch_transitions]
            m_a = sum(all_adv) / len(all_adv)
            sd_a = math.sqrt(sum((a - m_a) ** 2 for a in all_adv) / len(all_adv) + 1e-8)
            norm_batch = [(tr, (a - m_a) / sd_a, ret) for tr, a, ret in batch_transitions]
            inv_n = 1.0 / float(len(norm_batch))

            for _ in range(pcfg.ppo_epochs):
                g_a = [0.0] * dim_a
                g_c = [0.0] * dim_c
                for tr, adv_n, ret_t in norm_batch:
                    old_lp = sum(pk.old_log_prob for pk in tr.picks)
                    new_lp, _ = evaluate_bu4_batch_logprob(
                        theta, tr.elig_feats, tr.picks, temp, v_max=E3_7_V_MAX, use_lyap_drift=use_bu4_hlg
                    )
                    ratio = math.exp(max(-10.0, min(10.0, new_lp - old_lp)))
                    if (adv_n >= 0.0 and ratio <= 1.0 + pcfg.clip_eps) or (adv_n < 0.0 and ratio >= 1.0 - pcfg.clip_eps):
                        w_lp = ratio * adv_n * inv_n
                    else:
                        w_lp = 0.0
                    w_ent = pcfg.entropy_coef * inv_n
                    if w_lp != 0.0 or w_ent != 0.0:
                        bu4_actor_batch_backward_add(
                            theta, tr.elig_feats, tr.picks, temp, w_lp, w_ent, g_a,
                            v_max=E3_7_V_MAX, use_lyap_drift=use_bu4_hlg,
                        )
                    _, v_pred = critic_forward(phi, tr.global_feat)
                    critic_backward_add(phi, tr.global_feat, 2.0 * (v_pred - ret_t) * inv_n, g_c)
                opt_a.step(theta, g_a, ascent=True, clip_norm=1.5)
                opt_c.step(phi, g_c, ascent=False, clip_norm=2.0)

        mean_sf = sum(ep_sfs) / max(1, len(ep_sfs))
        mean_asy = sum(ep_asys) / max(1, len(ep_asys))
        mean_met = sum(ep_mets) / max(1, len(ep_mets))
        lam_sla = max(
            pcfg.lambda_min,
            min(pcfg.lambda_max, lam_sla + pcfg.lambda_lr * ((mean_sf - pcfg.sla_tol) + 0.02 * (1.0 - mean_met))),
        )

        val_info: dict = {}
        if it in val_iters:
            if use_bu4_hlg:
                det_pol: object = ScalableBUHLGPolicy(
                    theta, use_vq=True, name="val", ablation_mode="full",
                    safety_kappa=SAFETY_KAPPA, v_max=E3_7_V_MAX, lex_r_hard=-1,
                    u1_drift_discount=E3_7_U1_DISCOUNT, use_edf_lex=True, use_vq_urg=False,
                )
            else:
                det_pol = VQGuidedNeuralPolicy(theta, use_vq=True, name="val", ablation_mode="full")
            v_sfs, v_mets, v_asys, v_wues = [], [], [], []
            for v_ep, v_rg in val_pairs:
                cm = None
                cc = None
                so = -2.0 if v_rg == "harsh_clutter_inf" else 0.0
                if v_rg == "drift_surge_inf":
                    cm, cc = build_v4_drift_surge_episode("train", v_ep, val_cfg)
                rv = run_episode(
                    "train", v_ep, val_cfg, det_pol, seed_cfg=seed_cfg, allow_cert=False,  # type: ignore[arg-type]
                    sinr_offset_db=so, custom_messages=cm, custom_channel=cc,
                )
                v_sfs.append(rv.sla_shortfall_sum)
                v_mets.append(1.0 if rv.all_protected_slas_met else 0.0)
                v_asys.append(rv.class_timely_rate["async_event"])
                v_wues.append(rv.class_worst_ue_rate["async_event"])
            m_sf = sum(v_sfs) / len(v_sfs)
            m_met = sum(v_mets) / len(v_mets)
            m_asy = sum(v_asys) / len(v_asys)
            m_wue = sum(v_wues) / len(v_wues)
            val_records.append((m_met, m_sf, m_asy + pcfg.fair_weight * m_wue, m_asy, m_wue, it, list(theta)))
            val_info = {
                "val_met_3reg": round(m_met, 4),
                "val_sf_3reg": round(m_sf, 5),
                "val_async_3reg": round(m_asy, 5),
                "val_wue_3reg": round(m_wue, 5),
            }

        history.append({
            "iteration": it,
            "lam_sla": round(lam_sla, 4),
            "train_met": round(mean_met, 4),
            "train_sf": round(mean_sf, 5),
            "train_async": round(mean_asy, 5),
            **val_info,
        })

    # Same 4-tier strict lexicographic TRAIN-val selection as E3.7
    t1 = [r for r in val_records if r[0] >= 0.999 and r[1] <= 0.0020]
    t2 = [r for r in val_records if r[0] >= 0.916 and r[1] <= 0.0020]
    t3 = [r for r in val_records if r[1] <= 0.0050]
    if t1:
        ch = max(t1, key=lambda r: (r[2], -r[1]))
        tier = "Strict_100pct_train_val"
    elif t2:
        ch = max(t2, key=lambda r: (r[2], r[0], -r[1]))
        tier = "Strict_92pct_train_val"
    elif t3:
        ch = max(t3, key=lambda r: (r[0], r[2], -r[1]))
        tier = "S0_sf_fallback"
    else:
        ch = min(val_records, key=lambda r: (r[1], -r[0], -r[2]))
        tier = "min_shortfall_fallback"

    best_theta = ch[6]
    meta = {
        "seed": seed,
        "algo": tag,
        "selection_tier": tier,
        "selected_iter": ch[5],
        "train_episodes": pcfg.iterations * pcfg.episodes_per_iter,
        "val_episodes": len(val_iters) * len(val_pairs),
        "total_episodes": pcfg.iterations * pcfg.episodes_per_iter + len(val_iters) * len(val_pairs),
        "train_val_all_met_3reg": round(ch[0], 4),
        "train_val_sf_3reg": round(ch[1], 5),
        "train_val_async_3reg": round(ch[3], 5),
        "train_val_wue_3reg": round(ch[4], 5),
        "learned_w_vq": round(_softplus(best_theta[224]), 4) if use_bu4_hlg else 0.0,
    }
    return best_theta, history, meta


# ---------------------------------------------------------------------------
# 3. Exact Combinatorial Branch-and-Bound Solver & Non-Causal Oracle Reference
# ---------------------------------------------------------------------------

class ExactCombinatorialBUHLGPolicy(ScalableBUHLGPolicy):
    """Exact global combinatorial maximizer of our per-batch BU4-HLG + EDF-Lex-CBF objective.

    Directly measures the greedy suboptimality gap `C_greedy` in Proposition 2 by replacing greedy
    sequential selection with an exact Branch-and-Bound search over all valid `(U0, U1)` grant sets
    satisfying `|U0|<=G_slot`, `|U1|<=G_slot`, `|U0|+|U1|<=G_max`, and exact PRB capacity per slot.
    """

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
        max_prot_debt = max(
            (q_buf[j] for j in range(cfg.num_ues) if ledger.ues[j].spec.is_protected_sla),
            default=0.0,
        )
        inv_vmax = 1.0 / self.v_max
        inv_prb = 1.0 / float(cfg.channel.prbs_per_slot)
        W_slot = cfg.channel.prbs_per_slot

        # Precompute exact per-UE full-slot options (pos=0, pos=1) + scores
        # Each UE item: (u, is_crit_0, is_crit_1, w0, sc0, w1, sc1, prio_weight)
        ue_opts: List[Tuple[int, int, int, int, float, int, float]] = []
        for u in elig:
            st = ledger.ues[u]
            feat = extract_hlg_causal_features(
                u=u, elig_count=n_elig, next_tscai_count=next_tscai, max_prot_debt=max_prot_debt,
                batch=batch, cut_ns=cut_ns, ledger=ledger, channel=channel, cfg=cfg,
                use_vq=self.use_vq, ablation_mode=self.ablation_mode,
                starv_scale=self.starv_scale, prot_gate_k=self.prot_gate_k,
            )
            if self.ablation_mode != "no_vq" and self.safety_kappa > 0.0:
                feat[15] = min(2.5, q_buf[u])
            l_u0, l_u1, l_skip = self._forward_ue(feat)
            est_b, _ = st.estimate()
            m_now = channel.public_mcs(u, batch)
            rem_ms = st.estimated_remaining_ns(cut_ns) / float(MS)
            uncomp = (feat[11] > 0.5) or (feat[13] > 0.5)
            needs_u0 = feat[12] > 0.5
            lyap_u0 = 0.0 if (self.vq_drift_weight <= 0.0 or uncomp or not st.spec.is_protected_sla) else self.vq_drift_weight * q_buf[u]
            ct = 0 if (uncomp or not st.spec.is_protected_sla) else lex_tiers[u]

            w_des = channel.min_width_for_bytes(m_now, est_b, W_slot)
            cap_b = channel.width_table(m_now)[w_des]
            if cap_b <= 0:
                continue
            frac = min(1.0, cap_b / float(max(1, est_b)))
            fin = cap_b >= est_b

            # Slot 0 score
            b0 = self.v_max * math.tanh((l_u0 - l_skip) * inv_vmax)
            g0 = 1.0 if fin else 0.85
            sc0 = b0 * (0.35 + 0.65 * frac) - self.prb_weight * (w_des * inv_prb) + lyap_u0 * g0
            # Critical EDF priority boost for exact additive combinatorial lexicographic equivalence
            crit0 = 0
            if ct > 0:
                crit0 = 10_000 + (2_000 if needs_u0 else 0) + (1_000 if ct == 3 else 0) + int(max(0.0, 40.0 - rem_ms) * 10) + (5 if fin else 0)

            # Slot 1 score
            b1 = self.v_max * math.tanh((l_u1 - l_skip) * inv_vmax)
            g1 = (0.0 if needs_u0 else self.u1_drift_discount) if fin else 1.0
            sc1 = b1 * (0.35 + 0.65 * frac) - self.prb_weight * (w_des * inv_prb) + lyap_u0 * g1
            crit1 = 0
            if ct > 0 and not needs_u0:
                crit1 = 10_000 + (1_000 if ct == 3 else 0) + int(max(0.0, 40.0 - rem_ms) * 10) + (5 if not fin else 0)

            # Only consider candidates with positive score or critical status
            if sc0 > 0.0 or sc1 > 0.0 or crit0 > 0 or crit1 > 0:
                ue_opts.append((u, crit0, crit1, w_des, sc0, w_des, sc1))

        # Sort by best possible contribution descending for aggressive Branch-and-Bound pruning
        ue_opts.sort(key=lambda x: (max(x[1], x[2]), max(x[4], x[6])), reverse=True)
        n_opt = len(ue_opts)
        G_slot = cfg.channel.max_grants_per_slot
        G_max = cfg.channel.max_grants_per_batch

        # Suffix upper bounds for B&B pruning
        best_crit_per = [max(x[1], x[2]) for x in ue_opts]
        best_sc_per = [max(0.0, x[4], x[6]) for x in ue_opts]

        best_val = (0, 0.0)
        best_u0: List[int] = []
        best_u1: List[int] = []
        cur_u0: List[int] = []
        cur_u1: List[int] = []

        def dfs(idx: int, c0: int, c1: int, rem0: int, rem1: int, cur_crit: int, cur_sc: float) -> None:
            nonlocal best_val, best_u0, best_u1
            if (cur_crit, cur_sc) > best_val:
                best_val = (cur_crit, cur_sc)
                best_u0 = list(cur_u0)
                best_u1 = list(cur_u1)
            rem_slots = G_max - (c0 + c1)
            if idx >= n_opt or rem_slots <= 0:
                return
            # Optimistic upper bound on remaining `rem_slots` picks
            ub_crit = cur_crit + sum(best_crit_per[idx : min(n_opt, idx + rem_slots)])
            if ub_crit < best_val[0]:
                return
            if ub_crit == best_val[0]:
                ub_sc = cur_sc + sum(best_sc_per[idx : min(n_opt, idx + rem_slots)])
                if ub_sc <= best_val[1] + 1e-9:
                    return

            u, cr0, cr1, w0, sc0, w1, sc1 = ue_opts[idx]
            # Branch 1: Put in U0 (exact full width or partial fit if >0 PRBs remain)
            if c0 < G_slot and rem0 > 0 and (cr0 > 0 or sc0 > 0.0):
                w_use0 = min(w0, rem0)
                if w_use0 == w0 or not ledger.ues[u].spec.is_protected_sla or cr0 == 0:
                    cur_u0.append(u)
                    dfs(idx + 1, c0 + 1, c1, rem0 - w_use0, rem1, cur_crit + cr0, cur_sc + sc0)
                    cur_u0.pop()
            # Branch 2: Put in U1
            if c1 < G_slot and rem1 > 0 and (cr1 > 0 or sc1 > 0.0):
                w_use1 = min(w1, rem1)
                if w_use1 == w1 or not ledger.ues[u].spec.is_protected_sla or cr1 == 0:
                    cur_u1.append(u)
                    dfs(idx + 1, c0, c1 + 1, rem0, rem1 - w_use1, cur_crit + cr1, cur_sc + sc1)
                    cur_u1.pop()
            # Branch 3: Skip UE
            dfs(idx + 1, c0, c1, rem0, rem1, cur_crit, cur_sc)

        dfs(0, 0, 0, W_slot, W_slot, 0, 0.0)
        return order_slot_grants_general(best_u0, 0, batch, ledger, channel, cfg) + order_slot_grants_general(
            best_u1, 1, batch, ledger, channel, cfg
        )


class NonCausalOracleProtectedPolicy:
    """NON-DEPLOYABLE 1-Batch Information-Oracle Upper Reference (Strict Protection + True Future MCS/CRC).

    Explicitly labeled NON-CAUSAL / NOT DEPLOYABLE. Peeks at `actual_mcs(u, batch)` (zero 1-batch CQI lag)
    and exact CRC outcome `decode_succeeds(u, batch, pos, attempt=1)` so it never wastes a grant on a failing
    channel realization, while strictly preserving protected periodic SLA constraints via EDF-Lex-CBF and
    maximizing async timely completions + worst-UE fairness. Quantifies how much of the remaining gap is
    irreducible physical/causal information loss vs scheduler suboptimality!
    """

    def __init__(self, name: str = "non_causal_1batch_oracle_ref"):
        self.name = name
        self._buf_q: List[float] = []
        self._last_comp: List[int] = []
        self._last_miss: List[int] = []
        self._eps_buf: List[float] = []
        self._allowed_budget: List[int] = []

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
                self._eps_buf[u] = finite_horizon_buffered_miss_budget(spec.sla_target_timely, spec.period_ns, 0.90, 5_000 * MS)
                self._allowed_budget[u] = episode_allowed_miss_budget(spec.sla_target_timely, spec.period_ns, cfg.episode_duration_ns)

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
        if len(self._buf_q) != cfg.num_ues:
            self.reset(cfg)
        for u in range(cfg.num_ues):
            st = ledger.ues[u]
            if st.spec.is_periodic and st.spec.is_protected_sla:
                dc = st.public_completed_periods - self._last_comp[u]
                dm = st.public_missed_periods - self._last_miss[u]
                if dc > 0 or dm > 0:
                    self._buf_q[u] = max(0.0, self._buf_q[u] + float(dm) - self._eps_buf[u] * float(dc))
                    self._last_comp[u] = st.public_completed_periods
                    self._last_miss[u] = st.public_missed_periods

        chosen: List[GrantSpec] = []
        used: set[int] = set()
        free = [cfg.channel.prbs_per_slot, cfg.channel.prbs_per_slot]
        cnt = [0, 0]

        for _ in range(cfg.channel.max_grants_per_batch):
            best_key: Tuple = (-1, 0, 0, -1e9)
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
                    # NON-CAUSAL ORACLE PEEK: exact true MCS & exact CRC success on this (batch, pos)!
                    att = 2 if st.retry_debt_bytes > 0 else 1
                    crc_ok = channel.decode_succeeds(u, batch, pos, att)
                    m_true = channel.actual_mcs(u, batch)
                    w_pub = channel.min_width_for_bytes(channel.public_mcs(u, batch), est_b, free[pos])
                    cap_true = channel.width_table(m_true)[w_pub]
                    if cap_true <= 0:
                        continue
                    rem_ms = st.estimated_remaining_ns(cut_ns) / float(MS)
                    fin = cap_true >= est_b
                    needs_u0 = st.spec.is_periodic and fin and (4.30 <= rem_ms < 9.30)
                    uncomp = st.spec.is_periodic and ((fin and rem_ms < 4.30) or ((not fin) and rem_ms < 9.30))
                    if st.spec.is_protected_sla and (uncomp or (pos == 1 and needs_u0)):
                        continue
                    if not crc_ok:
                        # Avoid wasting slot on doomed CRC unless no succeeding UE exists
                        crc_tier = 0
                    else:
                        crc_tier = 1
                    if st.spec.is_protected_sla:
                        ct = lex_cbf_tier_for_budget(self._allowed_budget[u], st.public_missed_periods, 2)
                        is_urgent = 1 if (ct > 0 or self._buf_q[u] > 0.35 or (fin and needs_u0)) else 0
                        slot_p = 1 if ((pos == 0 and fin) or (pos == 1 and not fin)) else 0
                        sc = (12.0 * self._buf_q[u] + 3.0 * ct + 2.0) * (1.0 if slot_p else 0.75) - 0.02 * w_pub
                        key = (crc_tier, is_urgent, 1 if (pos == 0 and needs_u0) else 0, sc - 0.1 * rem_ms)
                    else:
                        if fin and rem_ms < (4.65 if pos == 0 else 9.65):
                            continue
                        sc = 5.5 * (1.0 + 0.45 * min(3.0, st.vq_starvation)) * (1.0 if fin else 0.3) * (1.0 if pos == 0 else 0.85) - 0.03 * w_pub + 0.15 * max(0.0, 20.0 - rem_ms)
                        key = (crc_tier, 0, 0, sc)
                    if key > best_key:
                        best_key = key
                        best_pick = (u, pos, w_pub)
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
# 4. Multi-Scale, TSN-Geometry & Physical-Impairment Scenario Builders
# ---------------------------------------------------------------------------

def make_scaled_cell_config(scale_name: str, episode_duration_ns: int = 5_000 * MS) -> CellConfig:
    """Build standard-grounded multi-UE / multi-bandwidth 3GPP TS 38.104 (30 kHz SCS) cell configs."""
    specs = {
        # Fixed 20 MHz (51 PRB, 4 grants/batch, 2/slot) load sweep
        "load_12ue": (3, 3, 6, 51, 2, 4, 320),
        "nominal_16ue": (4, 4, 8, 51, 2, 4, 320),
        "load_18ue": (4, 4, 10, 51, 2, 4, 320),
        "load_20ue": (4, 4, 12, 51, 2, 4, 320),
        # Proportional multi-bandwidth scaling (3GPP TS 38.104: 20/30/40 MHz @ 30 kHz SCS)
        "bw30_24ue": (6, 6, 12, 78, 3, 6, 480),
        "bw40_32ue": (8, 8, 16, 106, 4, 8, 640),
    }
    if scale_name not in specs:
        raise ValueError(f"unknown scale_name={scale_name!r}")
    n_plc, n_vis, n_asy, prbs, g_slot, g_batch, tsn_us = specs[scale_name]
    plc_ids = tuple(range(0, n_plc))
    vis_ids = tuple(range(n_plc, n_plc + n_vis))
    asy_ids = tuple(range(n_plc + n_vis, n_plc + n_vis + n_asy))
    classes = (
        TrafficClassSpec("motion_plc", plc_ids, True, 20 * MS, (100,), (15 * MS,), 0.98, True),
        TrafficClassSpec("vision_sensor", vis_ids, True, 40 * MS, (1000,), (30 * MS,), 0.90, True),
        TrafficClassSpec("async_event", asy_ids, False, 35 * MS, (200, 400), (15 * MS, 20 * MS), 0.0, False, "uniform", 20 * MS, 50 * MS),
    )
    ch_cfg = InFChannelConfig(prbs_per_slot=prbs, max_grants_per_slot=g_slot, max_grants_per_batch=g_batch)
    tsn_cfg = TSNGateConfig(window_open_offset_ns=100 * US, window_duration_ns=tsn_us * US)
    return CellConfig(episode_duration_ns=episode_duration_ns, drain_duration_ns=100 * MS, classes=classes, channel=ch_cfg, tsn=tsn_cfg, drop_expired_at_ue=True)


def make_tsn_geometry_config(tsn_name: str, episode_duration_ns: int = 5_000 * MS) -> CellConfig:
    base = make_v4_cell_config(episode_duration_ns=episode_duration_ns)
    tsn_map = {
        "tsn_open_port": TSNGateConfig(cycle_ns=PERIOD_NS, bps=100_000_000, window_open_offset_ns=0, window_duration_ns=4_950 * US),
        "tsn_nominal_320us": TSNGateConfig(cycle_ns=PERIOD_NS, bps=100_000_000, window_open_offset_ns=100 * US, window_duration_ns=320 * US),
        "tsn_tight_200us": TSNGateConfig(cycle_ns=PERIOD_NS, bps=100_000_000, window_open_offset_ns=100 * US, window_duration_ns=200 * US),
        "tsn_shifted_350us": TSNGateConfig(cycle_ns=PERIOD_NS, bps=100_000_000, window_open_offset_ns=350 * US, window_duration_ns=320 * US),
    }
    if tsn_name not in tsn_map:
        raise ValueError(f"unknown tsn_name={tsn_name!r}")
    return CellConfig(episode_duration_ns=base.episode_duration_ns, drain_duration_ns=base.drain_duration_ns, classes=base.classes, channel=base.channel, tsn=tsn_map[tsn_name], drop_expired_at_ue=True)


class ImpairedInFChannel(InFCorrelatedChannel):
    """Strictly causal physical-layer CQI impairment wrapper (noisy or 2-batch delayed public CQI).

    Leaves true `actual_mcs` and physical CRC channel untouched while corrupting/delaying ONLY
    the causal `public_mcs(ue, batch)` observation visible to the scheduler & link adaptation.
    """

    def __init__(
        self,
        split: str,
        episode_id: int,
        num_ues: int,
        total_batches: int,
        cfg: InFChannelConfig,
        sinr_offset_db: float = 0.0,
        cqi_lag_batches: int = 1,
        cqi_noise_prob: float = 0.0,
    ):
        self.cqi_lag_batches = max(1, int(cqi_lag_batches))
        self.cqi_noise_prob = float(cqi_noise_prob)
        super().__init__(split, episode_id, num_ues, total_batches, cfg, sinr_offset_db)

    def public_mcs(self, ue: int, batch: int) -> int:
        m = self.actual_mcs(ue, max(0, batch - self.cqi_lag_batches))
        if self.cqi_noise_prob > 0.0:
            u = keyed_u01(f"{self.ns_tag}_cqinoise", self.episode_id, ue, batch)
            if u < 0.5 * self.cqi_noise_prob:
                m -= 1
            elif u < self.cqi_noise_prob:
                m += 1
        return max(self.cfg.min_mcs, min(self.cfg.max_mcs, m))


def make_impairment_cfg_and_channel(
    imp_name: str, split: str, episode_id: int
) -> Tuple[CellConfig, InFCorrelatedChannel]:
    base = make_v4_cell_config()
    if imp_name == "imp_cqi_noise_30pct":
        ch = ImpairedInFChannel(split, episode_id, base.num_ues, base.total_batches, base.channel, cqi_lag_batches=1, cqi_noise_prob=0.30)
        return base, ch
    if imp_name == "imp_cqi_lag_2batch":
        ch = ImpairedInFChannel(split, episode_id, base.num_ues, base.total_batches, base.channel, cqi_lag_batches=2, cqi_noise_prob=0.0)
        return base, ch
    if imp_name == "imp_harq_fb_delay_5ms":
        ch_cfg = InFChannelConfig(feedback_delay_ns=5_500 * US)
        cfg = CellConfig(base.episode_duration_ns, base.drain_duration_ns, base.classes, ch_cfg, base.tsn, True)
        ch = InFCorrelatedChannel(split, episode_id, cfg.num_ues, cfg.total_batches, cfg.channel)
        return cfg, ch
    if imp_name == "imp_high_bler_20pct":
        ch_cfg = InFChannelConfig(bler_init=0.20)
        cfg = CellConfig(base.episode_duration_ns, base.drain_duration_ns, base.classes, ch_cfg, base.tsn, True)
        ch = InFCorrelatedChannel(split, episode_id, cfg.num_ues, cfg.total_batches, cfg.channel)
        return cfg, ch
    raise ValueError(f"unknown imp_name={imp_name!r}")
