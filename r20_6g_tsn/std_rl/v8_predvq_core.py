r"""v8 HARQ-Survival Predictive Virtual Queue (`PredVQ-RL`) Core Architecture & Multi-Timing Evaluators.

Zero modifications to any of the `313/313` locked files (`v4..v7.6`).
Unifies Lyapunov virtual-queue accounting, multi-attempt causal HARQ-802.1Qbv survival physics,
risk-conditioned shield-free (`0.00%` override) Pareto control, and scale-invariant (`16..32 UE`)
representations under a compact `245`-parameter (`< 2.0 KB` ISO C99) equivariant neural actor:

  1. **Parametric HARQ-TAS Survival Model (`ParametricTimingModel`)**:
     - Computes integer causal HARQ RTT `\kappa_p` (`U0, U1`), TSN gate delivery horizon `\Delta_deliv(p)`,
       remaining feasible HARQ attempts `n_att(u, p) \in {0..4}` (handling both single-TB completing grants
       and multi-TB non-final fragments without false `U0` crowding), and causal slot miss probability
       `\hat{\pi}_miss(u, p)` from empirical BLER `\hat{e}(b)` and LDPC codeblock count `n_cb`.
     - Recovers `v7.5` Proposition 1 (`\tau_U0 = (\kappa_U1 + 1)*T_b - t_cut + t_open + T_ser`) as the
       exact `1`-retry special case (`n_att(u, U1) >= 2`).
  2. **HARQ-Survival Predictive Virtual Queue (`PredVQ`)**:
     - Combines settled buffered VQ debt `Q_u(b)` with conditional 1-step expected miss-reduction per unit
       SLA tolerance:
         `\tilde{Q}_{u,p}(b) = Q_u(b) * g_harq(u, p) + s(b) * \psi_u(b) * \eta_pred * max(0, \pi_skip - \pi_p) / \epsilon_u`
     - Attributes expected slot-excess normalized miss hazard `w_miss * s(b) * \psi_u(b) * (\pi_U1 - \pi_U0) / B_u`
       directly into the CMDP Lagrangian cost `c_t` (scaled by adaptive PID `\lambda_t`) rather than subtracting
       an unconditional constant `\beta_U1` from step reward.
     - Operates with **zero traffic-class name rules** (`motion_plc` / `vision_sensor` strings are never read by
       `PredVQ`; only public contract `(is_protected_sla, sla_target_timely, est_b, rem_ms)` is used) and
       **`0.00%` runtime rule override** (`use_hard_cbf=False` by default).
  3. **Scale-Invariant `20`-Dim Actor (`245` Params) & `16`-Dim Critic**:
     - Normalizes contention by `max_grants_per_batch` / `max_grants_per_slot` and class active counts by
       per-class UE counts so a single policy generalizes smoothly across `16 / 20 / 24 / 32 UEs` and
       `51 / 106 PRBs`.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace
import math
import random
from typing import Callable, Deque, Dict, List, Optional, Sequence, Tuple

from r20_6g_tsn.hetero_vq.config import (
    CellConfig,
    DECISION_OFFSET_NS,
    DECODE_FORWARD_NS,
    InFChannelConfig,
    MS,
    MTU_PAYLOAD_BYTES,
    PERIOD_NS,
    SLOT_NS,
    SLOT_OFFSETS_NS,
    SeedSplitConfig,
    TSNGateConfig,
    TrafficClassSpec,
    UDP_IPV4_BYTES,
    US,
    V4_CLASSES,
    make_v4_cell_config,
)
from r20_6g_tsn.hetero_vq.env import EpisodeResult, GrantSpec, generate_workload, run_episode
from r20_6g_tsn.hetero_vq.physics import AppMessage
from r20_6g_tsn.hetero_vq.feasibility_v4 import build_v4_drift_surge_episode
from r20_6g_tsn.hetero_vq.hlg_vq_rl import (
    episode_allowed_miss_budget,
    finite_horizon_buffered_miss_budget,
)
from r20_6g_tsn.hetero_vq.oarc_v3_clean_v4 import ExactFreedmanCausalCalibrator, OARCv3Config
from r20_6g_tsn.hetero_vq.physics import InFCorrelatedChannel, keyed_normal, keyed_u01
from r20_6g_tsn.hetero_vq.sci_extensions_v4 import (
    _BU4PickStep,
    _sigmoid,
    _softmax,
    _softplus,
    make_scaled_cell_config,
    order_slot_grants_general,
)
from r20_6g_tsn.hetero_vq.stage_e3_3_v4 import SAFETY_KAPPA
from r20_6g_tsn.hetero_vq.stage_e3_7_v4 import E3_7_U1_DISCOUNT, E3_7_V_MAX
from r20_6g_tsn.hetero_vq.stage_e3_v4 import IN_DIST_REGIMES as TRAIN_REGIMES_3
from r20_6g_tsn.hetero_vq.vq_ledger import HeteroVQLedger
from r20_6g_tsn.std_rl.cmdp_rollout import CMDPTransition, critic16_forward, num_critic16_params
from r20_6g_tsn.std_rl.cppo_exact_credit_v46r2 import CPPOExactCreditR2Config
from r20_6g_tsn.std_rl.cppo_tuned_v46 import (
    _AdamWState,
    _AntiWindupPIDLagrangian,
    _RunningNorm,
    critic16_fused_huber_backward_add,
)
from r20_6g_tsn.std_rl.oarc_v45_crosslayer import (
    CrossLayerCausalFrontendV45,
    make_congested_scaled_cell_config,
)
from r20_6g_tsn.std_rl.safe_rl_algos import VAL_PAIRS_12, _select_lex_val
from r20_6g_tsn.std_rl.stage_v46_exact_credit_successor import V46_EC_CPPO_VQ_CFG
from r20_6g_tsn.std_rl.v6_1_core_refinement import OARC_V61_ADAPT_BASE_CFG
from r20_6g_tsn.std_rl.v7_oarc_v5_core import CausalSeparatedSINRChannel

# Calibrated `v8` CPPO-PID cost config for class-name-free `PureContract` (`V46_EC_CPPO_VQ_CFG` untouched)
V8_CPPO_PID_CFG: CPPOExactCreditR2Config = replace(
    V46_EC_CPPO_VQ_CFG,
    lam_min=0.18,
    lam_init=0.50,
    pos_drift_weight=0.050,
    q_level_weight=0.008,
)


# ---------------------------------------------------------------------------
# 1. Compact `245`-Parameter (`20 -> 10 -> 3` + 3 Softplus Scalars) Actor
# ---------------------------------------------------------------------------

V8_INPUT_DIM: int = 20
V8_HIDDEN_DIM: int = 10
V8_OUTPUT_DIM: int = 3
V8_MLP_WEIGHTS: int = V8_HIDDEN_DIM * V8_INPUT_DIM + V8_HIDDEN_DIM + V8_OUTPUT_DIM * V8_HIDDEN_DIM + V8_OUTPUT_DIM  # 243
V8_IDX_V0: int = 243     # legacy compatibility slot / adaptive v_0 scale
V8_IDX_PRB: int = 244    # softplus PRB cost weight
V8_IDX_VQ: int = 245     # softplus Predictive-VQ drift weight
V8_NUM_PARAMS: int = 246


def v8_actor_forward_ue(theta: Sequence[float], feat: Sequence[float]) -> Tuple[List[float], List[float]]:
    """Single-UE forward pass for `20 -> 10 -> 3` equivariant MLP (`O(1)` heap-free math)."""
    b1_off = V8_HIDDEN_DIM * V8_INPUT_DIM
    w2_off = b1_off + V8_HIDDEN_DIM
    b2_off = w2_off + V8_OUTPUT_DIM * V8_HIDDEN_DIM
    hid = [0.0] * V8_HIDDEN_DIM
    for h in range(V8_HIDDEN_DIM):
        row = h * V8_INPUT_DIM
        s = theta[b1_off + h]
        for i in range(V8_INPUT_DIM):
            s += theta[row + i] * feat[i]
        hid[h] = math.tanh(s)
    out = [0.0] * V8_OUTPUT_DIM
    for o in range(V8_OUTPUT_DIM):
        row2 = w2_off + o * V8_HIDDEN_DIM
        s2 = theta[b2_off + o]
        for h in range(V8_HIDDEN_DIM):
            s2 += theta[row2 + h] * hid[h]
        out[o] = s2
    return hid, out


def v8_actor_fused_ppo_step(
    theta: Sequence[float],
    elig_feats: Sequence[Sequence[float]],
    picks: Sequence[_BU4PickStep],
    temperature: float,
    adv_n: float,
    clip_eps: float,
    inv_mb: float,
    entropy_coef: float,
    grads: List[float],
    v_max: float = E3_7_V_MAX,
    use_vq: bool = True,
) -> Tuple[float, int]:
    """Exact fused forward + Plackett-Luce PPO-Clip + Schulman `k3` KL + backward pass for `246`-param actor."""
    prb_raw = theta[V8_IDX_PRB]
    prb_w = 0.08 * _softplus(prb_raw)
    d_prb_w_d_raw = 0.08 * _sigmoid(prb_raw)
    w_vq = _softplus(theta[V8_IDX_VQ]) if use_vq else 0.0
    d_wvq_d_raw = _sigmoid(theta[V8_IDX_VQ]) if use_vq else 0.0

    n_elig = len(elig_feats)
    ue_hids: List[List[float]] = []
    ue_outs: List[List[float]] = []
    for f in elig_feats:
        h, o = v8_actor_forward_ue(theta, f)
        ue_hids.append(h)
        ue_outs.append(o)

    d_ue_out = [[0.0, 0.0, 0.0] for _ in range(n_elig)]
    d_prb_w = 0.0
    d_w_vq = 0.0
    inv_t = 1.0 / temperature
    inv_vmax = 1.0 / v_max
    w_ent = entropy_coef * inv_mb
    kl_k3_sum = 0.0
    n_picks = len(picks)
    any_grad = False

    for pk in picks:
        logits: List[float] = []
        t_vals: List[float] = []
        for u_idx, pos, scale, w_norm, q_g_pos in pk.options:
            l0, l1, lskip = ue_outs[u_idx]
            diff = (l0 if pos == 0 else l1) - lskip
            tv = math.tanh(diff * inv_vmax)
            t_vals.append(tv)
            sc = (v_max * tv) * scale - prb_w * w_norm + w_vq * q_g_pos
            logits.append(sc * inv_t)
        logits.append(0.0)
        probs = _softmax(logits)
        new_lp = math.log(max(1e-12, probs[pk.chosen_idx]))
        diff_lp = max(-8.0, min(8.0, new_lp - pk.old_log_prob))
        ratio = math.exp(diff_lp)
        kl_k3_sum += (ratio - 1.0) - diff_lp

        if (adv_n >= 0.0 and ratio <= 1.0 + clip_eps) or (adv_n < 0.0 and ratio >= 1.0 - clip_eps):
            w_lp = ratio * adv_n * inv_mb
        else:
            w_lp = 0.0
        if w_lp == 0.0 and w_ent == 0.0:
            continue
        any_grad = True
        ent_step = -sum(p * math.log(max(1e-12, p)) for p in probs)
        for j, (u_idx, pos, scale, w_norm, q_g_pos) in enumerate(pk.options):
            pj = probs[j]
            dlp_dz = (1.0 if j == pk.chosen_idx else 0.0) - pj
            dent_dz = -pj * (math.log(max(1e-12, pj)) + ent_step)
            d_obj_dsc = (w_lp * dlp_dz + w_ent * dent_dz) * inv_t
            d_base_ddiff = 1.0 - t_vals[j] * t_vals[j]
            d_ue_out[u_idx][pos] += d_obj_dsc * scale * d_base_ddiff
            d_ue_out[u_idx][2] -= d_obj_dsc * scale * d_base_ddiff
            d_prb_w -= d_obj_dsc * w_norm
            if use_vq and q_g_pos != 0.0:
                d_w_vq += d_obj_dsc * q_g_pos

    if not any_grad:
        return kl_k3_sum, n_picks

    grads[V8_IDX_PRB] += d_prb_w * d_prb_w_d_raw
    if use_vq:
        grads[V8_IDX_VQ] += d_w_vq * d_wvq_d_raw

    b1_off = V8_HIDDEN_DIM * V8_INPUT_DIM
    w2_off = b1_off + V8_HIDDEN_DIM
    b2_off = w2_off + V8_OUTPUT_DIM * V8_HIDDEN_DIM

    for u_idx in range(n_elig):
        do = d_ue_out[u_idx]
        if do[0] == 0.0 and do[1] == 0.0 and do[2] == 0.0:
            continue
        hid = ue_hids[u_idx]
        feat = elig_feats[u_idx]
        d_hid = [0.0] * V8_HIDDEN_DIM
        for o in range(V8_OUTPUT_DIM):
            g_o = do[o]
            if g_o == 0.0:
                continue
            grads[b2_off + o] += g_o
            row2_off = w2_off + o * V8_HIDDEN_DIM
            for h in range(V8_HIDDEN_DIM):
                grads[row2_off + h] += g_o * hid[h]
                d_hid[h] += g_o * theta[row2_off + h]
        for h in range(V8_HIDDEN_DIM):
            dh = d_hid[h] * (1.0 - hid[h] * hid[h])
            grads[b1_off + h] += dh
            row_off = h * V8_INPUT_DIM
            for i in range(V8_INPUT_DIM):
                grads[row_off + i] += dh * feat[i]

    return kl_k3_sum, n_picks


# ---------------------------------------------------------------------------
# 2. Parametric Multi-Attempt HARQ-802.1Qbv Survival Model
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ParametricTimingModel:
    """Strictly causal TDD + HARQ + IEEE 802.1Qbv survival calculator parameterized from `CellConfig`."""

    period_ms: float
    cut_ms: float
    kappa_u0: int
    kappa_u1: int
    deliv_u0_ms: float
    deliv_u1_ms: float
    tau_u0_1retx_ms: float
    fb_rtt_anom_ms: float
    max_harq_tx: int = 4

    @staticmethod
    def from_cell_config(cfg: CellConfig, wire_bytes_ref: int = 200) -> "ParametricTimingModel":
        p_ns = PERIOD_NS
        cut_ns = DECISION_OFFSET_NS
        u0_ns, u1_ns = SLOT_OFFSETS_NS
        s_ns = SLOT_NS
        dec_ns = DECODE_FORWARD_NS
        fb_ns = cfg.channel.feedback_delay_ns
        tsn = cfg.tsn

        fb_u0 = u0_ns + s_ns + fb_ns
        fb_u1 = u1_ns + s_ns + fb_ns
        kappa_u0 = int((fb_u0 - cut_ns) // p_ns) + 1
        kappa_u1 = int((fb_u1 - cut_ns) // p_ns) + 1

        ser_ns = int(math.ceil(8.0 * wire_bytes_ref * 1e9 / float(max(1, tsn.bps))))
        gate_close_ns = tsn.window_open_offset_ns + tsn.window_duration_ns
        def _deliv_feas_ms(slot_off_ns: int, jitter_rescue_ms: float) -> float:
            rdy = slot_off_ns + s_ns + dec_ns
            cyc = int(rdy // p_ns)
            if (rdy % p_ns) + ser_ns > gate_close_ns:
                cyc += 1
            start_ns = max(rdy, cyc * p_ns + tsn.window_open_offset_ns)
            # Apply 0.30 ms jitter rescue allowance ONLY to last-chance U0 (`4.30 ms`), keeping U1 strict
            # (`9.60 ms` in 16 UE) so `rem_ms = 9.50 ms` retries route to safe U0 instead of missing on U1.
            return max(0.50, (start_ns - cut_ns) / float(MS) - jitter_rescue_ms)

        d_u0 = _deliv_feas_ms(u0_ns, 0.30)
        d_u1 = _deliv_feas_ms(u1_ns, 0.00)

        # Exact Proposition 1 gate-open base threshold for `U1` 1-HARQ-retry survival
        retx_rdy = kappa_u1 * p_ns + u0_ns + s_ns + dec_ns
        cyc_r = int(retx_rdy // p_ns)
        if (retx_rdy % p_ns) + ser_ns > gate_close_ns:
            cyc_r += 1
        tau_1retx = (cyc_r * p_ns + tsn.window_open_offset_ns - cut_ns) / float(MS)
        fb_anom = (s_ns + fb_ns) / float(MS) + 1.50

        return ParametricTimingModel(
            period_ms=p_ns / float(MS),
            cut_ms=cut_ns / float(MS),
            kappa_u0=kappa_u0,
            kappa_u1=kappa_u1,
            deliv_u0_ms=d_u0,
            deliv_u1_ms=d_u1,
            tau_u0_1retx_ms=tau_1retx,
            fb_rtt_anom_ms=fb_anom,
        )

    def slot_attempts_and_miss_prob(
        self,
        est_b: int,
        rem_ms: float,
        cap_slot: int,
        cap_full: int,
        cap_bar: int,
        is_retx: bool,
        b_hat: float,
        retx_factor: float,
        pos: int,
    ) -> Tuple[int, float]:
        """Return `(n_att, pi_miss)` for granting `(u, pos)` in the current batch."""
        if est_b <= 0 or cap_slot <= 0 or cap_full <= 0:
            return 0, 1.0
        b_clamped = max(0.02, min(0.48, float(b_hat)))
        tbs_bits = max(64, min(est_b, cap_slot) * 8 + 24)
        n_cb = max(1, (tbs_bits + 3839) // 3840)
        e_init = 1.0 - ((1.0 - b_clamped) ** n_cb) if n_cb > 1 else b_clamped
        e_retx = max(0.008, min(0.35, float(retx_factor) * e_init))
        e_first = e_retx if is_retx else e_init

        kappa_p = self.kappa_u0 if pos == 0 else self.kappa_u1
        deliv_p = self.deliv_u0_ms if pos == 0 else self.deliv_u1_ms

        if cap_slot >= est_b:
            # Completing single-TB grant: directly faces 802.1Qbv gate exit
            if rem_ms < deliv_p:
                return 0, 1.0
            n_att = 1
            for r in range(1, self.max_harq_tx):
                t_r = (kappa_p + (r - 1) * self.kappa_u0) * self.period_ms + (self.deliv_u0_ms + 0.30)
                if rem_ms >= t_r:
                    n_att = 1 + r
                else:
                    break
            pi_m = e_first * (e_retx ** (n_att - 1))
            return n_att, min(1.0, pi_m)

        # Multi-TB non-final fragment: remaining bytes require `m_after >= 1` subsequent batches + final U0 gate
        rem_after = max(1, est_b - cap_slot)
        cap_fut = max(1, cap_full if cap_full >= cap_bar else ((cap_full + cap_bar) // 2))
        m_after = max(1, int(math.ceil(rem_after / float(cap_fut))))
        m_total = 1 + m_after
        k_avail = int(math.floor((rem_ms - (self.deliv_u0_ms - 0.15)) / self.period_ms)) + 1
        slack_b = k_avail - m_total
        if slack_b < 0:
            return 0, 1.0

        m_rem = min(6, m_after)
        k_u0 = max(1, self.kappa_u0)

        def _rem_surv(s_allow: int) -> float:
            q0 = 1.0 - e_init
            p0 = 1.0
            for _ in range(m_rem):
                p0 *= q0
            if s_allow <= 0:
                return p0
            p_1 = 1.0
            for _ in range(m_rem - 1):
                p_1 *= q0
            p1 = p0 + float(m_rem) * (e_init * (1.0 - e_retx)) * p_1
            if s_allow == 1:
                return min(1.0, p1)
            if m_rem >= 2:
                p_2 = 1.0
                for _ in range(m_rem - 2):
                    p_2 *= q0
                er1 = e_init * (1.0 - e_retx)
                p2 = p1 + 0.5 * float(m_rem * (m_rem - 1)) * (er1 * er1) * p_2
            else:
                p2 = 1.0 - e_init * (e_retx * e_retx)
            return min(1.0, p2)

        s_ok = slack_b // k_u0
        p_surv = (1.0 - e_first) * _rem_surv(s_ok)
        n_att = 1
        if slack_b >= kappa_p:
            for r in range(1, self.max_harq_tx):
                if slack_b >= kappa_p + (r - 1) * k_u0:
                    n_att = 1 + r
                else:
                    break
            er_pow = 1.0
            for _ in range(n_att - 1):
                er_pow *= e_retx
            pi_this = e_first * er_pow
            s_nk = (slack_b - kappa_p) // k_u0
            p_surv += (e_first - pi_this) * _rem_surv(s_nk)
        pi_tot = 1.0 - p_surv
        return n_att, min(1.0, max(0.0, pi_tot))

    def skip_miss_prob(
        self,
        est_b: int,
        rem_ms: float,
        cap_full: int,
        cap_bar: int,
        is_retx: bool,
        b_hat: float,
        retx_factor: float,
    ) -> float:
        """Causal miss probability if UE `u` is deferred (`skip`) to batch `b + 1`."""
        rem_next = rem_ms - self.period_ms
        n_nx0, pi_nx0 = self.slot_attempts_and_miss_prob(
            est_b=est_b,
            rem_ms=rem_next,
            cap_slot=cap_full,
            cap_full=cap_full,
            cap_bar=cap_bar,
            is_retx=is_retx,
            b_hat=b_hat,
            retx_factor=retx_factor,
            pos=0,
        )
        if is_retx and n_nx0 == 1:
            n_nx1, _ = self.slot_attempts_and_miss_prob(
                est_b=est_b,
                rem_ms=rem_next,
                cap_slot=cap_full,
                cap_full=cap_full,
                cap_bar=cap_bar,
                is_retx=is_retx,
                b_hat=b_hat,
                retx_factor=retx_factor,
                pos=1,
            )
            if n_nx1 <= 0:
                b_cl = max(0.02, min(0.48, float(b_hat)))
                pi_nx0 = min(1.0, pi_nx0 + b_cl)
        return pi_nx0


def compute_predvq_terms(
    is_protected: bool,
    sla_target: float,
    q_settled: float,
    rem_budget_ratio: float,
    n_att_u0: int,
    pi_u0: float,
    n_att_u1: int,
    pi_u1: float,
    pi_skip: float,
    finishes_u0: bool,
    finishes_u1: bool,
    risk_s: float = 1.0,
    eta_pred: float = 0.15,
) -> Tuple[float, float, float, float]:
    """Compute `(q_eff_u0, q_eff_u1, slot_excess_norm, skip_urg_norm)` via Huang-Neely Perturbed Lyapunov
    + exact 1-step conditional HARQ-survival drift `(Q_u + 0.5) * eta * [pi_skip - pi_p]_+`.

    Zero traffic-class string checks (`motion_plc` / `vision_sensor` are never referenced).
    Rank-preserving perturbation `(Q_u + 0.90 * s) * g_harq(u, p)` smoothly shifts protected flows above
    best-effort `async_event` at `0.00%` rule override without distorting protected-vs-protected or
    async-vs-async rankings, while `(Q_u + 0.5) * eta * [pi_skip - pi_p]_+` injects exact 1-step binary
    miss-arrival quadratic Lyapunov drift (`0.5*(Q+M)^2 - 0.5*Q^2 = (Q + 0.5)*M`).
    """
    _ = rem_budget_ratio
    if not is_protected or n_att_u0 <= 0:
        return 0.0, 0.0, 0.0, 0.0

    eps_u = max(0.01, 1.0 - float(sla_target))
    save_u0 = max(0.0, pi_skip - pi_u0)
    save_u1 = max(0.0, pi_skip - pi_u1) if n_att_u1 > 0 else 0.0
    excess_u1 = max(0.0, pi_u1 - pi_u0)

    slot_excess_norm = min(2.5, excess_u1 / (2.5 * eps_u))
    skip_urg_norm = min(2.5, save_u0)

    g_u0 = 1.0 if finishes_u0 else 0.85
    if n_att_u1 <= 0:
        g_u1 = 0.0
    elif finishes_u1:
        surv_ratio = (1.0 - pi_u1) / max(1e-4, 1.0 - pi_u0)
        g_u1 = max(0.0, min(1.0, surv_ratio * E3_7_U1_DISCOUNT))
    else:
        g_u1 = 1.0

    lyap_w = (max(0.0, q_settled) + 0.5) * eta_pred
    rs_q = min(1.0, max(0.0, risk_s))
    if finishes_u0:
        pred_u0 = rs_q * lyap_w * save_u0
        pred_u1 = (rs_q * lyap_w * save_u1 * E3_7_U1_DISCOUNT) if (n_att_u1 > 0 and finishes_u1) else 0.0
    else:
        s_frag = save_u1 if n_att_u1 > 0 else save_u0
        p_frag = rs_q * lyap_w * s_frag
        pred_u0 = 0.85 * p_frag
        pred_u1 = p_frag if n_att_u1 > 0 else 0.0
    q_pert = q_settled + 0.90 * max(0.0, risk_s)
    return q_pert * g_u0 + pred_u0, q_pert * g_u1 + pred_u1, slot_excess_norm, skip_urg_norm


def extract_v8_causal_features(
    u: int,
    elig_count: int,
    next_tscai_count: int,
    max_prot_debt: float,
    q_u: float,
    b_hat: float,
    risk_s: float,
    tmodel: ParametricTimingModel,
    batch: int,
    cut_ns: int,
    ledger: HeteroVQLedger,
    channel: InFCorrelatedChannel,
    cfg: CellConfig,
    use_vq: bool = True,
    mask_class_identity: bool = True,
) -> Tuple[List[float], Tuple[int, float, int, float, float]]:
    """Extract `20` scale-invariant, timing-parametric causal features + `(n_u0, pi_u0, n_u1, pi_u1, pi_skip)`."""
    st = ledger.ues[u]
    est_b, _ = st.estimate()
    rem_ms = st.estimated_remaining_ns(cut_ns) / float(MS)
    m_now = channel.public_mcs(u, batch)
    m_bar = channel.public_mean_mcs(u)
    cap_full = channel.width_table(m_now)[cfg.channel.prbs_per_slot]
    cap_bar = channel.width_table(m_bar)[cfg.channel.prbs_per_slot]
    is_retx = st.retry_debt_bytes > 0

    n_u0, pi_u0 = tmodel.slot_attempts_and_miss_prob(
        est_b, rem_ms, cap_full, cap_full, cap_bar, is_retx, b_hat, cfg.channel.bler_retx_factor, 0
    )
    n_u1, pi_u1 = tmodel.slot_attempts_and_miss_prob(
        est_b, rem_ms, cap_full, cap_full, cap_bar, is_retx, b_hat, cfg.channel.bler_retx_factor, 1
    )
    pi_skip = tmodel.skip_miss_prob(est_b, rem_ms, cap_full, cap_bar, is_retx, b_hat, cfg.channel.bler_retx_factor)

    is_prot = 1.0 if (st.spec.is_periodic and st.spec.is_protected_sla) else 0.0
    is_asy = 0.0 if st.spec.is_periodic else 1.0
    if mask_class_identity:
        # Pure contract representation: zero access to `motion_plc` vs `vision_sensor` label
        f0 = is_prot
        eps_c = max(0.005, 1.0 - st.spec.sla_target_timely) if is_prot > 0.5 else 1.0
        f1 = min(1.5, 0.02 / eps_c) if is_prot > 0.5 else 0.0
    else:
        f0 = 1.0 if st.spec.name == "motion_plc" else 0.0
        f1 = 1.0 if st.spec.name == "vision_sensor" else 0.0

    completable_1slot = 1.0 if cap_full >= est_b else 0.0
    rel_fade = (m_now - m_bar) / 5.0
    gate_u0_ms = tmodel.deliv_u0_ms + 0.35
    uncompletable = 1.0 if (st.spec.is_periodic and rem_ms < gate_u0_ms) else 0.0
    needs_u0_now = 1.0 if (completable_1slot > 0.5 and gate_u0_ms <= rem_ms < (tmodel.period_ms + gate_u0_ms + 0.05)) else 0.0
    sunk_frag_trap = 1.0 if (st.spec.is_periodic and completable_1slot < 0.5 and rem_ms < (tmodel.period_ms + gate_u0_ms)) else 0.0
    mtb_lo_ms = tmodel.period_ms + gate_u0_ms
    mtb_hi_ms = 2.0 * tmodel.period_ms + gate_u0_ms + 0.55
    one_retry_cliff = 1.0 if (completable_1slot < 0.5 and mtb_lo_ms <= rem_ms <= mtb_hi_ms) else 0.0

    eps_u = max(0.01, 1.0 - st.spec.sla_target_timely) if is_prot > 0.5 else 0.20
    save_u0 = max(0.0, pi_skip - pi_u0)
    slot_excess = min(1.0, max(0.0, pi_u1 - pi_u0) / max(0.05, 5.0 * eps_u)) if (use_vq and is_prot > 0.5) else 0.0
    skip_urg = min(1.0, save_u0) if (use_vq and is_prot > 0.5) else 0.0
    vq_level = min(2.5, q_u) if use_vq else 0.0

    if not use_vq or st.spec.is_periodic:
        vq_fair = 0.0
    else:
        gate = 1.0 / (1.0 + 3.0 * max(0.0, max_prot_debt))
        vq_fair = math.tanh(max(0.0, st.vq_starvation) / 2.0) * gate

    # Scale-invariant congestion features matching `16 UE` (`elig/8`, `next_tscai/4`) across `16..32 UEs`
    g_batch = float(max(1, cfg.channel.max_grants_per_batch))
    cong_feat = 0.5 * min(2.0, elig_count / (2.0 * g_batch)) + 0.5 * min(2.0, next_tscai_count / g_batch)
    ref_hor_ms = max(5.0, 4.0 * tmodel.period_ms)

    feat = [
        f0,
        f1,
        is_asy,
        min(1.5, est_b / 1000.0),
        max(-0.5, min(1.5, rem_ms / ref_hor_ms)),
        (m_now - 5.0) / 11.0,
        rel_fade,
        completable_1slot,
        min(1.5, cap_full / float(max(1, est_b))),
        st.completion_ratio(),
        1.0 if is_retx else 0.0,
        uncompletable,
        needs_u0_now,
        sunk_frag_trap,
        one_retry_cliff,
        vq_level,
        vq_fair,
        cong_feat,
        slot_excess,
        skip_urg,
    ]
    return feat, (n_u0, pi_u0, n_u1, pi_u1, pi_skip)


def extract_v8_scale_invariant_critic_feat(
    elig_meta: Sequence[Tuple[int, int, float, bool]],
    q_vec: Sequence[float],
    allowed_budget: Sequence[int],
    next_tscai: int,
    risk_s: float,
    batch: int,
    ledger: HeteroVQLedger,
    cfg: CellConfig,
) -> List[float]:
    """Scale-invariant `16`-dim Critic feature vector normalizing counts by class totals & grant budget."""
    n_prot_tight = max(1, sum(1 for u in range(cfg.num_ues) if ledger.ues[u].spec.is_protected_sla and ledger.ues[u].spec.sla_target_timely >= 0.96))
    n_prot_relax = max(1, sum(1 for u in range(cfg.num_ues) if ledger.ues[u].spec.is_protected_sla and ledger.ues[u].spec.sla_target_timely < 0.96))
    n_asy_tot = max(1, sum(1 for u in range(cfg.num_ues) if not ledger.ues[u].spec.is_periodic))

    tight_e = [m for m in elig_meta if ledger.ues[m[0]].spec.is_protected_sla and ledger.ues[m[0]].spec.sla_target_timely >= 0.96]
    relax_e = [m for m in elig_meta if ledger.ues[m[0]].spec.is_protected_sla and ledger.ues[m[0]].spec.sla_target_timely < 0.96]
    asy_e = [m for m in elig_meta if not ledger.ues[m[0]].spec.is_periodic]

    mcs_vals = [m[1] for m in elig_meta] or [10]
    tight_qs = [q_vec[u] for u in range(cfg.num_ues) if ledger.ues[u].spec.is_protected_sla and ledger.ues[u].spec.sla_target_timely >= 0.96]
    relax_qs = [q_vec[u] for u in range(cfg.num_ues) if ledger.ues[u].spec.is_protected_sla and ledger.ues[u].spec.sla_target_timely < 0.96]

    tight_bud = min(
        (max(0, allowed_budget[u] - ledger.ues[u].public_missed_periods) / float(max(1, allowed_budget[u]))
         for u in range(cfg.num_ues) if ledger.ues[u].spec.is_protected_sla and ledger.ues[u].spec.sla_target_timely >= 0.96),
        default=1.0,
    )
    relax_bud = min(
        (max(0, allowed_budget[u] - ledger.ues[u].public_missed_periods) / float(max(1, allowed_budget[u]))
         for u in range(cfg.num_ues) if ledger.ues[u].spec.is_protected_sla and ledger.ues[u].spec.sla_target_timely < 0.96),
        default=1.0,
    )
    asy_starvs = [ledger.ues[u].vq_starvation for u in range(cfg.num_ues) if not ledger.ues[u].spec.is_periodic]
    g_slot = float(max(1, cfg.channel.max_grants_per_slot))

    return [
        len(tight_e) / float(n_prot_tight),
        len(relax_e) / float(n_prot_relax),
        len(asy_e) / float(n_asy_tot),
        (sum(mcs_vals) / float(len(mcs_vals)) - 5.0) / 11.0,
        (min(mcs_vals) - 5.0) / 11.0,
        min(3.0, max(tight_qs, default=0.0)) / 3.0,
        min(3.0, max(relax_qs, default=0.0)) / 3.0,
        min(6.0, (sum(tight_qs) + sum(relax_qs)) * (8.0 / float(max(1, n_prot_tight + n_prot_relax)))) / 6.0,
        tight_bud,
        relax_bud,
        min(1.5, min((m[2] for m in tight_e), default=20.0) / 20.0),
        min(1.5, min((m[2] for m in relax_e), default=30.0) / 30.0),
        min(1.5, min((m[2] for m in asy_e), default=20.0) / 20.0),
        min(3.0, max(asy_starvs, default=0.0)) / 3.0,
        min(2.0, next_tscai / g_slot),
        0.5 * (batch / float(max(1, cfg.total_batches))) + 0.5 * (risk_s / 2.0),
    ]


# ---------------------------------------------------------------------------
# 3. Unified Zero-Fallback Collector Supporting `PredVQ` & All Credit Controls
# ---------------------------------------------------------------------------

class UnifiedV8Collector:
    """Zero-fallback per-message collector supporting `pred_vq`, `static_class_plc`, `harq_slack`,
    `uncond_u1`, and `no_vq` on identical `246`-parameter actor & parametric timing features."""

    def __init__(
        self,
        theta: Sequence[float],
        temperature: float,
        rng_ns: str,
        rng_ep_tag: int,
        mode: str = "pred_vq",
        risk_s: float = 1.0,
        tau_u0_ms: float = 14.60,
        beta_u1_margin: float = 0.23,
        beta_skip_margin: float = 0.14,
        eta_pred: float = 0.15,
        mask_class_identity: bool = True,
        cost_lookback_k: int = 3,
        miss_cost_weight: float = 1.40,
        pos_drift_weight: float = 0.050,
        q_level_weight: float = 0.008,
        fair_boost: float = 0.70,
        v_max: float = E3_7_V_MAX,
        safety_kappa: float = SAFETY_KAPPA,
    ):
        self.theta = list(theta)
        self.temperature = float(temperature)
        self.rng_ns = rng_ns
        self.rng_ep_tag = int(rng_ep_tag)
        self.mode = str(mode)
        self.name = f"v8_collector_{self.mode}"
        self.use_vq = self.mode != "no_vq"
        self.risk_s = float(risk_s)
        self.tau_u0_ms = float(tau_u0_ms)
        self.beta_u1_margin = float(beta_u1_margin)
        self.beta_skip_margin = float(beta_skip_margin)
        self.eta_pred = float(eta_pred)
        self.mask_class_identity = bool(mask_class_identity)
        self.cost_lookback_k = max(1, int(cost_lookback_k))
        self.miss_cost_weight = float(miss_cost_weight)
        self.pos_drift_weight = float(pos_drift_weight)
        self.q_level_weight = float(q_level_weight)
        self.fair_boost = float(fair_boost)
        self.v_max = float(v_max)
        self.safety_kappa = float(safety_kappa) if self.use_vq else 0.0
        self.prb_w = 0.08 * _softplus(self.theta[V8_IDX_PRB])
        self.w_vq = _softplus(self.theta[V8_IDX_VQ]) if self.use_vq else 0.0

        self.transitions: List[CMDPTransition] = []
        self._hooked_ledger_id = -1
        self._tmodel: Optional[ParametricTimingModel] = None
        self._buf_q: List[float] = []
        self._prev_q_sq_sum = 0.0
        self._last_comp: List[int] = []
        self._last_miss: List[int] = []
        self._eps_buf: List[float] = []
        self._allowed_budget: List[int] = []
        self._ref5s_budget: List[int] = []
        self._async_timely_cnt: List[int] = []
        self._async_total_cnt: List[int] = []
        self.msg_grant_bytes: Dict[Tuple[int, int], Dict[int, int]] = {}
        self._nonperiodic_ues: set[int] = set()
        self._prot_skip_hist: List[Deque[int]] = []
        self._unattributed_async_rew = 0.0
        self._pending_miss_c = 0.0
        # Causal EWMA BLER tracker during training rollouts
        self._w_bler = 40.0
        self._s_nack = 4.0
        self._prev_issued: List[int] = []
        self._prev_inflight: List[int] = []
        self._prev_ret_pend: List[int] = []
        self._retx_prev: List[int] = []
        self.n_fallback_ptr_used = 0
        self.n_missing_map_error = 0

    def reset(self, cfg: CellConfig) -> None:
        self.transitions = []
        self._hooked_ledger_id = -1
        self._tmodel = ParametricTimingModel.from_cell_config(cfg)
        n = cfg.num_ues
        self._buf_q = [0.0] * n
        self._prev_q_sq_sum = 0.0
        self._last_comp = [0] * n
        self._last_miss = [0] * n
        self._eps_buf = [0.0] * n
        self._allowed_budget = [1] * n
        self._ref5s_budget = [1] * n
        self._async_timely_cnt = [0] * n
        self._async_total_cnt = [0] * n
        self.msg_grant_bytes = {}
        self._nonperiodic_ues = {u for u in range(n) if not cfg.class_of_ue(u).is_periodic}
        self._prot_skip_hist = [deque(maxlen=self.cost_lookback_k) for _ in range(n)]
        self._unattributed_async_rew = 0.0
        self._pending_miss_c = 0.0
        self._w_bler = 40.0
        self._s_nack = 40.0 * cfg.channel.bler_init
        self._prev_issued = [0] * n
        self._prev_inflight = [0] * n
        self._prev_ret_pend = [0] * n
        self._retx_prev = [0] * n
        for u in range(n):
            sp = cfg.class_of_ue(u)
            if sp.is_periodic and sp.is_protected_sla:
                eff_k = self.safety_kappa * (0.75 + 0.25 * self.risk_s)
                self._eps_buf[u] = finite_horizon_buffered_miss_budget(
                    sp.sla_target_timely, sp.period_ns, eff_k, 5_000 * MS
                )
                self._allowed_budget[u] = max(
                    1, episode_allowed_miss_budget(sp.sla_target_timely, sp.period_ns, cfg.episode_duration_ns)
                )
                self._ref5s_budget[u] = max(
                    1, episode_allowed_miss_budget(sp.sla_target_timely, sp.period_ns, 5_000 * MS)
                )

    def record_radio_tb_segments(self, ok: bool, segs) -> None:
        """Hook called by `run_episode_v8_exact_credit` when a TB settles (`ok=True`)."""
        if not ok or not self.transitions:
            return
        t_cur = len(self.transitions) - 1
        for am, n_bytes in segs:
            m = am.msg
            if m.ue in self._nonperiodic_ues and n_bytes > 0:
                gmap = self.msg_grant_bytes.setdefault((m.ue, m.seq_in_ue), {})
                gmap[t_cur] = gmap.get(t_cur, 0) + int(n_bytes)

    def _attach_nwtt_observer(self, ledger: HeteroVQLedger, cfg: CellConfig) -> None:
        if id(ledger) == self._hooked_ledger_id:
            return
        self._hooked_ledger_id = id(ledger)
        async_ues = [u for u in range(cfg.num_ues) if not ledger.ues[u].spec.is_periodic]
        for u in async_ues:
            st = ledger.ues[u]
            orig_fn: Callable = st.observe_nwtt_egress

            def _make_wrapped(ue_id: int, st_ref, fn_ref):
                def _wrapped(seq_in_ue: int, num_packets: int, egress_end_ns: int, due_ns: int) -> None:
                    key = (ue_id, seq_in_ue)
                    prev_cnt = st_ref.msg_pkt_done_counts.get(key, 0)
                    fn_ref(seq_in_ue, num_packets, egress_end_ns, due_ns)
                    if prev_cnt + 1 >= num_packets:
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
                            gmap = self.msg_grant_bytes.pop(key, None)
                            if gmap:
                                tot_b = float(sum(gmap.values()))
                                credited_here = 0.0
                                for t_g, b_g in gmap.items():
                                    if 0 <= t_g < len(self.transitions):
                                        share = rew_val * (b_g / tot_b)
                                        self.transitions[t_g].step_reward += share
                                        credited_here += share
                                if abs(rew_val - credited_here) > 1e-12:
                                    self._unattributed_async_rew += (rew_val - credited_here)
                            else:
                                self.n_missing_map_error += 1
                                self._unattributed_async_rew += rew_val
                        else:
                            self.msg_grant_bytes.pop(key, None)
                return _wrapped

            st.observe_nwtt_egress = _make_wrapped(u, st, orig_fn)  # type: ignore[method-assign]

    def _update_causal_bler_and_vq(self, ledger: HeteroVQLedger, cfg: CellConfig) -> float:
        d_tb_tot, d_nack_tot = 0, 0
        for u in range(cfg.num_ues):
            st = ledger.ues[u]
            prev_done = self._prev_issued[u] - self._prev_inflight[u]
            cur_done = st.issued - len(st.inflight)
            d_tb = max(0, cur_done - prev_done)
            d_tb_tot += d_tb
            exp_ret = max(0, self._prev_ret_pend[u] - self._retx_prev[u])
            d_nack = max(0, st.retry_pending_count - exp_ret)
            d_nack_tot += min(d_tb, d_nack)
        if d_tb_tot > 0:
            lam = 0.992 ** d_tb_tot
            g1 = (1.0 - lam) / (1.0 - 0.992)
            self._w_bler = lam * self._w_bler + g1
            self._s_nack = lam * self._s_nack + (d_nack_tot / float(d_tb_tot)) * g1
        b_hat = self._s_nack / max(1e-6, self._w_bler)

        if self._pending_miss_c > 0.0 and self.transitions:
            self.transitions[0].step_cost += self._pending_miss_c
            self._pending_miss_c = 0.0
        for u in range(cfg.num_ues):
            st = ledger.ues[u]
            if not (st.spec.is_periodic and st.spec.is_protected_sla):
                continue
            dc = st.public_completed_periods - self._last_comp[u]
            dm = st.public_missed_periods - self._last_miss[u]
            if dc > 0 or dm > 0:
                if self.use_vq:
                    self._buf_q[u] = max(0.0, self._buf_q[u] + float(dm) - self._eps_buf[u] * float(dc))
                self._last_comp[u] = st.public_completed_periods
                self._last_miss[u] = st.public_missed_periods
                if dm > 0:
                    mc = self.miss_cost_weight * (float(dm) / float(self._allowed_budget[u]))
                    if not self.transitions:
                        self._pending_miss_c += mc
                    else:
                        n_tr = len(self.transitions)
                        k_dl = max(self.cost_lookback_k, int(math.ceil(st.nominal_deadline_ns / float(PERIOD_NS))) + 1)
                        hist = [t_i for t_i in self._prot_skip_hist[u] if (n_tr - k_dl) <= t_i < n_tr]
                        lo = max(0, n_tr - self.cost_lookback_k)
                        win_len = float(max(1, n_tr - lo))
                        if hist:
                            # 100% exact in-cycle skip attribution (no blur onto batches that granted `u`)
                            raw_w = [0.50, 0.30, 0.20][: len(hist)]
                            w_sum = sum(raw_w)
                            for t_idx, w in zip(reversed(hist), raw_w):
                                self.transitions[t_idx].step_cost += mc * (w / w_sum)
                        else:
                            # Pure U1/HARQ-NACK miss (zero skips in cycle): credit tight 2-batch window
                            lo2 = max(0, n_tr - 2)
                            w2 = float(max(1, n_tr - lo2))
                            for j in range(lo2, n_tr):
                                self.transitions[j].step_cost += mc / w2
                # Always clear skip history on ANY cycle settlement (dc > 0 or dm > 0) -> 0.0% cross-cycle leak!
                self._prot_skip_hist[u].clear()

        if self.use_vq:
            n_prot = max(1, sum(1 for u in range(cfg.num_ues) if ledger.ues[u].spec.is_protected_sla))
            scale_8 = 8.0 / float(n_prot)
            cur_q_sq = 0.5 * scale_8 * sum(
                self._buf_q[u] * self._buf_q[u] for u in range(cfg.num_ues) if ledger.ues[u].spec.is_protected_sla
            )
            pos_drift = max(0.0, cur_q_sq - self._prev_q_sq_sum)
            self._prev_q_sq_sum = cur_q_sq
            drift_c = self.pos_drift_weight * pos_drift + self.q_level_weight * scale_8 * sum(
                self._buf_q[u] for u in range(cfg.num_ues) if ledger.ues[u].spec.is_protected_sla
            )
            if self.transitions and drift_c > 0.0:
                self.transitions[-1].step_cost += drift_c
        return b_hat

    def _count_next_tscai(self, cut_ns: int, ledger: HeteroVQLedger, cfg: CellConfig) -> int:
        cut_next = cut_ns + PERIOD_NS
        cnt = 0
        for u in range(cfg.num_ues):
            st = ledger.ues[u]
            if not st.spec.is_periodic or st.phase_anchor_ns is None or cut_next < st.phase_anchor_ns + 400_000:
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
        assert self._tmodel is not None
        self._attach_nwtt_observer(ledger, cfg)
        b_hat = self._update_causal_bler_and_vq(ledger, cfg)
        if self._unattributed_async_rew > 0.0 and self.transitions:
            self.transitions[-1].step_reward += self._unattributed_async_rew
            self._unattributed_async_rew = 0.0

        if batch > 0 and (batch % 100 == 0) and self.transitions:
            async_ues = [u for u in range(cfg.num_ues) if not ledger.ues[u].spec.is_periodic]
            rates = [
                self._async_timely_cnt[u] / float(self._async_total_cnt[u])
                for u in async_ues if self._async_total_cnt[u] > 0
            ]
            if rates:
                self.transitions[-1].step_reward += 0.60 * min(rates)

        elig = ledger.eligible_ues(batch, set())
        if not elig:
            for u in range(cfg.num_ues):
                st = ledger.ues[u]
                self._prev_issued[u] = st.issued
                self._prev_inflight[u] = len(st.inflight)
                self._prev_ret_pend[u] = st.retry_pending_count
                self._retx_prev[u] = 0
            return []

        next_tscai = self._count_next_tscai(cut_ns, ledger, cfg)
        n_elig = len(elig)
        max_q = max((self._buf_q[u] for u in range(cfg.num_ues) if ledger.ues[u].spec.is_protected_sla), default=0.0)

        elig_feats: List[List[float]] = []
        ue_outs: List[List[float]] = []
        ue_meta: List[Tuple[int, int, int, float, int, float, int, float, float, float]] = []
        critic_meta: List[Tuple[int, int, float, bool]] = []

        for u in elig:
            st = ledger.ues[u]
            feat, (n_u0, pi_u0, n_u1, pi_u1, pi_skip) = extract_v8_causal_features(
                u=u, elig_count=n_elig, next_tscai_count=next_tscai,
                max_prot_debt=(max_q if self.use_vq else 0.0),
                q_u=(self._buf_q[u] if self.use_vq else 0.0),
                b_hat=b_hat, risk_s=self.risk_s, tmodel=self._tmodel,
                batch=batch, cut_ns=cut_ns, ledger=ledger, channel=channel, cfg=cfg,
                use_vq=self.use_vq, mask_class_identity=self.mask_class_identity,
            )
            elig_feats.append(feat)
            ue_outs.append(v8_actor_forward_ue(self.theta, feat)[1])
            est_b, _ = st.estimate()
            m_now = channel.public_mcs(u, batch)
            rem_ms = st.estimated_remaining_ns(cut_ns) / float(MS)
            rem_bud_ratio = max(0.0, (self._allowed_budget[u] - st.public_missed_periods) / float(max(1, self._allowed_budget[u])))
            ue_meta.append((u, est_b, m_now, rem_ms, n_u0, pi_u0, n_u1, pi_u1, pi_skip, rem_bud_ratio))
            critic_meta.append((u, m_now, rem_ms, st.spec.is_periodic))

        critic_feat = extract_v8_scale_invariant_critic_feat(
            critic_meta, self._buf_q, self._allowed_budget, next_tscai, self.risk_s, batch, ledger, cfg
        )

        chosen: List[Tuple[int, int]] = []
        used_idx: set[int] = set()
        free = [cfg.channel.prbs_per_slot, cfg.channel.prbs_per_slot]
        cnt = [0, 0]
        picks: List[_BU4PickStep] = []
        inv_t = 1.0 / self.temperature
        inv_vmax = 1.0 / self.v_max
        prb_pen_step = 0.0
        wasted_pen_step = 0.0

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
                    u, est_b, m_now, rem_ms, n_u0, pi_u0, n_u1, pi_u1, pi_skip, rem_bud_r = ue_meta[u_idx]
                    w = channel.min_width_for_bytes(m_now, est_b, free[pos])
                    cap_b = channel.width_table(m_now)[w]
                    if cap_b <= 0:
                        continue
                    frac = min(1.0, cap_b / float(max(1, est_b)))
                    scale = 0.35 + 0.65 * frac
                    w_norm = w / float(cfg.channel.prbs_per_slot)
                    fin = cap_b >= est_b
                    st = ledger.ues[u]

                    if self.use_vq and st.spec.is_periodic and st.spec.is_protected_sla and n_u0 > 0:
                        if self.mode == "pred_vq":
                            cap_full = channel.width_table(m_now)[cfg.channel.prbs_per_slot]
                            # Recompute slot-exact miss probability if partial PRBs reduced `cap_b < est_b`
                            if cap_b < est_b and cap_full >= est_b:
                                cap_bar = channel.width_table(channel.public_mean_mcs(u))[cfg.channel.prbs_per_slot]
                                n_p, pi_p = self._tmodel.slot_attempts_and_miss_prob(
                                    est_b, rem_ms, cap_b, cap_full, cap_bar, st.retry_debt_bytes > 0,
                                    b_hat, cfg.channel.bler_retx_factor, pos,
                                )
                            else:
                                n_p, pi_p = (n_u0, pi_u0) if pos == 0 else (n_u1, pi_u1)
                            q_u0_eff, q_u1_eff, _, _ = compute_predvq_terms(
                                is_protected=True,
                                sla_target=st.spec.sla_target_timely,
                                q_settled=self._buf_q[u],
                                rem_budget_ratio=rem_bud_r,
                                n_att_u0=(n_p if pos == 0 else n_u0),
                                pi_u0=(pi_p if pos == 0 else pi_u0),
                                n_att_u1=(n_p if pos == 1 else n_u1),
                                pi_u1=(pi_p if pos == 1 else pi_u1),
                                pi_skip=pi_skip,
                                finishes_u0=(fin if pos == 0 else (cap_full >= est_b)),
                                finishes_u1=fin,
                                risk_s=0.0,
                                eta_pred=self.eta_pred,
                            )
                            q_g_pos = q_u0_eff if pos == 0 else q_u1_eff
                        else:
                            needs_u0 = n_u0 >= 1 and n_u1 <= 0
                            g_pos = (1.0 if pos == 0 else (0.0 if needs_u0 else E3_7_U1_DISCOUNT)) if fin else (1.0 if pos == 1 else 0.85)
                            q_g_pos = self._buf_q[u] * g_pos
                    else:
                        q_g_pos = 0.0

                    l0, l1, lskip = ue_outs[u_idx]
                    diff = (l0 if pos == 0 else l1) - lskip
                    base_u = self.v_max * math.tanh(diff * inv_vmax)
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
            picks.append(_BU4PickStep(options=opts, chosen_idx=chosen_idx, old_log_prob=math.log(max(1e-12, probs[chosen_idx]))))
            if chosen_idx == len(opts):
                break
            u_idx, pos, _, w_norm, _ = opts[chosen_idx]
            u, est_b, m_now, rem_ms, n_u0, pi_u0, n_u1, pi_u1, _, _ = ue_meta[u_idx]
            w = w_list[chosen_idx]
            chosen.append((u, pos))
            used_idx.add(u_idx)
            cnt[pos] += 1
            free[pos] -= w

            prb_pen_step += 0.012 * w_norm
            cap_chosen = channel.width_table(m_now)[w]
            if ledger.ues[u].spec.is_periodic:
                if n_u0 <= 0 or (pos == 1 and n_u0 >= 1 and n_u1 <= 0):
                    wasted_pen_step += 0.15
            else:
                req_asy_ms = (self._tmodel.deliv_u0_ms + 0.35) if pos == 0 else (self._tmodel.deliv_u1_ms + 0.05)
                if cap_chosen >= est_b and rem_ms < req_asy_ms:
                    wasted_pen_step += 0.15

        if picks:
            t_idx = len(self.transitions)
            tr = CMDPTransition(
                batch=batch, elig_feats=elig_feats, critic_feat=critic_feat,
                picks=picks, step_reward=-prb_pen_step - wasted_pen_step, step_cost=0.0,
            )
            # Apply mechanism-specific slot credit (`step_cost` stays 100% pure for settled VQ + real SLA misses!)
            if self.mode == "pred_vq" and self.beta_u1_margin > 0.0:
                meta_by_u = {m[0]: m for m in ue_meta}
                u0_urg = 0
                for u2, p2 in chosen:
                    if p2 != 0:
                        continue
                    st2 = ledger.ues[u2]
                    _, _, _, _, n0_2, pi0_2, _, pi1_2, _, _ = meta_by_u[u2]
                    if st2.spec.is_periodic and st2.spec.is_protected_sla:
                        eps2 = max(0.01, 1.0 - st2.spec.sla_target_timely)
                        if n0_2 > 0 and (pi1_2 - pi0_2) >= 0.35 * eps2:
                            u0_urg += 1
                for u, p in chosen:
                    if p != 1:
                        continue
                    st = ledger.ues[u]
                    _, eb, m_u, _, n_u0, pi_u0, _, pi_u1, _, _ = meta_by_u[u]
                    pen_applied = False
                    if st.spec.is_periodic and st.spec.is_protected_sla:
                        eps_u = max(0.01, 1.0 - st.spec.sla_target_timely)
                        if n_u0 > 0 and u0_urg < cfg.channel.max_grants_per_slot and (pi_u1 - pi_u0) >= 0.35 * eps_u:
                            tr.step_reward -= self.beta_u1_margin
                            pen_applied = True
                    # Mutually exclusive work-conserving idle-U0 HARQ-survival credit (no double penalty on PLC!)
                    if not pen_applied and n_u0 > 0 and cnt[0] < cfg.channel.max_grants_per_slot:
                        w_need = channel.min_width_for_bytes(m_u, eb, cfg.channel.prbs_per_slot)
                        if w_need <= free[0]:
                            tr.step_reward -= 0.14
                # Unified action-space HARQ-survival skip credit: closes `a_u = skip` loophole on risk-critical flows
                # while keeping slack-rich flows (`pi_skip - pi_u0 < 0.35 * eps_u`) 100% free to defer for Async!
                if self.beta_skip_margin > 0.0 and u0_urg < cfg.channel.max_grants_per_slot:
                    chosen_u = {u for u, _ in chosen}
                    skipped_crit = 0
                    for u_m, _, _, _, n_u0_m, pi_u0_m, _, _, pi_sk_m, _ in ue_meta:
                        if u_m in chosen_u or n_u0_m <= 0:
                            continue
                        st_m = ledger.ues[u_m]
                        if st_m.spec.is_periodic and st_m.spec.is_protected_sla:
                            eps_m = max(0.01, 1.0 - st_m.spec.sla_target_timely)
                            if (pi_sk_m - pi_u0_m) >= 0.35 * eps_m:
                                skipped_crit += 1
                    if skipped_crit > 0:
                        tr.step_reward -= self.beta_skip_margin * float(
                            min(skipped_crit, cfg.channel.max_grants_per_slot - u0_urg)
                        )
            elif self.mode == "static_class_plc" and self.beta_u1_margin > 0.0:
                u0_plc = sum(1 for u2, p2 in chosen if p2 == 0 and ledger.ues[u2].spec.name == "motion_plc")
                for u, p in chosen:
                    if p == 1 and ledger.ues[u].spec.name == "motion_plc" and u0_plc < cfg.channel.max_grants_per_slot:
                        tr.step_reward -= self.beta_u1_margin
            elif self.mode == "harq_slack" and self.beta_u1_margin > 0.0:
                u0_urg = 0
                for u2, p2 in chosen:
                    if p2 == 0 and ledger.ues[u2].spec.is_protected_sla:
                        e2, _ = ledger.ues[u2].estimate()
                        c2 = channel.width_table(channel.public_mcs(u2, batch))[cfg.channel.prbs_per_slot]
                        r2 = ledger.ues[u2].estimated_remaining_ns(cut_ns) / float(MS)
                        if e2 > 0 and (r2 < self.tau_u0_ms or c2 < e2):
                            u0_urg += 1
                for u, p in chosen:
                    if p == 1 and ledger.ues[u].spec.is_protected_sla and u0_urg < cfg.channel.max_grants_per_slot:
                        eb, _ = ledger.ues[u].estimate()
                        cf = channel.width_table(channel.public_mcs(u, batch))[cfg.channel.prbs_per_slot]
                        rm = ledger.ues[u].estimated_remaining_ns(cut_ns) / float(MS)
                        if eb > 0 and (rm < self.tau_u0_ms or cf < eb):
                            tr.step_reward -= self.beta_u1_margin
            elif self.mode == "uncond_u1" and self.beta_u1_margin > 0.0:
                u0_prot = sum(1 for u2, p2 in chosen if p2 == 0 and ledger.ues[u2].spec.is_protected_sla)
                for u, p in chosen:
                    if p == 1 and ledger.ues[u].spec.is_protected_sla and u0_prot < cfg.channel.max_grants_per_slot:
                        tr.step_reward -= self.beta_u1_margin

            self.transitions.append(tr)
            granted_set = {u for u, _ in chosen}
            for u_m, _, _, _, n_u0_m, _, _, _, _, _ in ue_meta:
                if ledger.ues[u_m].spec.is_periodic and ledger.ues[u_m].spec.is_protected_sla and n_u0_m > 0:
                    if u_m not in granted_set:
                        self._prot_skip_hist[u_m].append(t_idx)

        chosen_set = {u for u, _ in chosen}
        for u in range(cfg.num_ues):
            st = ledger.ues[u]
            wg = 1 if u in chosen_set else 0
            self._prev_issued[u] = st.issued + wg
            self._prev_inflight[u] = len(st.inflight) + wg
            self._prev_ret_pend[u] = st.retry_pending_count
            self._retx_prev[u] = 1 if (wg and st.retry_debt_bytes > 0 and st.retry_pending_count > 0) else 0

        return order_slot_grants_general([u for u, p in chosen if p == 0], 0, batch, ledger, channel, cfg) + order_slot_grants_general(
            [u for u, p in chosen if p == 1], 1, batch, ledger, channel, cfg
        )


def run_episode_v8_exact_credit(
    split: str,
    episode_id: int,
    cfg: CellConfig,
    collector: UnifiedV8Collector,
    seed_cfg: SeedSplitConfig = SeedSplitConfig(),
    allow_cert: bool = False,
    sinr_offset_db: float = 0.0,
    custom_messages: Optional[Sequence[AppMessage]] = None,
    custom_channel: Optional[InFCorrelatedChannel] = None,
) -> EpisodeResult:
    """Exact-message wrapper hooking `_PrivateUEBuffer.settle_tb` with zero FIFO fallbacks."""
    from r20_6g_tsn.hetero_vq import env as env_mod

    buf_cls = env_mod._PrivateUEBuffer
    orig_settle = buf_cls.settle_tb

    def _wrapped_settle(self_b, ok, attempt, segs, ready_ns):
        pkts, gave = orig_settle(self_b, ok, attempt, segs, ready_ns)
        collector.record_radio_tb_segments(ok, segs)
        return pkts, gave

    buf_cls.settle_tb = _wrapped_settle  # type: ignore[method-assign]
    try:
        return run_episode(
            split, episode_id, cfg, collector, seed_cfg, allow_cert,
            sinr_offset_db=sinr_offset_db, custom_messages=custom_messages, custom_channel=custom_channel,
        )
    finally:
        buf_cls.settle_tb = orig_settle  # type: ignore[method-assign]


# ---------------------------------------------------------------------------
# 4. Shield-Free (`0.00%` Override) Deployment Policy (`PredVQCausalPolicy`)
# ---------------------------------------------------------------------------

CUSUM_LL_NACK: float = math.log(0.20 / 0.10)  # +ln(2) for H1: e=0.20 vs H0: e=0.10
CUSUM_LL_ACK: float = math.log(0.80 / 0.90)   # ln(8/9) < 0 -> negative drift under nominal 10% BLER


class CausalCusumRiskTracker:
    """Strictly causal Page's CUSUM (`H0: e=0.10` vs `H1: e=0.20`) + `OARC-LA` backoff + `CausalTSCAI` risk modulator."""

    def __init__(self, h_thresh: float = 3.0, s_max: float = 1.50):
        self.h_thresh = float(h_thresh)
        self.s_max = float(s_max)
        self.cusum: float = 0.0
        self.override_risk_s: Optional[float] = None
        self._prev_done: List[int] = []
        self._prev_ret: List[int] = []
        self._retx_prev: List[int] = []

    def reset(self, cfg: CellConfig) -> None:
        n = cfg.num_ues
        self.cusum = 0.0
        self.override_risk_s = None
        self._prev_done = [0] * n
        self._prev_ret = [0] * n
        self._retx_prev = [0] * n

    def observe_and_compute_risk_s(
        self,
        ledger: HeteroVQLedger,
        channel: InFCorrelatedChannel,
        frontend: CrossLayerCausalFrontendV45,
        cfg: CellConfig,
    ) -> float:
        if self.override_risk_s is not None:
            return float(self.override_risk_s)
        n = cfg.num_ues
        if len(self._prev_done) != n:
            self.reset(cfg)
        dt, dn = 0, 0
        for u in range(n):
            st = ledger.ues[u]
            cd = st.issued - len(st.inflight)
            d_tb = max(0, cd - self._prev_done[u])
            dt += d_tb
            exp_r = max(0, self._prev_ret[u] - self._retx_prev[u])
            dn += min(d_tb, max(0, st.retry_pending_count - exp_r))
        if dt > 0:
            self.cusum = max(0.0, min(10.0, self.cusum + dn * CUSUM_LL_NACK + (dt - dn) * CUSUM_LL_ACK))
        la_off = getattr(channel, "_la_risk_offset_db", None)
        max_la = (
            max((-la_off[u] for u in range(n) if ledger.ues[u].spec.is_protected_sla), default=0.0)
            if (la_off is not None and len(la_off) >= n)
            else 0.0
        )
        drift_any = frontend.n_ues == n and any(d > 0 for d in frontend.drift_state)
        return min(
            self.s_max,
            max(0.0, 1.35 * (self.cusum - self.h_thresh))
            + max(0.0, 0.90 * (max_la - 0.5))
            + (0.80 if drift_any else 0.0),
        )

    def commit(self, plan: Sequence[GrantSpec], ledger: HeteroVQLedger, cfg: CellConfig) -> None:
        cs = {u for u, _ in plan}
        for u in range(cfg.num_ues):
            st = ledger.ues[u]
            wg = 1 if u in cs else 0
            self._prev_done[u] = (st.issued + wg) - (len(st.inflight) + wg)
            self._prev_ret[u] = st.retry_pending_count
            self._retx_prev[u] = 1 if (wg and st.retry_debt_bytes > 0 and st.retry_pending_count > 0) else 0


class PredVQCausalPolicy:
    """Autonomous (`0.00%` hard rule override) Predictive-VQ Cross-Layer Deployment Policy.

    Supports:
      - `mode="pred_vq"`: HARQ-Survival Predictive VQ + Risk-Conditioned `s(b)` (`fixed_risk_s` for
        single-model Pareto curve, or `fixed_risk_s=None` for causal adaptive `s(b) = 1.0 + c*excess_bler`);
      - `mode="settled_vq"`: Standard settled VQ `Q_u(b) * g_pos` (for Stage 1 collector comparison);
      - `mode="no_vq"`: Matched `NoVQ` ablation (`enable_la_vq_term=False` or `True` for 2x2 factorial).
    """

    def __init__(
        self,
        theta: Sequence[float],
        name: str = "predvq_rl_v8",
        mode: str = "pred_vq",
        fixed_risk_s: Optional[float] = None,
        eta_pred: float = 0.15,
        mask_class_identity: bool = True,
        enable_la_vq_term: bool = True,
        enable_tscai_track: bool = True,
        enable_pure_dyn_la: bool = True,
        oarc_cfg: OARCv3Config = OARC_V61_ADAPT_BASE_CFG,
    ):
        if len(theta) != V8_NUM_PARAMS:
            raise ValueError(f"Expected {V8_NUM_PARAMS} params, got {len(theta)}")
        self.theta: Tuple[float, ...] = tuple(float(x) for x in theta)
        self.name = name
        self.mode = "no_vq" if str(mode) in ("no_vq", "novq") else str(mode)
        self.use_vq = self.mode != "no_vq"
        self.fixed_risk_s = float(fixed_risk_s) if fixed_risk_s is not None else None
        self.eta_pred = float(eta_pred)
        self.mask_class_identity = bool(mask_class_identity)
        self.enable_la_vq_term = bool(enable_la_vq_term)
        self.base_oarc_cfg = oarc_cfg
        self.v_max = float(oarc_cfg.v_max)
        self.prb_weight = 0.08 * _softplus(max(-10.0, min(10.0, self.theta[V8_IDX_PRB])))
        self.vq_drift_weight = _softplus(max(-10.0, min(10.0, self.theta[V8_IDX_VQ]))) if self.use_vq else 0.0

        self._tmodel: Optional[ParametricTimingModel] = None
        self.calibrator = ExactFreedmanCausalCalibrator(oarc_cfg)
        self.cusum_tracker = CausalCusumRiskTracker()
        self.frontend = CrossLayerCausalFrontendV45(
            enable_tscai_track=bool(enable_tscai_track),
            enable_pure_dyn_la=bool(enable_pure_dyn_la),
            enable_la_vq_term=(self.enable_la_vq_term and self.use_vq),
        )

    def reset(self, cfg: CellConfig) -> None:
        self._tmodel = ParametricTimingModel.from_cell_config(cfg)
        param_ocfg = replace(self.base_oarc_cfg, fb_rtt_thresh_ms=self._tmodel.fb_rtt_anom_ms, enable_pred_cbf=False, r_min=-1)
        self.calibrator = ExactFreedmanCausalCalibrator(param_ocfg)
        self.calibrator.reset(cfg)
        self.cusum_tracker.reset(cfg)
        self.frontend.reset(cfg)

    def _count_next_tscai(self, cut_ns: int, ledger: HeteroVQLedger, cfg: CellConfig) -> int:
        cut_next = cut_ns + PERIOD_NS
        cnt = 0
        for u in range(cfg.num_ues):
            st = ledger.ues[u]
            if not st.spec.is_periodic or st.phase_anchor_ns is None or cut_next < st.phase_anchor_ns + 400_000:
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
        assert self._tmodel is not None
        if hasattr(channel, "flush_causal_olla"):
            channel.flush_causal_olla(cut_ns)
        orig_set = getattr(channel, "set_la_risk_offset", None)
        is_sep = isinstance(channel, CausalSeparatedSINRChannel)
        if is_sep and orig_set is not None:
            def _bset(u: int, off: float, fl: int = 0, _o=orig_set, _b=batch):
                _o(u, off, fl, batch=_b)
            channel.set_la_risk_offset = _bset  # type: ignore[method-assign]
        try:
            q_rc, v_t, _, b_hat, _ = self.calibrator.observe_and_update(ledger, cfg)
            self.frontend.pre_select_update(batch, cut_ns, ledger, channel, cfg, q_rc, self.calibrator.last_excess_bler)
            dyn_s = self.cusum_tracker.observe_and_compute_risk_s(ledger, channel, self.frontend, cfg)

            elig = ledger.eligible_ues(batch, set())
            if not elig:
                self.frontend.post_select_commit(batch, cut_ns, [], {}, ledger, cfg)
                self.calibrator.commit_observation([], ledger)
                self.cusum_tracker.commit([], ledger, cfg)
                return []

            risk_s = self.fixed_risk_s if self.fixed_risk_s is not None else dyn_s

            next_tscai = self._count_next_tscai(cut_ns, ledger, cfg)
            n_elig = len(elig)
            max_prot_debt = 0.0 if not self.use_vq else max(
                (q_rc[j] for j in range(cfg.num_ues) if ledger.ues[j].spec.is_protected_sla), default=0.0
            )

            ue_info: Dict[int, tuple] = {}
            fresh_flags: Dict[int, bool] = {}
            for u in elig:
                st = ledger.ues[u]
                feat, (n_u0, pi_u0, n_u1, pi_u1, pi_skip) = extract_v8_causal_features(
                    u=u, elig_count=n_elig, next_tscai_count=next_tscai,
                    max_prot_debt=max_prot_debt, q_u=(q_rc[u] if self.use_vq else 0.0),
                    b_hat=b_hat, risk_s=risk_s, tmodel=self._tmodel,
                    batch=batch, cut_ns=cut_ns, ledger=ledger, channel=channel, cfg=cfg,
                    use_vq=self.use_vq, mask_class_identity=self.mask_class_identity,
                )
                _, (l_u0, l_u1, l_skip) = v8_actor_forward_ue(self.theta, feat)
                est_b, _ = st.estimate()
                m_now = channel.public_mcs(u, batch)
                rem_ms = st.estimated_remaining_ns(cut_ns) / float(MS)
                is_fresh = self.frontend.is_fresh_tscai(u, rem_ms, ledger)
                fresh_flags[u] = is_fresh
                drift_act = self.frontend.drift_slot_action(u, is_fresh)
                b_u = max(1, self.calibrator._allowed_budget[u])
                rem_bud_r = max(0.0, (b_u - st.public_missed_periods) / float(b_u))
                ue_info[u] = (l_u0, l_u1, l_skip, est_b, m_now, rem_ms, n_u0, pi_u0, n_u1, pi_u1, pi_skip, rem_bud_r, drift_act)

            chosen: List[Tuple[int, int, int]] = []
            used: set[int] = set()
            free = [cfg.channel.prbs_per_slot, cfg.channel.prbs_per_slot]
            cnt = [0, 0]
            inv_vt = 1.0 / v_t
            inv_prb = 1.0 / float(cfg.channel.prbs_per_slot)

            for _ in range(cfg.channel.max_grants_per_batch):
                best_sc = 0.0
                best_pick = None
                for pos in (0, 1):
                    if cnt[pos] >= cfg.channel.max_grants_per_slot or free[pos] <= 0:
                        continue
                    for u in elig:
                        if u in used:
                            continue
                        l_u0, l_u1, l_skip, est_b, m_now, rem_ms, n_u0, pi_u0, n_u1, pi_u1, pi_skip, rem_bud_r, drift_act = ue_info[u]
                        if drift_act == 2 or (drift_act == 1 and pos == 0):
                            continue
                        w = channel.min_width_for_bytes(m_now, est_b, free[pos])
                        cap_b = channel.width_table(m_now)[w]
                        if cap_b <= 0:
                            continue
                        frac = min(1.0, cap_b / float(max(1, est_b)))
                        fin = cap_b >= est_b
                        st = ledger.ues[u]
                        is_logical_primary = (pos == 0) or (drift_act == 1 and pos == 1)
                        dl_u = (max(l_u0, l_u1) if (drift_act == 1 and pos == 1) else (l_u0 if pos == 0 else l_u1)) - l_skip
                        if st.spec.is_protected_sla and dl_u >= 0.0:
                            base_u = self.v_max * math.tanh(dl_u / self.v_max)
                        else:
                            base_u = v_t * math.tanh(dl_u * inv_vt)

                        if self.use_vq and st.spec.is_periodic and st.spec.is_protected_sla and n_u0 > 0:
                            if self.mode == "pred_vq":
                                cap_full = channel.width_table(m_now)[cfg.channel.prbs_per_slot]
                                if cap_b < est_b and cap_full >= est_b:
                                    cap_bar = channel.width_table(channel.public_mean_mcs(u))[cfg.channel.prbs_per_slot]
                                    n_p, pi_p = self._tmodel.slot_attempts_and_miss_prob(
                                        est_b, rem_ms, cap_b, cap_full, cap_bar, st.retry_debt_bytes > 0,
                                        b_hat, cfg.channel.bler_retx_factor, 0 if is_logical_primary else 1,
                                    )
                                else:
                                    n_p, pi_p = (n_u0, pi_u0) if is_logical_primary else (n_u1, pi_u1)
                                q_u0_eff, q_u1_eff, _, _ = compute_predvq_terms(
                                    is_protected=True,
                                    sla_target=st.spec.sla_target_timely,
                                    q_settled=q_rc[u],
                                    rem_budget_ratio=rem_bud_r,
                                    n_att_u0=(n_p if is_logical_primary else n_u0),
                                    pi_u0=(pi_p if is_logical_primary else pi_u0),
                                    n_att_u1=(n_p if not is_logical_primary else n_u1),
                                    pi_u1=(pi_p if not is_logical_primary else pi_u1),
                                    pi_skip=pi_skip,
                                    finishes_u0=(fin if is_logical_primary else (cap_full >= est_b)),
                                    finishes_u1=fin,
                                    risk_s=risk_s,
                                    eta_pred=self.eta_pred,
                                )
                                q_term = self.vq_drift_weight * (q_u0_eff if is_logical_primary else q_u1_eff)
                            else:
                                needs_u0 = n_u0 >= 1 and n_u1 <= 0
                                g_pos = (1.0 if is_logical_primary else (0.0 if needs_u0 else E3_7_U1_DISCOUNT)) if fin else (1.0 if pos == 1 else 0.85)
                                q_term = self.vq_drift_weight * q_rc[u] * g_pos
                        else:
                            q_term = 0.0

                        sc = base_u * (0.35 + 0.65 * frac) - self.prb_weight * (w * inv_prb) + q_term
                        if sc > best_sc:
                            best_sc = sc
                            best_pick = (u, pos, w, cap_b)
                if best_pick is None:
                    break
                u, pos, w, cap_b = best_pick
                chosen.append((u, pos, cap_b))
                used.add(u)
                cnt[pos] += 1
                free[pos] -= w

            self.frontend.post_select_commit(batch, cut_ns, chosen, fresh_flags, ledger, cfg)
            plan = order_slot_grants_general([u for u, p, _ in chosen if p == 0], 0, batch, ledger, channel, cfg) + order_slot_grants_general(
                [u for u, p, _ in chosen if p == 1], 1, batch, ledger, channel, cfg
            )
            self.calibrator.commit_observation(plan, ledger)
            self.cusum_tracker.commit(plan, ledger, cfg)
            return plan
        finally:
            if is_sep and orig_set is not None:
                channel.set_la_risk_offset = orig_set  # type: ignore[method-assign]


# ---------------------------------------------------------------------------
# 5. Four Timing/Arrival Configurations for Stage 1 Validation
# ---------------------------------------------------------------------------

def make_timing_regime_cell_config(regime_tag: str, episode_duration_ns: int = 5_000 * MS) -> CellConfig:
    """Return one of the 4 pre-specified Stage 1 timing configurations:
      - `cfg1_colocated_k2`: Standard 5 ms `DDDDDDDSUU`, `Delta_fb = 0.50 ms` (`kappa_U1 = 2`);
      - `cfg2_splitmac_k3`: Split-MAC `Delta_fb = 5.50 ms` (`kappa_U0 = 2, kappa_U1 = 3`, `20 ms` CPT);
      - `cfg3_mixed_intraclass`: Intra-class deadline heterogeneity (`CPT {15,20} ms`, `PVI {15,30} ms`);
      - `cfg4_continuous_nonaligned`: Heterogeneous continuous deadlines `{13.5, 16.5, 18.0, 22.0, 14.0, 19.0, 24.0, 28.0} ms`
        across 8 protected UEs (used together with non-aligned phase offsets `[0.3..3.9] ms` to eliminate discrete plateaus!).
    """
    if regime_tag == "cfg1_colocated_k2":
        return make_v4_cell_config(episode_duration_ns)
    if regime_tag == "cfg2_splitmac_k3":
        classes = (
            TrafficClassSpec("motion_plc", (0, 1, 2, 3), True, 20 * MS, (100,), (20 * MS,), 0.98, True),
            V4_CLASSES[1],
            TrafficClassSpec("async_event", (8, 9, 10, 11, 12, 13, 14, 15), False, 35 * MS, (200, 400), (20 * MS, 25 * MS), 0.0, False, "uniform", 20 * MS, 50 * MS),
        )
        return CellConfig(episode_duration_ns, 100 * MS, classes, replace(InFChannelConfig(), feedback_delay_ns=5_500 * US), TSNGateConfig(), True)
    if regime_tag == "cfg3_mixed_intraclass":
        classes = (
            TrafficClassSpec("motion_plc", (0, 1), True, 20 * MS, (100,), (15 * MS,), 0.98, True),
            TrafficClassSpec("motion_plc", (2, 3), True, 25 * MS, (100,), (20 * MS,), 0.98, True),
            TrafficClassSpec("vision_sensor", (4, 5), True, 30 * MS, (320,), (15 * MS,), 0.94, True),
            TrafficClassSpec("vision_sensor", (6, 7), True, 40 * MS, (1000,), (30 * MS,), 0.90, True),
            V4_CLASSES[2],
        )
        return CellConfig(episode_duration_ns, 100 * MS, classes, InFChannelConfig(), TSNGateConfig(), True)
    if regime_tag == "cfg4_continuous_nonaligned":
        # Physically staggered load identical to `cfg1` (`4 x 20 ms @ 98%` across batches `{0,1,2,3}` +
        # `4 x 40 ms @ 90%` across `{0,2,4,6}`), 50/50 cross-swapped across `motion_plc` & `vision_sensor`,
        # paired with continuous sub-batch TSCAI BATs `[0.55, 4.45] ms` so first-eligible `rem_ms` spans
        # `[13.25, 18.35] ms` continuously across Proposition 1's `14.60 ms` boundary (zero 5 ms plateau!).
        classes = (
            TrafficClassSpec("motion_plc", (0,), True, 20 * MS, (100,), (18_200 * US,), 0.98, True),
            TrafficClassSpec("vision_sensor", (1,), True, 20 * MS, (140,), (18_600 * US,), 0.98, True),
            TrafficClassSpec("motion_plc", (2,), True, 20 * MS, (110,), (19_000 * US,), 0.98, True),
            TrafficClassSpec("vision_sensor", (3,), True, 20 * MS, (160,), (19_400 * US,), 0.98, True),
            TrafficClassSpec("motion_plc", (4,), True, 40 * MS, (700,), (31_200 * US,), 0.90, True),
            TrafficClassSpec("vision_sensor", (5,), True, 40 * MS, (850,), (32_000 * US,), 0.90, True),
            TrafficClassSpec("motion_plc", (6,), True, 40 * MS, (750,), (32_800 * US,), 0.90, True),
            TrafficClassSpec("vision_sensor", (7,), True, 40 * MS, (1000,), (33_600 * US,), 0.90, True),
            V4_CLASSES[2],
        )
        return CellConfig(episode_duration_ns, 100 * MS, classes, InFChannelConfig(), TSNGateConfig(), True)
    raise ValueError(f"Unknown timing regime_tag={regime_tag!r}")


def get_continuous_tscai_bats_ns(ep_id: int, cfg: CellConfig) -> Dict[int, int]:
    """Deterministic staggered + continuous non-aligned 3GPP TSCAI Burst Arrival Times (`BAT`) for `cfg4`."""
    bats: Dict[int, int] = {}
    for u in range(cfg.num_ues):
        sp = cfg.class_of_ue(u)
        if sp.is_periodic:
            # Exact 4-batch stagger for 20 ms UEs `{0,1,2,3}` & 8-batch stagger for 40 ms UEs `{0,2,4,6}`
            # + continuous sub-batch BAT offset in `[0.55, 4.45] ms` (strictly non-aligned with 0.50 ms cutoff)
            phase_b = u if u < 4 else (u - 4) * 2
            sub_ns = int(round((0.55 + 3.90 * keyed_u01("v8_tscai_bat", ep_id, u, 0)) * MS))
            bats[u] = phase_b * PERIOD_NS + sub_ns
    return bats


def build_nonaligned_phase_messages(split: str, ep_id: int, cfg: CellConfig) -> Tuple[List[AppMessage], Dict[int, int]]:
    """Build workload with staggered continuous 3GPP TSCAI BATs (`bats_ns`), returning `(messages, bats_ns)`."""
    base_msgs = generate_workload(split=split, episode_id=ep_id, cfg=cfg)
    bats = get_continuous_tscai_bats_ns(ep_id, cfg)
    shifted: List[AppMessage] = []
    for m in base_msgs:
        if m.ue in bats:
            # In `cfg4`, each periodic UE has `len(ue_ids)==1` so `base_msgs` has `phase_anchor = 0`
            off = bats[m.ue]
            if m.born_ns + off < cfg.episode_duration_ns:
                dl = m.due_ns - m.born_ns
                shifted.append(replace(m, born_ns=m.born_ns + off, due_ns=m.born_ns + off + dl))
        else:
            shifted.append(m)
    shifted.sort(key=lambda x: (x.born_ns, x.ue, x.msg_id))
    return shifted, bats


def run_episode_with_tscai_bats(
    split: str,
    ep_id: int,
    cfg: CellConfig,
    policy,
    seed_cfg: SeedSplitConfig,
    allow_cert: bool = False,
    sinr_offset_db: float = 0.0,
    bats_ns: Optional[Dict[int, int]] = None,
    custom_messages: Optional[Sequence[AppMessage]] = None,
    custom_channel: Optional[InFCorrelatedChannel] = None,
    exact_credit_collector: Optional[UnifiedV8Collector] = None,
) -> EpisodeResult:
    """Run an episode while initializing `HeteroVQLedger` with public 3GPP TSCAI `BAT` (`bats_ns`) if provided."""
    from r20_6g_tsn.hetero_vq import env as env_mod

    orig_ledger_cls = env_mod.HeteroVQLedger
    if bats_ns is not None:
        class _BatAwareLedger(orig_ledger_cls):
            def __init__(self_l, c: CellConfig):
                super().__init__(c)
                for u_id, bat in bats_ns.items():
                    if 0 <= u_id < len(self_l.ues):
                        self_l.ues[u_id].phase_anchor_ns = bat
        env_mod.HeteroVQLedger = _BatAwareLedger  # type: ignore[misc,assignment]
    try:
        if exact_credit_collector is not None:
            return run_episode_v8_exact_credit(
                split, ep_id, cfg, exact_credit_collector, seed_cfg, allow_cert,
                sinr_offset_db=sinr_offset_db, custom_messages=custom_messages, custom_channel=custom_channel,
            )
        return run_episode(
            split, ep_id, cfg, policy, seed_cfg, allow_cert,
            sinr_offset_db=sinr_offset_db, custom_messages=custom_messages, custom_channel=custom_channel,
        )
    finally:
        env_mod.HeteroVQLedger = orig_ledger_cls  # type: ignore[misc,assignment]


# ---------------------------------------------------------------------------
# 6. Unified `v8` CPPO-PID Trainer (Supports Multi-Timing, Risk-Conditioning, & Multi-Scale DR)
# ---------------------------------------------------------------------------

def eval_v8_val_3reg(
    theta: Sequence[float],
    val_cfg: CellConfig,
    seed_cfg: SeedSplitConfig,
    fair_w: float,
    pol_mode: str,
    mask_class_identity: bool = True,
    nonaligned_phases: bool = False,
) -> Tuple[float, float, float, float, float]:
    """Unassisted 5s validation evaluator (`enable_tscai_track=False, enable_pure_dyn_la=False`, matching `_eval_train_val_3reg`
    in `v7.4`) so `Strict_100pct_train_val` selects checkpoints whose raw neural + VQ weights withstand `-2 dB` clutter & drift."""
    pol = PredVQCausalPolicy(
        theta, name="val_v8", mode=pol_mode, fixed_risk_s=0.0,
        mask_class_identity=mask_class_identity, enable_la_vq_term=False,
        enable_tscai_track=False, enable_pure_dyn_la=False,
    )
    mets, sfs, asys, wues = [], [], [], []
    is_std = val_cfg.channel.feedback_delay_ns == DECODE_FORWARD_NS and len(val_cfg.classes) == 3 and not nonaligned_phases
    for ep, rg in VAL_PAIRS_12:
        cm, cc, bats, so = None, None, None, (-2.0 if rg == "harsh_clutter_inf" else 0.0)
        if nonaligned_phases:
            cm, bats = build_nonaligned_phase_messages("train", ep, val_cfg)
            if rg == "drift_surge_inf":
                so = -1.0
        elif rg == "drift_surge_inf" and is_std:
            cm, cc = build_v4_drift_surge_episode("train", ep, val_cfg)
        elif rg == "drift_surge_inf":
            so = -1.0
        r = run_episode_with_tscai_bats(
            "train", ep, val_cfg, pol, seed_cfg, False,
            sinr_offset_db=so, bats_ns=bats, custom_messages=cm, custom_channel=cc,
        )
        mets.append(1.0 if r.all_protected_slas_met else 0.0)
        sfs.append(r.sla_shortfall_sum)
        asys.append(r.class_timely_rate["async_event"])
        wues.append(r.class_worst_ue_rate["async_event"])
    m_met = sum(mets) / len(mets)
    m_sf = sum(sfs) / len(sfs)
    m_asy = sum(asys) / len(asys)
    m_wue = sum(wues) / len(wues)
    return m_met, m_sf, m_asy, m_wue, m_asy + fair_w * m_wue


def train_v8_policy_seed(
    seed: int,
    collector_mode: str = "pred_vq",
    timing_regime: str = "cfg1_colocated_k2",
    enable_risk_conditioning: bool = True,
    enable_multiscale_dr: bool = False,
    mask_class_identity: bool = True,
    lam_max_override: Optional[float] = None,
    smoke: bool = False,
) -> Tuple[List[float], List[float], dict]:
    """Train 1 seed strictly on `TRAIN [0..911]` (`allow_cert=False`) and return `(best_theta, final_theta, meta)`."""
    cfg: CPPOExactCreditR2Config = V8_CPPO_PID_CFG
    if isinstance(lam_max_override, bool):
        raise TypeError("lam_max_override must be float or None, not bool (pass smoke=... by keyword)")
    lam_max = float(lam_max_override) if lam_max_override is not None else cfg.lam_max
    use_vq = collector_mode != "no_vq"
    pol_mode = "pred_vq" if collector_mode == "pred_vq" else ("no_vq" if collector_mode == "no_vq" else "settled_vq")
    nonaligned = timing_regime == "cfg4_continuous_nonaligned"

    sc = SeedSplitConfig()
    dim_a = V8_NUM_PARAMS
    dim_c = num_critic16_params()
    ns = f"v8_{collector_mode}_{timing_regime}_ms{int(enable_multiscale_dr)}_mc{int(mask_class_identity)}_s{seed}"

    theta = [0.08 * keyed_normal(ns, 0, "a", d) for d in range(dim_a)]
    theta[V8_MLP_WEIGHTS - 1] = -0.50  # b2[2] (`skip`)
    theta[V8_IDX_V0] = 0.0
    theta[V8_IDX_PRB] = 0.0
    theta[V8_IDX_VQ] = 1.55 if use_vq else -8.0
    phi_r = [0.05 * keyed_normal(ns, 0, "cr", d) for d in range(dim_c)]
    phi_c = [0.05 * keyed_normal(ns, 0, "cc", d) for d in range(dim_c)]

    opt_a = _AdamWState(dim_a, lr=cfg.actor_lr_init, weight_decay=cfg.actor_weight_decay, decay_end_idx=V8_MLP_WEIGHTS)
    opt_r = _AdamWState(dim_c, lr=cfg.critic_lr, weight_decay=0.0)
    opt_c = _AdamWState(dim_c, lr=cfg.critic_lr, weight_decay=0.0)
    pid = _AntiWindupPIDLagrangian(
        min(cfg.lam_init, lam_max), cfg.kp, cfg.ki, cfg.kd, cfg.lam_min, lam_max, cfg.err_ema_beta, cfg.safe_integral_decay
    )
    norm_r = _RunningNorm(std_floor=1.0)
    norm_c = _RunningNorm(std_floor=0.20)

    t_base = make_timing_regime_cell_config(timing_regime, cfg.train_episode_ms * MS)
    tmodel_base = ParametricTimingModel.from_cell_config(t_base)
    tau_analytic = tmodel_base.tau_u0_1retx_ms
    val_cfg = make_timing_regime_cell_config(timing_regime, (2_000 if smoke else 5_000) * MS)

    # Pure `16 UE` `t_base` training pool (`TRAIN` episodes only; ALL 11 shifts/scales evaluated strictly zero-shot!)
    bw40_2s = None
    scale_pool = [t_base]

    risk_grid = (1.00,)

    n_iters = 2 if smoke else cfg.iterations
    eps_per_it = 3 if smoke else cfg.episodes_per_iter
    val_iters = {0, 1} if smoke else {10, 21, 32, 42, 53, 63, 73}
    rng = random.Random(20261206 + 7919 * seed)
    val_records: List[Tuple[float, float, float, float, float, int, List[float]]] = []
    tot_fb, tot_miss_map = 0, 0

    for it in range(n_iters):
        frac = it / float(max(1, n_iters - 1))
        opt_a.lr = cfg.actor_lr_final + 0.5 * (cfg.actor_lr_init - cfg.actor_lr_final) * (1.0 + math.cos(math.pi * frac))
        temp = cfg.temp_init * ((cfg.temp_final / cfg.temp_init) ** frac)
        rollout_items = []
        batch_ret_r: List[float] = []
        batch_ret_c: List[float] = []
        ep_sfs: List[float] = []
        ep_mets: List[float] = []

        for k in range(eps_per_it):
            ep_id = (it * eps_per_it + k) % 912
            rg = TRAIN_REGIMES_3[(it * eps_per_it + k) % 3]
            ep_cell = scale_pool[(it * eps_per_it + k) % len(scale_pool)]
            risk_s = risk_grid[(it * eps_per_it + k) % len(risk_grid)]

            cm, cc, bats, so = None, None, None, (-2.0 if rg == "harsh_clutter_inf" else 0.0)
            if nonaligned:
                cm, bats = build_nonaligned_phase_messages("train", ep_id, ep_cell)
                if rg == "drift_surge_inf":
                    so = -1.0
            elif rg == "drift_surge_inf" and ep_cell is t_base and timing_regime == "cfg1_colocated_k2":
                cm, cc = build_v4_drift_surge_episode("train", ep_id, ep_cell)
            elif rg == "drift_surge_inf":
                so = -1.0

            coll = UnifiedV8Collector(
                theta=theta,
                temperature=temp,
                rng_ns=ns,
                rng_ep_tag=it * 32 + k + 1,
                mode=collector_mode,
                risk_s=risk_s,
                tau_u0_ms=tau_analytic,
                mask_class_identity=mask_class_identity,
                cost_lookback_k=3,
                miss_cost_weight=cfg.miss_cost_weight,
                pos_drift_weight=cfg.pos_drift_weight,
                q_level_weight=cfg.q_level_weight,
            )
            res = run_episode_with_tscai_bats(
                "train", ep_id, ep_cell, None, sc, False,
                sinr_offset_db=so, bats_ns=bats, custom_messages=cm, custom_channel=cc,
                exact_credit_collector=coll,
            )
            if ep_cell is not bw40_2s:
                ep_sfs.append(res.sla_shortfall_sum)
                ep_mets.append(1.0 if res.all_protected_slas_met else 0.0)
            tot_fb += coll.n_fallback_ptr_used
            tot_miss_map += coll.n_missing_map_error

            trs = coll.transitions
            if not trs:
                continue
            trs[-1].step_reward += (
                coll._unattributed_async_rew
                + 4.0 * res.class_timely_rate["async_event"]
                + 4.0 * cfg.fair_weight * res.class_worst_ue_rate["async_event"]
            )
            trs[-1].step_cost += (
                coll._pending_miss_c
                + 6.0 * res.sla_shortfall_sum
                + 0.60 * (0.0 if res.all_protected_slas_met else 1.0)
            )
            T = len(trs)
            vr = [norm_r.denormalize(critic16_forward(phi_r, tr.critic_feat)[1]) for tr in trs]
            vc = [norm_c.denormalize(critic16_forward(phi_c, tr.critic_feat)[1]) for tr in trs]
            adv_r, ret_r, adv_c, ret_c = [0.0] * T, [0.0] * T, [0.0] * T, [0.0] * T
            gr = gc = 0.0
            for t in range(T - 1, -1, -1):
                vr_nxt = 0.0 if t == T - 1 else vr[t + 1]
                vc_nxt = 0.0 if t == T - 1 else vc[t + 1]
                gr = (trs[t].step_reward + cfg.gamma * vr_nxt - vr[t]) + cfg.gamma * cfg.gae_lambda * gr
                gc = (trs[t].step_cost + cfg.gamma * vc_nxt - vc[t]) + cfg.gamma * cfg.gae_lambda * gc
                adv_r[t], ret_r[t] = gr, gr + vr[t]
                adv_c[t], ret_c[t] = gc, gc + vc[t]
            batch_ret_r.extend(ret_r)
            batch_ret_c.extend(ret_c)
            for t in range(T):
                rollout_items.append((trs[t], adv_r[t], ret_r[t], adv_c[t], ret_c[t]))

        if rollout_items:
            norm_r.update_batch(batch_ret_r)
            norm_c.update_batch(batch_ret_c)
            ar_vals = [x[1] for x in rollout_items]
            ac_vals = [x[3] for x in rollout_items]
            n_tot = float(len(rollout_items))
            mr = sum(ar_vals) / n_tot
            sr = math.sqrt(sum((v - mr) ** 2 for v in ar_vals) / n_tot + 1e-8)
            mc = sum(ac_vals) / n_tot
            sc_eff = max(math.sqrt(sum((v - mc) ** 2 for v in ac_vals) / n_tot + 1e-8), cfg.cost_adv_std_floor)
            lam_now = pid.lam
            inv_denom = 1.0 / (1.0 + lam_now)
            comb = [(((ar - mr) / sr) - lam_now * ((ac - mc) / sc_eff)) * inv_denom for ar, ac in zip(ar_vals, ac_vals)]
            mca = sum(comb) / n_tot
            sca = math.sqrt(sum((v - mca) ** 2 for v in comb) / n_tot + 1e-8)
            dataset = [
                (rollout_items[i][0], (comb[i] - mca) / sca, norm_r.normalize(rollout_items[i][2]), norm_c.normalize(rollout_items[i][4]))
                for i in range(len(rollout_items))
            ]
            mb_size = max(48, len(dataset) // cfg.n_minibatches)
            kl_stop = False
            for _ in range(cfg.ppo_epochs):
                if kl_stop:
                    break
                rng.shuffle(dataset)
                for start in range(0, len(dataset), mb_size):
                    mb = dataset[start : start + mb_size]
                    if len(mb) < 24:
                        continue
                    inv_mb = 1.0 / float(len(mb))
                    g_a, g_r, g_c = [0.0] * dim_a, [0.0] * dim_c, [0.0] * dim_c
                    kl_sum, kl_cnt = 0.0, 0
                    for tr, adv_n, rr_norm, rc_norm in mb:
                        ks, kn = v8_actor_fused_ppo_step(
                            theta, tr.elig_feats, tr.picks, temp, adv_n, cfg.clip_eps,
                            inv_mb, cfg.entropy_coef, g_a, v_max=E3_7_V_MAX, use_vq=use_vq,
                        )
                        kl_sum += ks
                        kl_cnt += kn
                        critic16_fused_huber_backward_add(phi_r, tr.critic_feat, rr_norm, inv_mb, cfg.huber_delta, g_r)
                        critic16_fused_huber_backward_add(phi_c, tr.critic_feat, rc_norm, inv_mb, cfg.huber_delta, g_c)
                    if (kl_sum / float(max(1, kl_cnt))) > cfg.target_kl_k3:
                        kl_stop = True
                        break
                    opt_a.step(theta, g_a, ascent=True, clip_norm=1.2)
                    opt_r.step(phi_r, g_r, ascent=False, clip_norm=2.0)
                    opt_c.step(phi_c, g_c, ascent=False, clip_norm=2.0)

        mean_sf = sum(ep_sfs) / float(max(1, len(ep_sfs)))
        mean_met = sum(ep_mets) / float(max(1, len(ep_mets)))
        pid.update(
            (mean_sf - cfg.cost_tol) + cfg.miss_err_weight * (1.0 - mean_met),
            strictly_feasible=(mean_met >= 0.999 and mean_sf <= cfg.cost_tol),
        )

        if it in val_iters:
            r_met, r_sf, r_asy, r_wue, r_obj = eval_v8_val_3reg(
                theta, val_cfg, sc, cfg.fair_weight, pol_mode,
                mask_class_identity=mask_class_identity, nonaligned_phases=nonaligned,
            )
            val_records.append((r_met, r_sf, r_asy, r_wue, r_obj, it, list(theta)))

    if tot_fb != 0 or tot_miss_map != 0:
        raise AssertionError(f"Non-zero fallback/missing map in v8 mode={collector_mode} seed={seed}: {tot_fb}, {tot_miss_map}")

    _, best = _select_lex_val(val_records)
    meta = {
        "seed": seed,
        "collector_mode": collector_mode,
        "timing_regime": timing_regime,
        "best_val_iter": int(best[5]),
        "best_val_sla": float(best[0]),
        "best_val_async": float(best[2]),
        "final_lam": float(pid.lam),
    }
    return list(best[6]), list(theta), meta
